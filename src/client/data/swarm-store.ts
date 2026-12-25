import { createSnapshotStore, type ObservableSnapshot } from '@deepseek-ai/dsh-client-store'
import { RemoteSnapshotStream, type RemoteStreamFactory } from '@deepseek-ai/dsh-api-gateway/client'
import type { AcpSwarmFrame, AcpSwarmMemberView, AcpSwarmView } from '../../contract/swarm.ts'

/** Narrow client-side contract for the optional AGY swarm remote methods. */
export interface AcpSwarmRemote {
  readonly swarmSnapshot?: (
    sessionId: string,
  ) => Promise<{ readonly ok: true; readonly value: AcpSwarmView | null } | { readonly ok: false; readonly error?: unknown }>
  readonly swarmFollow?: (sessionId: string, signal?: AbortSignal) => AsyncIterable<AcpSwarmFrame>
}

export type SwarmStreamStatus = 'idle' | 'loading' | 'connected' | 'reconnecting' | 'unavailable'

export interface SwarmSessionState {
  readonly snapshot: AcpSwarmView | null
  readonly status: SwarmStreamStatus
}

const INITIAL_STATE: SwarmSessionState = { snapshot: null, status: 'idle' }
const RETRY_DELAYS_MS = [500, 1_000, 2_000, 4_000, 8_000] as const
const HEALTHY_RESET_MS = 30_000
const RELEASE_GRACE_MS = 500
const STABLE_ERROR_CODES = new Set([
  'remote-access/denied',
  'gateway/bad-request',
  'gateway/not-found',
  'gateway/method-not-found',
  'dsh-acp/config',
])

function isStableSwarmError(error: unknown): boolean {
  return (
    typeof error === 'object' &&
    error !== null &&
    'code' in error &&
    typeof error.code === 'string' &&
    STABLE_ERROR_CODES.has(error.code)
  )
}

interface SwarmEntry {
  readonly sessionId: string
  readonly state: ReturnType<typeof createSnapshotStore<SwarmSessionState>>
  readonly listeners: Set<() => void>
  readonly observable: ObservableSnapshot<SwarmSessionState>
  stream: RemoteSnapshotStream<
    Extract<AcpSwarmFrame, { type: 'opened' }>,
    Extract<AcpSwarmFrame, { type: 'changed' }>
  > | null
  retryTimer: ReturnType<typeof setTimeout> | null
  releaseTimer: ReturnType<typeof setTimeout> | null
  retiring: Promise<void>
  attempt: number
  connectedAt: number | null
  active: boolean
  disposed: boolean
}

/**
 * Shared ref-counted AGY swarm store per DSH session.
 * Keeps at most one `swarmFollow` stream open per session across the header button,
 * right-sidebar tab title, and board body.
 */
export class SwarmSessionHub {
  private readonly entries = new Map<string, SwarmEntry>()
  private disposed = false

  constructor(
    private readonly remote: AcpSwarmRemote,
    private readonly factory: RemoteStreamFactory,
  ) {}

  store(sessionId: string): ObservableSnapshot<SwarmSessionState> {
    let entry = this.entries.get(sessionId)
    if (entry === undefined) {
      const state = createSnapshotStore<SwarmSessionState>(INITIAL_STATE)
      const listeners = new Set<() => void>()
      const created: SwarmEntry = {
        sessionId,
        state,
        listeners,
        observable: {
          getSnapshot: () => state.getSnapshot(),
          subscribe: (listener) => {
            if (this.disposed || created.disposed) return () => {}
            listeners.add(listener)
            const unsubscribeStore = state.subscribe(listener)
            this.retain(created)
            return () => {
              unsubscribeStore()
              listeners.delete(listener)
              if (listeners.size === 0) this.scheduleRelease(created)
            }
          },
        },
        stream: null,
        retryTimer: null,
        releaseTimer: null,
        retiring: Promise.resolve(),
        attempt: 0,
        connectedAt: null,
        active: false,
        disposed: false,
      }
      this.entries.set(sessionId, created)
      entry = created
    }
    return entry.observable
  }

  /** Trigger a one-shot refresh (useful for tab refresh commands or manual retry). */
  async refresh(sessionId: string): Promise<void> {
    if (this.disposed) return
    const entry = this.entries.get(sessionId)
    if (entry === undefined || entry.disposed) return
    if (typeof this.remote.swarmSnapshot === 'function') {
      try {
        const result = await this.remote.swarmSnapshot(sessionId)
        if (!this.disposed && !entry.disposed && result.ok) {
          const prev = entry.state.getSnapshot()
          entry.state.set({
            snapshot: result.value,
            status: prev.status === 'unavailable' ? 'connected' : prev.status,
          })
        }
      } catch {
        // Leave existing snapshot intact; the follow stream handles connectivity state.
      }
    }
    if (entry.active && entry.stream === null && entry.retryTimer === null) {
      entry.attempt = 0
      this.startStream(entry)
    }
  }

  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    for (const entry of this.entries.values()) this.teardown(entry)
    this.entries.clear()
  }

  private retain(entry: SwarmEntry): void {
    if (entry.releaseTimer !== null) {
      clearTimeout(entry.releaseTimer)
      entry.releaseTimer = null
    }
    if (entry.active || entry.disposed || this.disposed) return
    entry.active = true
    if (typeof this.remote.swarmFollow !== 'function') {
      void this.loadSnapshotFallback(entry)
      return
    }
    const prev = entry.state.getSnapshot()
    if (prev.status === 'idle') entry.state.set({ snapshot: prev.snapshot, status: 'loading' })
    this.startStream(entry)
  }

  private async loadSnapshotFallback(entry: SwarmEntry): Promise<void> {
    if (typeof this.remote.swarmSnapshot !== 'function') {
      entry.state.set({ snapshot: null, status: 'unavailable' })
      return
    }
    try {
      const result = await this.remote.swarmSnapshot(entry.sessionId)
      if (this.disposed || entry.disposed || !entry.active) return
      if (result.ok) entry.state.set({ snapshot: result.value, status: 'connected' })
      else entry.state.set({ snapshot: entry.state.getSnapshot().snapshot, status: 'unavailable' })
    } catch {
      if (this.disposed || entry.disposed || !entry.active) return
      entry.state.set({ snapshot: entry.state.getSnapshot().snapshot, status: 'unavailable' })
    }
  }

  private scheduleRelease(entry: SwarmEntry): void {
    if (entry.releaseTimer !== null) return
    entry.releaseTimer = setTimeout(() => {
      entry.releaseTimer = null
      if (entry.listeners.size > 0 || entry.disposed) return
      this.teardown(entry)
      if (this.entries.get(entry.sessionId) === entry) this.entries.delete(entry.sessionId)
    }, RELEASE_GRACE_MS)
  }

  private startStream(entry: SwarmEntry): void {
    if (this.disposed || entry.disposed || !entry.active) return
    const follow = this.remote.swarmFollow
    if (typeof follow !== 'function') return
    entry.connectedAt = null
    let stream!: NonNullable<SwarmEntry['stream']>
    const handleFailure = (error: unknown, source: 'carrier' | 'terminal'): void => {
      if (this.disposed || entry.disposed || !entry.active || entry.stream !== stream) return
      const stable = isStableSwarmError(error)
      const prev = entry.state.getSnapshot()
      if (source === 'carrier' && !stable) {
        entry.state.set({ snapshot: prev.snapshot, status: 'reconnecting' })
        return
      }
      entry.stream = null
      entry.state.set({ snapshot: prev.snapshot, status: stable ? 'unavailable' : 'reconnecting' })
      const closing = stream.dispose().catch(() => {})
      entry.retiring = closing
      void closing.then(() => {
        if (this.disposed || entry.disposed || !entry.active || stable) return
        if (entry.connectedAt !== null && Date.now() - entry.connectedAt >= HEALTHY_RESET_MS) entry.attempt = 0
        const delay = RETRY_DELAYS_MS[Math.min(entry.attempt, RETRY_DELAYS_MS.length - 1)]!
        entry.attempt += 1
        entry.retryTimer = setTimeout(() => {
          entry.retryTimer = null
          this.startStream(entry)
        }, delay)
      })
    }
    const applySnapshot = (snapshot: AcpSwarmView | null): void => {
      if (this.disposed || entry.disposed || !entry.active || entry.stream !== stream) return
      entry.connectedAt ??= Date.now()
      entry.state.set({ snapshot, status: 'connected' })
    }
    stream = new RemoteSnapshotStream(
      this.factory.$stream<AcpSwarmFrame>({
        name: 'AGY swarm',
        open: (signal) => follow.call(this.remote, entry.sessionId, signal),
        ended: () => new Error('AGY swarm stream ended'),
        carrierFailed: (error) => handleFailure(error, 'carrier'),
      }),
      {
        name: 'AGY swarm',
        isSnapshot: (frame): frame is Extract<AcpSwarmFrame, { type: 'opened' }> => frame.type === 'opened',
        replace: (frame) => applySnapshot(frame.snapshot),
        update: (frame) => applySnapshot(frame.snapshot),
        failed: (error) => handleFailure(error, 'terminal'),
      },
    )
    entry.stream = stream
    stream.start()
  }

  private teardown(entry: SwarmEntry): void {
    if (entry.disposed) return
    entry.disposed = true
    entry.active = false
    if (entry.releaseTimer !== null) {
      clearTimeout(entry.releaseTimer)
      entry.releaseTimer = null
    }
    if (entry.retryTimer !== null) {
      clearTimeout(entry.retryTimer)
      entry.retryTimer = null
    }
    const stream = entry.stream
    entry.stream = null
    if (stream !== null) void stream.dispose().catch(() => {})
  }
}

/** True when at least one member in the swarm is actively working. */
export function hasWorkingSwarmMember(snapshot: AcpSwarmView | null): boolean {
  if (snapshot === null) return false
  return snapshot.members.some((member) => member.state === 'working')
}

export interface SwarmOrderedMember {
  readonly member: AcpSwarmMemberView
  /** 0 for coordinator and top-level workers; 1+ for helpers spawned by another worker. */
  readonly depth: number
  /** Roster name of the spawning worker when depth > 0, else null. */
  readonly parentWorkerName: string | null
}

/**
 * Order members with coordinator first, then workers, gently nesting worker-spawned
 * helpers under their `addedBy` worker without losing original order or looping on cycles.
 */
export function orderSwarmMembers(members: readonly AcpSwarmMemberView[]): readonly SwarmOrderedMember[] {
  if (members.length === 0) return []
  const byName = new Map<string, AcpSwarmMemberView>()
  for (const member of members) byName.set(member.name, member)

  const coordinator = members.find((m) => m.role === 'coordinator')
  const workerChildren = new Map<string, AcpSwarmMemberView[]>()
  const roots: AcpSwarmMemberView[] = []

  for (const member of members) {
    if (member === coordinator) continue
    const adder = member.addedBy
    const parent = adder !== null && adder !== member.name ? byName.get(adder) : undefined
    if (parent !== undefined && parent.role === 'worker') {
      let list = workerChildren.get(parent.name)
      if (list === undefined) {
        list = []
        workerChildren.set(parent.name, list)
      }
      list.push(member)
    } else {
      roots.push(member)
    }
  }

  const ordered: SwarmOrderedMember[] = []
  const visited = new Set<string>()
  if (coordinator !== undefined) {
    ordered.push({ member: coordinator, depth: 0, parentWorkerName: null })
    visited.add(coordinator.name)
  }

  const visit = (member: AcpSwarmMemberView, depth: number, parentWorkerName: string | null): void => {
    if (visited.has(member.name)) return
    visited.add(member.name)
    ordered.push({ member, depth, parentWorkerName })
    const children = workerChildren.get(member.name)
    if (children === undefined) return
    for (const child of children) visit(child, Math.min(depth + 1, 3), member.name)
  }

  for (const root of roots) visit(root, 0, null)
  // Fallback for any disconnected cycle among workers
  for (const member of members) {
    if (!visited.has(member.name)) visit(member, 0, null)
  }
  return ordered
}

export type SwarmInlineSegment =
  | { readonly kind: 'text'; readonly text: string }
  | { readonly kind: 'code'; readonly text: string }
  | { readonly kind: 'mention-all'; readonly raw: string }
  | { readonly kind: 'mention-member'; readonly raw: string; readonly name: string }

export type SwarmMessageBlock =
  | { readonly kind: 'paragraph'; readonly segments: readonly SwarmInlineSegment[] }
  | { readonly kind: 'code-block'; readonly language: string; readonly code: string }

const MENTION_BOUNDARY_BEFORE = /[A-Za-z0-9_.-]/
const MENTION_BOUNDARY_AFTER = /[A-Za-z0-9_-]/

function tokenizeInline(text: string, sortedMembers: readonly string[]): readonly SwarmInlineSegment[] {
  const segments: SwarmInlineSegment[] = []
  let buffer = ''
  let i = 0

  const flush = (): void => {
    if (buffer.length > 0) {
      segments.push({ kind: 'text', text: buffer })
      buffer = ''
    }
  }

  while (i < text.length) {
    const ch = text[i]!
    // Inline code span: `...` (single line)
    if (ch === '`') {
      const end = text.indexOf('`', i + 1)
      if (end > i + 1 && !text.slice(i + 1, end).includes('\n')) {
        flush()
        segments.push({ kind: 'code', text: text.slice(i + 1, end) })
        i = end + 1
        continue
      }
    }
    // @mention when not preceded by an identifier/email character
    if (ch === '@' && (i === 0 || !MENTION_BOUNDARY_BEFORE.test(text[i - 1]!))) {
      const rest = text.slice(i + 1)
      if (rest.startsWith('all') && (rest.length === 3 || !MENTION_BOUNDARY_AFTER.test(rest[3]!))) {
        flush()
        segments.push({ kind: 'mention-all', raw: '@all' })
        i += 4
        continue
      }
      let matched: string | undefined
      for (const name of sortedMembers) {
        if (rest.startsWith(name)) {
          const after = rest[name.length]
          if (after === undefined || !MENTION_BOUNDARY_AFTER.test(after)) {
            matched = name
            break
          }
        }
      }
      if (matched !== undefined) {
        flush()
        segments.push({ kind: 'mention-member', raw: `@${matched}`, name: matched })
        i += 1 + matched.length
        continue
      }
    }
    buffer += ch
    i += 1
  }
  flush()
  return segments
}

/**
 * Parse a board message into readable text/code blocks while recognizing `@member`
 * and `@all` mentions outside code spans.
 */
export function parseSwarmMessageBody(
  text: string,
  memberNames: ReadonlySet<string>,
): readonly SwarmMessageBlock[] {
  const sortedMembers = [...memberNames].filter((n) => n.length > 0).sort((a, b) => b.length - a.length)
  const blocks: SwarmMessageBlock[] = []
  const fenceRe = /```([^\n`]*)\n([\s\S]*?)```/g
  let cursor = 0
  let match: RegExpExecArray | null
  while ((match = fenceRe.exec(text)) !== null) {
    const before = text.slice(cursor, match.index)
    if (before.length > 0) {
      blocks.push({ kind: 'paragraph', segments: tokenizeInline(before, sortedMembers) })
    }
    blocks.push({
      kind: 'code-block',
      language: (match[1] ?? '').trim(),
      code: (match[2] ?? '').replace(/\n$/, ''),
    })
    cursor = match.index + match[0].length
  }
  const tail = text.slice(cursor)
  if (tail.length > 0 || blocks.length === 0) {
    blocks.push({ kind: 'paragraph', segments: tokenizeInline(tail, sortedMembers) })
  }
  return blocks
}

/** Format an optional ISO timestamp as compact `HH:MM` for quiet feed headers. */
export function formatSwarmTime(iso: string | null): { readonly short: string; readonly full: string } | null {
  if (iso === null || iso.length === 0) return null
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return null
  const hh = String(date.getHours()).padStart(2, '0')
  const mm = String(date.getMinutes()).padStart(2, '0')
  return { short: `${hh}:${mm}`, full: date.toLocaleString() }
}
