/// <reference types="node" />
/**
 * Antigravity (`agy`) local transcript watcher & subagent lifecycle coordinator.
 *
 * Replaces the legacy activity-journal-only tracker with a persistent, real-time
 * observer that drives {@link AntigravityLiveSubagentWriter} so every `agy`
 * subagent becomes a true incremental DSH child Session (with live top-header
 * catalog, running pulse, native token/timing projections, multi-turn `send_message`
 * continuation, and peer-to-peer subagent tracking).
 */
import { closeSync, existsSync, openSync, readFileSync, readSync, statSync } from 'node:fs'
import { SessionId } from '@deepseek-ai/dsh-session'
import type { ExternalDelegationObservation } from '../../domain/subagent/external-delegation.ts'
import type { AcpSidecar } from '../../persistence/sidecar.ts'
import {
  resolveAgyBrainRoot,
  resolveAgyFullTranscriptPath,
  resolveAgyTranscriptPath,
} from '../../runtime/process/agy-transcript-path.ts'
import {
  unquoteTranscriptArg,
  type AntigravityLiveSubagentWriter,
  type NormalizedAgyStep,
} from './antigravity-live-writer.ts'

export { resolveAgyBrainRoot, resolveAgyFullTranscriptPath, resolveAgyTranscriptPath }

const FAST_POLL_MS = 500
const IDLE_POLL_MS = 3_000
const WAKE_HOT_MS = 8_000
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

export interface JsonlTailRecord {
  readonly lineIndex: number
  readonly obj: Record<string, unknown>
}

export interface ParentSpawnRecord {
  readonly conversationId: string
  readonly role?: string | undefined
  readonly typeName?: string | undefined
  readonly prompt?: string | undefined
  readonly createdAt?: number | undefined
}

export interface ParentTerminationSignal {
  readonly key: string
  readonly stepIndex: number
  readonly vendorChildId?: string | undefined
  readonly all?: boolean | undefined
  readonly kind: 'error' | 'aborted'
  readonly message: string
}

interface ParentWatchState {
  readonly acpSessionId: string
  dshSessionId?: string | undefined
  bindingGeneration: number
  cwd?: string | undefined
  delegationDepth: number
  readonly tailer: SafeJsonlTailer
  readonly knownChildIds: Set<string>
  readonly seenTerminationKeys: Set<string>
}

interface PendingSpawnInfo {
  readonly toolCallId?: string | undefined
  readonly dshSessionId: string
  readonly acpSessionId: string
  readonly bindingGeneration: number
  readonly parentCwd?: string | undefined
  readonly parentDelegationDepth: number
  readonly role: string
  readonly typeName: string
  readonly prompt: string
  readonly startedAt: number
}

interface WatchedChildEntry {
  readonly vendorChildId: string
  readonly parentDshSessionId?: string | undefined
  tailer: SafeJsonlTailer
  hotUntil: number
  lastTurnOpen: boolean
}

export interface AntigravitySubagentTrackerDeps {
  readonly sidecar?: AcpSidecar | undefined
  readonly profileId?: string | undefined
  readonly liveWriter?: AntigravityLiveSubagentWriter | undefined
  readonly getLiveWriter?: (() => AntigravityLiveSubagentWriter | undefined) | undefined
  readonly onChildSettled?:
    | ((event: {
        readonly parentDshSessionId?: string | undefined
        readonly vendorChildId: string
        readonly dshChildSessionId?: string | undefined
      }) => void)
    | undefined
  readonly log?: { warn?: (message: string) => void } | ((message: string) => void) | undefined
  readonly brainRoot?: string | undefined
}

function isEnoent(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && (error as { code?: unknown }).code === 'ENOENT'
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/**
 * UTF-8-safe incremental line tailer that never splits multi-byte characters across
 * chunk boundaries and automatically resets when the file is truncated or replaced.
 */
export class SafeJsonlTailer {
  readonly filePath: string
  readonly fullFilePath: string | undefined
  private readonly onWarn: ((message: string) => void) | undefined
  private offset = 0
  private inode: number | undefined
  lastMtimeMs = 0
  private lastSize = 0
  private remainder: Buffer = Buffer.alloc(0)
  private lines: JsonlTailRecord[] = []
  private readonly fullLineCache = new Map<number, Record<string, unknown>>()
  private readonly lastIoErrorByOp = new Map<string, string>()
  private fullTranscriptLines?: string[]
  private fullTranscriptStamp?: string

  constructor(filePath: string, fullFilePath?: string, onWarn?: (message: string) => void) {
    this.filePath = filePath
    this.fullFilePath = fullFilePath
    this.onWarn = onWarn
  }

  private warnIoOnce(opKey: string, error: unknown, message: string): void {
    const signature = errorMessage(error)
    if (this.lastIoErrorByOp.get(opKey) === signature) return
    this.lastIoErrorByOp.set(opKey, signature)
    this.onWarn?.(message)
  }

  private clearIoError(opKey: string): void {
    this.lastIoErrorByOp.delete(opKey)
  }

  hasFileChanged(): boolean {
    let st
    try {
      st = statSync(this.filePath)
      this.clearIoError('stat')
    } catch (error) {
      if (isEnoent(error)) {
        this.clearIoError('stat')
      } else {
        this.warnIoOnce('stat', error, `dsh-acp: failed to stat transcript ${this.filePath}: ${errorMessage(error)}`)
      }
      return false
    }
    return st.ino !== this.inode || st.size !== this.lastSize || st.mtimeMs !== this.lastMtimeMs
  }

  reset(): void {
    this.offset = 0
    this.inode = undefined
    this.lastMtimeMs = 0
    this.lastSize = 0
    this.remainder = Buffer.alloc(0)
    this.lines = []
    this.fullLineCache.clear()
    this.lastIoErrorByOp.clear()
  }

  poll(): { changed: boolean; records: readonly JsonlTailRecord[] } {
    let st
    try {
      st = statSync(this.filePath)
      this.clearIoError('stat')
    } catch (error) {
      if (isEnoent(error)) {
        this.clearIoError('stat')
      } else {
        this.warnIoOnce('stat', error, `dsh-acp: failed to stat transcript ${this.filePath}: ${errorMessage(error)}`)
      }
      return { changed: false, records: this.lines }
    }
    if (this.inode !== undefined && (st.ino !== this.inode || st.size < this.offset)) {
      this.reset()
    }
    this.inode = st.ino
    this.lastMtimeMs = st.mtimeMs
    if (st.size <= this.offset) {
      this.lastSize = st.size
      return { changed: false, records: this.lines }
    }
    const toRead = st.size - this.offset
    const buf = Buffer.allocUnsafe(toRead)
    let fd: number | undefined
    let bytesRead = 0
    try {
      fd = openSync(this.filePath, 'r')
      while (bytesRead < toRead) {
        const n = readSync(fd, buf, bytesRead, toRead - bytesRead, this.offset + bytesRead)
        if (n <= 0) break
        bytesRead += n
      }
      this.clearIoError('read')
    } catch (error) {
      if (isEnoent(error)) {
        this.clearIoError('read')
      } else {
        this.warnIoOnce('read', error, `dsh-acp: failed to read transcript ${this.filePath}: ${errorMessage(error)}`)
      }
      return { changed: false, records: this.lines }
    } finally {
      if (fd !== undefined) {
        try {
          closeSync(fd)
        } catch {
          /* fd close during read teardown */
        }
      }
    }
    if (bytesRead <= 0) return { changed: false, records: this.lines }
    this.offset += bytesRead
    this.lastSize = this.offset

    const combined =
      this.remainder.length > 0 ? Buffer.concat([this.remainder, buf.subarray(0, bytesRead)]) : buf.subarray(0, bytesRead)

    let start = 0
    let appended = false
    while (start < combined.length) {
      const nl = combined.indexOf(0x0a, start)
      if (nl === -1) break
      const rawLine = combined.subarray(start, nl).toString('utf8').replace(/\r$/, '').trim()
      start = nl + 1
      if (rawLine.length === 0) continue
      try {
        const parsed = JSON.parse(rawLine) as Record<string, unknown>
        const lineIndex = this.lines.length
        const hydrated = this.hydrateIfTruncated(lineIndex, parsed)
        this.lines.push({ lineIndex, obj: hydrated })
        appended = true
      } catch (error) {
        // Corrupt line inside an already newline-terminated slot; skip without losing offset
        this.onWarn?.(
          `dsh-acp: skipped malformed JSONL line in ${this.filePath} at index ${this.lines.length}: ${errorMessage(error)}`,
        )
      }
    }
    this.remainder = start < combined.length ? Buffer.from(combined.subarray(start)) : Buffer.alloc(0)
    return { changed: appended, records: this.lines }
  }

  private getFullTranscriptLines(): string[] {
    const stat = statSync(this.fullFilePath!)
    const stamp = `${stat.ino}:${stat.size}:${stat.mtimeMs}`
    if (this.fullTranscriptStamp === stamp && this.fullTranscriptLines) return this.fullTranscriptLines
    const lines = readFileSync(this.fullFilePath!, 'utf8').split(/\r?\n/)
    this.fullTranscriptStamp = stamp
    this.fullTranscriptLines = lines
    return lines
  }

  private hydrateIfTruncated(lineIndex: number, obj: Record<string, unknown>): Record<string, unknown> {
    if (!obj || typeof obj !== 'object') return obj
    const truncated = obj.truncated_fields
    if (!Array.isArray(truncated) || truncated.length === 0 || !this.fullFilePath) return obj
    if (this.fullLineCache.has(lineIndex)) return this.fullLineCache.get(lineIndex)!
    if (!existsSync(this.fullFilePath)) return obj
    try {
      const fullLines = this.getFullTranscriptLines()
      let fullObj: Record<string, unknown> | undefined
      if (lineIndex < fullLines.length && fullLines[lineIndex]!.trim().length > 0) {
        const candidate = JSON.parse(fullLines[lineIndex]!) as Record<string, unknown>
        if (candidate.step_index === obj.step_index && candidate.type === obj.type) {
          fullObj = candidate
        }
      }
      if (!fullObj) {
        for (let i = fullLines.length - 1; i >= 0; i--) {
          const line = fullLines[i]!.trim()
          if (!line) continue
          if (
            !line.includes(`"step_index": ${String(obj.step_index)}`) &&
            !line.includes(`"step_index":${String(obj.step_index)}`)
          )
            continue
          try {
            const candidate = JSON.parse(line) as Record<string, unknown>
            if (candidate.step_index === obj.step_index && candidate.type === obj.type) {
              fullObj = candidate
              break
            }
          } catch {
            /* skip */
          }
        }
      }
      if (fullObj) {
        this.clearIoError(`hydrate:${lineIndex}`)
        this.fullLineCache.set(lineIndex, fullObj)
        return fullObj
      }
      this.clearIoError(`hydrate:${lineIndex}`)
    } catch (error) {
      if (isEnoent(error)) {
        this.clearIoError(`hydrate:${lineIndex}`)
      } else {
        this.warnIoOnce(
          `hydrate:${lineIndex}`,
          error,
          `dsh-acp: failed to hydrate truncated transcript line ${lineIndex} from ${this.fullFilePath}: ${errorMessage(error)}`,
        )
      }
    }
    return obj
  }
}

export function normalizeAgyTranscriptSteps(records: readonly JsonlTailRecord[]): NormalizedAgyStep[] {
  const byStep = new Map<number, NormalizedAgyStep>()
  for (const { obj } of records) {
    if (!obj || typeof obj !== 'object') continue
    const stepIndex = Number(obj.step_index)
    if (!Number.isInteger(stepIndex) || stepIndex < 0) continue
    const rawToolCalls = obj.tool_calls
    const toolCalls = Array.isArray(rawToolCalls)
      ? rawToolCalls
          .filter(
            (tc): tc is { name: string; args?: Record<string, unknown> } =>
              tc !== null && typeof tc === 'object' && typeof (tc as { name?: unknown }).name === 'string',
          )
          .map((tc) => ({
            name: tc.name,
            args: tc.args && typeof tc.args === 'object' && !Array.isArray(tc.args) ? tc.args : {},
          }))
      : []
    byStep.set(stepIndex, {
      stepIndex,
      type: typeof obj.type === 'string' ? obj.type : 'UNKNOWN',
      status: typeof obj.status === 'string' ? obj.status : undefined,
      model: typeof obj.model === 'string' ? obj.model : undefined,
      thinking: typeof obj.thinking === 'string' ? obj.thinking : '',
      content: typeof obj.content === 'string' ? obj.content : '',
      error: typeof obj.error === 'string' ? obj.error : undefined,
      toolCalls,
      inputTokens: Number.isFinite(obj.input_tokens) ? Number(obj.input_tokens) : undefined,
      cacheReadTokens: Number.isFinite(obj.cache_read_tokens) ? Number(obj.cache_read_tokens) : undefined,
      outputTokens: Number.isFinite(obj.output_tokens) ? Number(obj.output_tokens) : undefined,
    })
  }
  return [...byStep.values()].sort((a, b) => a.stepIndex - b.stepIndex)
}

export function extractParentSpawnRecords(records: readonly JsonlTailRecord[]): ParentSpawnRecord[] {
  const pendingInvokeCalls: Array<{ role: string; typeName: string; prompt: string }> = []
  const spawns: ParentSpawnRecord[] = []
  for (const { obj } of records) {
    if (!obj || typeof obj !== 'object') continue
    if (obj.type === 'PLANNER_RESPONSE' && Array.isArray(obj.tool_calls)) {
      for (const tc of obj.tool_calls as Array<{ name?: unknown; args?: Record<string, unknown> }>) {
        if (tc?.name === 'invoke_subagent' && tc.args && typeof tc.args === 'object') {
          pendingInvokeCalls.push({
            role: String(unquoteTranscriptArg(tc.args.Role) ?? '').trim(),
            typeName: String(unquoteTranscriptArg(tc.args.TypeName) ?? '').trim(),
            prompt: String(unquoteTranscriptArg(tc.args.Prompt) ?? '').trim(),
          })
        }
      }
    }
    if (obj.type === 'GENERIC' && typeof obj.content === 'string' && obj.content.includes('Created the following subagent:')) {
      const match = obj.content.match(/Created the following subagent:\s*(\{[\s\S]*?\})/)
      if (!match) continue
      try {
        const payload = JSON.parse(match[1]!) as { conversationId?: unknown }
        const conversationId = typeof payload.conversationId === 'string' ? payload.conversationId.trim() : ''
        if (!UUID_RE.test(conversationId)) continue
        const createdMatch = obj.content.match(/^Created At:\s*(.+)$/m)
        const createdAt = createdMatch ? Date.parse(createdMatch[1]!.trim()) : NaN
        const invokeMeta = pendingInvokeCalls.shift()
        spawns.push({
          conversationId,
          role: invokeMeta?.role || undefined,
          typeName: invokeMeta?.typeName || undefined,
          prompt: invokeMeta?.prompt || undefined,
          createdAt: Number.isFinite(createdAt) ? createdAt : undefined,
        })
      } catch {
        /* malformed JSON block */
      }
    }
  }
  return spawns
}

export function extractParentTerminationSignals(records: readonly JsonlTailRecord[]): ParentTerminationSignal[] {
  const signals: ParentTerminationSignal[] = []
  for (const { obj } of records) {
    if (!obj || typeof obj !== 'object') continue
    const stepIndex = Number.isInteger(obj.step_index) ? Number(obj.step_index) : -1
    if (obj.type === 'SYSTEM_MESSAGE' && typeof obj.content === 'string') {
      const errMatch = obj.content.match(
        /with id\s+"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"\s+encountered an error and has either stopped(?:\s+or failed to start execution)?(?::\s*([^\r\n<]+))?/i,
      )
      if (errMatch) {
        signals.push({
          key: `err:${stepIndex}:${errMatch[1]!.toLowerCase()}`,
          stepIndex,
          vendorChildId: errMatch[1]!.toLowerCase(),
          kind: 'error',
          message: errMatch[2]?.trim() || 'Subagent encountered an error and stopped',
        })
        continue
      }
      if (obj.content.includes('All your subagents and background tasks have been stopped due to user force cancellation')) {
        signals.push({
          key: `force-cancel:${stepIndex}`,
          stepIndex,
          all: true,
          kind: 'aborted',
          message: 'Stopped due to user force cancellation',
        })
        continue
      }
    }
    if (obj.type === 'PLANNER_RESPONSE' && Array.isArray(obj.tool_calls)) {
      for (const tc of obj.tool_calls as Array<{ name?: unknown; args?: Record<string, unknown> }>) {
        if (tc?.name !== 'manage_subagents' || !tc.args || typeof tc.args !== 'object') continue
        const action = String(unquoteTranscriptArg(tc.args.Action) ?? '')
          .trim()
          .toLowerCase()
        if (action === 'kill_all') {
          signals.push({
            key: `kill-all:${stepIndex}`,
            stepIndex,
            all: true,
            kind: 'aborted',
            message: 'Terminated by parent manage_subagents(kill_all)',
          })
        } else if (action === 'kill') {
          const rawIds = unquoteTranscriptArg(tc.args.ConversationIds)
          const ids = Array.isArray(rawIds) ? rawIds : []
          for (const rawId of ids) {
            const cid = typeof rawId === 'string' ? rawId.trim().toLowerCase() : ''
            if (UUID_RE.test(cid)) {
              signals.push({
                key: `kill:${stepIndex}:${cid}`,
                stepIndex,
                vendorChildId: cid,
                kind: 'aborted',
                message: 'Terminated by parent manage_subagents(kill)',
              })
            }
          }
        }
      }
    }
  }
  return signals
}

function extractConversationIdFromResult(raw: unknown): string | undefined {
  if (!raw) return undefined
  const text = typeof raw === 'string' ? raw : JSON.stringify(raw)
  const jsonMatch = text.match(/"conversationId"\s*:\s*"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"/i)
  if (jsonMatch) return jsonMatch[1]!.toLowerCase()
  return undefined
}

export class AntigravitySubagentTracker {
  private readonly sidecar: AcpSidecar | undefined
  private readonly profileId: string
  private readonly liveWriter: AntigravityLiveSubagentWriter | undefined
  private readonly getLiveWriter: (() => AntigravityLiveSubagentWriter | undefined) | undefined
  private readonly onChildSettled: AntigravitySubagentTrackerDeps['onChildSettled']
  private readonly log: AntigravitySubagentTrackerDeps['log']
  private readonly brainRoot: string

  private readonly parents = new Map<string, ParentWatchState>()
  private readonly pendingSpawns = new Map<string, PendingSpawnInfo>()
  private readonly children = new Map<string, WatchedChildEntry>()
  private readonly seenWakeToolCalls = new Set<string>()
  private readonly bootstrappedParents = new Set<string>()

  private fastTimer: ReturnType<typeof setInterval> | undefined
  private idleTimer: ReturnType<typeof setInterval> | undefined
  private pollingFast = false
  private pollingIdle = false
  private disposed = false

  constructor(deps: AntigravitySubagentTrackerDeps) {
    this.sidecar = deps.sidecar
    this.profileId = deps.profileId ?? 'antigravity'
    this.liveWriter = deps.liveWriter
    this.getLiveWriter = deps.getLiveWriter
    this.onChildSettled = deps.onChildSettled
    this.log = deps.log
    this.brainRoot = deps.brainRoot ?? resolveAgyBrainRoot()
  }

  private warn(message: string): void {
    if (typeof this.log === 'function') this.log(message)
    else this.log?.warn?.(message)
  }

  private writer(): AntigravityLiveSubagentWriter | undefined {
    return this.liveWriter ?? this.getLiveWriter?.()
  }

  async bootstrapFromSidecar(): Promise<void> {
    if (this.disposed || !this.sidecar) return
    const w = this.writer()
    if (!w) return
    const stored = this.sidecar.listLiveSubagentChildren?.() ?? []
    for (const rec of stored) {
      const entry = this.ensureChildTracked(rec.vendorChildId, rec.parentDshSessionId, false)
      const { records } = entry.tailer.poll()
      if (records.length > 0) {
        await w
          .syncSteps(rec.vendorChildId, normalizeAgyTranscriptSteps(records), {
            forceRunning: false,
            isBootstrap: true,
            fileMtimeMs: entry.tailer.lastMtimeMs,
          })
          .catch((error: unknown) => {
            this.warn(
              `dsh-acp: failed to sync bootstrapped agy child ${rec.vendorChildId}: ${errorMessage(error)}`,
            )
          })
      }
    }
    try {
      const bindings = (await this.sidecar.listBindings?.()) ?? []
      for (const entry of bindings) {
        const binding = entry?.binding
        if (!binding || binding.provider !== `acp-${this.profileId}`) continue
        if (typeof binding.agentSessionId !== 'string' || !UUID_RE.test(binding.agentSessionId)) continue
        await this.adoptHistoricalChildrenForParent({
          dshSessionId: entry.dshSessionId,
          acpSessionId: binding.agentSessionId,
          bindingGeneration: binding.generation ?? 1,
          cwd: binding.canonicalCwd,
        })
      }
    } catch (error) {
      this.warn(
        `dsh-acp: antigravity subagent bootstrap failed: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
    this.ensureTimers()
    await this.pollFast().catch((error: unknown) => {
      this.warn(`dsh-acp: antigravity subagent initial poll failed: ${errorMessage(error)}`)
    })
  }

  async adoptHistoricalChildrenForParent(info: {
    readonly dshSessionId: string
    readonly acpSessionId: string
    readonly bindingGeneration?: number
    readonly cwd?: string | undefined
    readonly parentDelegationDepth?: number | undefined
  }): Promise<void> {
    if (this.disposed || !info.acpSessionId || !UUID_RE.test(info.acpSessionId)) return
    if (this.bootstrappedParents.has(info.dshSessionId)) return
    this.bootstrappedParents.add(info.dshSessionId)
    const w = this.writer()
    if (!w) return
    const parentTranscript = resolveAgyTranscriptPath(info.acpSessionId, this.brainRoot)
    const parentFull = resolveAgyFullTranscriptPath(info.acpSessionId, this.brainRoot)
    if (!parentTranscript || !existsSync(parentTranscript)) return

    const legacyIdByVendor = new Map<string, string>()
    try {
      const acts = (await this.sidecar?.activitySnapshot?.(SessionId(info.dshSessionId), 200)) ?? []
      for (const act of acts) {
        if (!act.rawDetail) continue
        try {
          const parsed = JSON.parse(act.rawDetail) as {
            projectedChildSessionId?: unknown
            childConversationId?: unknown
          }
          if (typeof parsed.projectedChildSessionId === 'string' && parsed.projectedChildSessionId.length > 0) {
            if (typeof parsed.childConversationId === 'string' && UUID_RE.test(parsed.childConversationId)) {
              legacyIdByVendor.set(parsed.childConversationId.toLowerCase(), parsed.projectedChildSessionId)
            } else if (typeof act.activityId === 'string') {
              const m = act.activityId.match(/:delegated-record:([0-9a-f-]{36})$/i)
              if (m) legacyIdByVendor.set(m[1]!.toLowerCase(), parsed.projectedChildSessionId)
            }
          }
        } catch {
          /* ignore non-JSON detail */
        }
      }
    } catch (error) {
      this.warn(
        `dsh-acp: failed to read activity snapshot for legacy agy child adoption (${info.dshSessionId}): ${errorMessage(error)}`,
      )
    }

    const tailer = new SafeJsonlTailer(parentTranscript, parentFull, (msg) => this.warn(msg))
    const { records } = tailer.poll()
    const spawns = extractParentSpawnRecords(records)
    for (const sp of spawns) {
      const vendorId = sp.conversationId.toLowerCase()
      const childPath = resolveAgyTranscriptPath(vendorId, this.brainRoot)
      if (!childPath || !existsSync(childPath)) continue
      const childTailer = new SafeJsonlTailer(
        childPath,
        resolveAgyFullTranscriptPath(vendorId, this.brainRoot),
        (msg) => this.warn(msg),
      )
      const initialSteps = normalizeAgyTranscriptSteps(childTailer.poll().records)
      await w
        .registerChild({
          vendorChildId: vendorId,
          existingDshChildSessionId: legacyIdByVendor.get(vendorId),
          parentDshSessionId: info.dshSessionId,
          rootAcpSessionId: info.acpSessionId,
          profileId: this.profileId,
          profileKind: 'antigravity',
          bindingGeneration: info.bindingGeneration ?? 1,
          label: sp.role || sp.typeName || 'Subagent',
          cwd: info.cwd,
          delegationDepth: (info.parentDelegationDepth ?? 0) + 1,
          transcriptPath: childPath,
          createdAt: sp.createdAt,
          initialSteps,
        })
        .catch((err) => {
          this.warn(
            `dsh-acp: failed to adopt historical agy child ${vendorId}: ${err instanceof Error ? err.message : String(err)}`,
          )
        })
      const entry = this.ensureChildTracked(vendorId, info.dshSessionId, false)
      entry.tailer = childTailer
      const res = await w
        .syncSteps(vendorId, initialSteps, {
          forceRunning: false,
          isBootstrap: true,
          fileMtimeMs: childTailer.lastMtimeMs,
        })
        .catch((error: unknown) => {
          this.warn(`dsh-acp: failed to sync historical agy child ${vendorId}: ${errorMessage(error)}`)
          return undefined
        })
      if (res) {
        entry.lastTurnOpen = res.turnOpen === true
      }
    }
    const termSignals = extractParentTerminationSignals(records)
    const parentState = this.parents.get(info.acpSessionId)
    for (const sig of termSignals) {
      parentState?.seenTerminationKeys?.add(sig.key)
    }
    await this.applyTerminationSignals(info.dshSessionId, termSignals, true)
  }

  private async applyTerminationSignals(
    parentDshSessionId: string | undefined,
    signals: readonly ParentTerminationSignal[],
    onlyIfOpen = false,
  ): Promise<void> {
    if (!Array.isArray(signals) || signals.length === 0) return
    const w = this.writer()
    if (!w || this.disposed) return
    for (const sig of signals) {
      if (sig.all) {
        for (const [vendorId, entry] of this.children.entries()) {
          if (parentDshSessionId && entry.parentDshSessionId !== parentDshSessionId) continue
          if (onlyIfOpen && !entry.lastTurnOpen) continue
          entry.hotUntil = 0
          entry.lastTurnOpen = false
          await w.markChildTerminated(vendorId, { kind: sig.kind, message: sig.message }).catch((error: unknown) => {
            this.warn(`dsh-acp: failed to mark agy child ${vendorId} terminated: ${errorMessage(error)}`)
          })
        }
      } else if (sig.vendorChildId) {
        const entry = this.children.get(sig.vendorChildId)
        if (onlyIfOpen && entry && !entry.lastTurnOpen) continue
        if (entry) {
          entry.hotUntil = 0
          entry.lastTurnOpen = false
        }
        await w
          .markChildTerminated(sig.vendorChildId, { kind: sig.kind, message: sig.message })
          .catch((error: unknown) => {
            this.warn(`dsh-acp: failed to mark agy child ${sig.vendorChildId} terminated: ${errorMessage(error)}`)
          })
      }
    }
  }

  primeParent(
    acpSessionId: string,
    meta: {
      readonly dshSessionId?: string
      readonly bindingGeneration?: number
      readonly parentCwd?: string
      readonly parentDelegationDepth?: number
    } = {},
  ): void {
    if (this.disposed || typeof acpSessionId !== 'string' || !UUID_RE.test(acpSessionId)) return
    let state = this.parents.get(acpSessionId)
    if (!state) {
      const transcriptPath = resolveAgyTranscriptPath(acpSessionId, this.brainRoot)
      const fullPath = resolveAgyFullTranscriptPath(acpSessionId, this.brainRoot)
      if (!transcriptPath) return
      state = {
        acpSessionId,
        dshSessionId: meta.dshSessionId,
        bindingGeneration: meta.bindingGeneration ?? 1,
        cwd: meta.parentCwd,
        delegationDepth: meta.parentDelegationDepth ?? 0,
        tailer: new SafeJsonlTailer(transcriptPath, fullPath, (msg) => this.warn(msg)),
        knownChildIds: new Set(),
        seenTerminationKeys: new Set(),
      }
      this.parents.set(acpSessionId, state)
      const initialPoll = state.tailer.poll()
      for (const sig of extractParentTerminationSignals(initialPoll.records)) {
        state.seenTerminationKeys.add(sig.key)
      }
      if (meta.dshSessionId) {
        void this.adoptHistoricalChildrenForParent({
          dshSessionId: meta.dshSessionId,
          acpSessionId,
          bindingGeneration: meta.bindingGeneration ?? 1,
          cwd: meta.parentCwd,
          parentDelegationDepth: meta.parentDelegationDepth ?? 0,
        })
      }
    } else {
      if (meta.dshSessionId) state.dshSessionId = meta.dshSessionId
      if (meta.parentCwd) state.cwd = meta.parentCwd
      if (typeof meta.bindingGeneration === 'number') state.bindingGeneration = meta.bindingGeneration
      if (typeof meta.parentDelegationDepth === 'number') state.delegationDepth = meta.parentDelegationDepth
    }
    state.tailer.poll()
    this.ensureTimers()
  }

  trackToolCall(info: {
    readonly turnToken?: string
    readonly dshSessionId: string
    readonly acpSessionId: string
    readonly bindingGeneration?: number
    readonly parentCwd?: string
    readonly parentDelegationDepth?: number
    readonly anchor?: string
    readonly contentIndex?: number
    readonly toolCallId: string
    readonly rawInput?: Record<string, unknown>
    readonly startedAt?: number
  }): void {
    if (this.disposed || !info || !info.toolCallId) return
    this.primeParent(info.acpSessionId, info)
    if (this.pendingSpawns.has(info.toolCallId)) return
    const rawIn = info.rawInput && typeof info.rawInput === 'object' ? info.rawInput : {}
    this.pendingSpawns.set(info.toolCallId, {
      toolCallId: info.toolCallId,
      dshSessionId: info.dshSessionId,
      acpSessionId: info.acpSessionId,
      bindingGeneration: info.bindingGeneration ?? 1,
      parentCwd: info.parentCwd,
      parentDelegationDepth: info.parentDelegationDepth ?? 0,
      role: typeof rawIn.Role === 'string' ? rawIn.Role.trim() : '',
      typeName: typeof rawIn.TypeName === 'string' ? rawIn.TypeName.trim() : '',
      prompt: typeof rawIn.Prompt === 'string' ? rawIn.Prompt.trim() : '',
      startedAt: info.startedAt ?? Date.now(),
    })
    this.ensureTimers()
    void this.pollFast().catch((error: unknown) => {
      this.warn(`dsh-acp: antigravity subagent poll after trackToolCall failed: ${errorMessage(error)}`)
    })
  }

  onToolCallResult(anchorOrToolId: string, maybeToolId?: string, maybeStatus?: unknown, rawOutput?: unknown): void {
    if (this.disposed) return
    const toolCallId =
      typeof maybeToolId === 'string' && this.pendingSpawns.has(maybeToolId) ? maybeToolId : anchorOrToolId
    const status = typeof maybeToolId === 'string' && this.pendingSpawns.has(maybeToolId) ? maybeStatus : maybeToolId
    const output = typeof maybeToolId === 'string' && this.pendingSpawns.has(maybeToolId) ? rawOutput : maybeStatus
    const pending = this.pendingSpawns.get(toolCallId)
    if (!pending) return
    if (status === 'failed' || status === 'cancelled') {
      this.pendingSpawns.delete(toolCallId)
      return
    }
    const directId = extractConversationIdFromResult(output)
    if (directId) {
      this.pendingSpawns.delete(toolCallId)
      void this.bindSpawnedChild(directId, pending)
    } else {
      void this.pollFast().catch((error: unknown) => {
        this.warn(`dsh-acp: antigravity subagent poll after tool result failed: ${errorMessage(error)}`)
      })
    }
  }

  wakeChildByConversationId(info: {
    readonly turnToken?: string
    readonly dshSessionId?: string
    readonly acpSessionId?: string
    readonly bindingGeneration?: number
    readonly parentCwd?: string
    readonly parentDelegationDepth?: number
    readonly anchor?: string
    readonly contentIndex?: number
    readonly toolCallId?: string
    readonly childConversationId: string
    readonly message?: unknown
    readonly startedAt?: number
  }): void {
    if (this.disposed || !info || typeof info.childConversationId !== 'string') return
    const vendorId = info.childConversationId.trim().toLowerCase()
    if (!UUID_RE.test(vendorId)) return
    if (info.toolCallId) {
      if (this.seenWakeToolCalls.has(info.toolCallId)) return
      this.seenWakeToolCalls.add(info.toolCallId)
      if (this.seenWakeToolCalls.size > 500) {
        const oldest = this.seenWakeToolCalls.values().next().value
        if (oldest !== undefined) this.seenWakeToolCalls.delete(oldest)
      }
    }
    if (info.acpSessionId) {
      this.primeParent(info.acpSessionId, info)
    }
    void this.wakePeerOrChild(vendorId, info.dshSessionId, info)
  }

  async wakePeerOrChild(
    vendorId: string,
    parentDshSessionId?: string,
    meta: {
      readonly acpSessionId?: string
      readonly bindingGeneration?: number
      readonly parentCwd?: string
      readonly parentDelegationDepth?: number
    } = {},
  ): Promise<void> {
    const w = this.writer()
    if (!w || this.disposed) return
    let existing = this.sidecar?.getLiveSubagentChildByVendorId?.(vendorId)
    if (!existing && meta.acpSessionId && parentDshSessionId) {
      await this.adoptHistoricalChildrenForParent({
        dshSessionId: parentDshSessionId,
        acpSessionId: meta.acpSessionId,
        bindingGeneration: meta.bindingGeneration ?? 1,
        cwd: meta.parentCwd,
        parentDelegationDepth: meta.parentDelegationDepth ?? 0,
      })
      existing = this.sidecar?.getLiveSubagentChildByVendorId?.(vendorId)
    }
    if (!existing && parentDshSessionId && meta.acpSessionId) {
      const childPath = resolveAgyTranscriptPath(vendorId, this.brainRoot)
      if (childPath) {
        existing = await w
          .registerChild({
            vendorChildId: vendorId,
            parentDshSessionId,
            rootAcpSessionId: meta.acpSessionId,
            profileId: this.profileId,
            profileKind: 'antigravity',
            bindingGeneration: meta.bindingGeneration ?? 1,
            label: 'Subagent',
            cwd: meta.parentCwd,
            delegationDepth: (meta.parentDelegationDepth ?? 0) + 1,
            transcriptPath: childPath,
            createdAt: Date.now(),
          })
          .catch((error: unknown) => {
            this.warn(`dsh-acp: failed to register woken agy child ${vendorId}: ${errorMessage(error)}`)
            return undefined
          })
      }
    }
    const entry = this.ensureChildTracked(vendorId, existing?.parentDshSessionId ?? parentDshSessionId, true)
    entry.hotUntil = Date.now() + WAKE_HOT_MS
    w.signalWakeRunning(vendorId)
    this.ensureTimers()
    await this.pollSingleChild(vendorId, entry).catch((error: unknown) => {
      this.warn(`dsh-acp: failed to poll woken agy child ${vendorId}: ${errorMessage(error)}`)
    })
  }

  private ensureChildTracked(vendorId: string, parentDshSessionId?: string, hot = false): WatchedChildEntry {
    const id = vendorId.toLowerCase()
    let entry = this.children.get(id)
    if (!entry) {
      const transcriptPath = resolveAgyTranscriptPath(id, this.brainRoot) ?? ''
      const fullPath = resolveAgyFullTranscriptPath(id, this.brainRoot)
      entry = {
        vendorChildId: id,
        parentDshSessionId,
        tailer: new SafeJsonlTailer(transcriptPath, fullPath, (msg) => this.warn(msg)),
        hotUntil: hot ? Date.now() + WAKE_HOT_MS : 0,
        lastTurnOpen: false,
      }
      this.children.set(id, entry)
    } else if (hot) {
      entry.hotUntil = Math.max(entry.hotUntil, Date.now() + WAKE_HOT_MS)
    }
    return entry
  }

  private async bindSpawnedChild(vendorId: string, pending: PendingSpawnInfo): Promise<void> {
    const id = vendorId.toLowerCase()
    const w = this.writer()
    if (!w || this.disposed) return
    const childPath = resolveAgyTranscriptPath(id, this.brainRoot)
    if (!childPath) return
    const parentState = this.parents.get(pending.acpSessionId)
    parentState?.knownChildIds.add(id)
    await w
      .registerChild({
        vendorChildId: id,
        parentDshSessionId: pending.dshSessionId,
        rootAcpSessionId: pending.acpSessionId,
        profileId: this.profileId,
        profileKind: 'antigravity',
        bindingGeneration: pending.bindingGeneration ?? 1,
        label: pending.role || pending.typeName || 'Subagent',
        cwd: pending.parentCwd,
        delegationDepth: (pending.parentDelegationDepth ?? 0) + 1,
        transcriptPath: childPath,
        createdAt: pending.startedAt,
      })
      .catch((err) => {
        this.warn(
          `dsh-acp: failed to register live agy child ${id}: ${err instanceof Error ? err.message : String(err)}`,
        )
      })
    const entry = this.ensureChildTracked(id, pending.dshSessionId, true)
    w.signalWakeRunning(id)
    this.ensureTimers()
    await this.pollSingleChild(id, entry).catch((error: unknown) => {
      this.warn(`dsh-acp: failed to poll newly bound agy child ${id}: ${errorMessage(error)}`)
    })
  }

  private ensureTimers(): void {
    if (this.disposed) return
    if (!this.fastTimer) {
      this.fastTimer = setInterval(() => {
        void this.pollFast().catch((error: unknown) => {
          this.warn(`dsh-acp: antigravity subagent fast poll failed: ${errorMessage(error)}`)
        })
      }, FAST_POLL_MS)
      this.fastTimer.unref?.()
    }
    if (!this.idleTimer) {
      this.idleTimer = setInterval(() => {
        void this.pollIdle().catch((error: unknown) => {
          this.warn(`dsh-acp: antigravity subagent idle poll failed: ${errorMessage(error)}`)
        })
      }, IDLE_POLL_MS)
      this.idleTimer.unref?.()
    }
  }

  async pollFast(): Promise<void> {
    if (this.disposed || this.pollingFast) return
    this.pollingFast = true
    try {
      for (const parent of this.parents.values()) {
        const hasActiveChild = [...this.children.values()].some(
          (c) => c.parentDshSessionId === parent.dshSessionId && (c.lastTurnOpen || Date.now() < c.hotUntil),
        )
        if (!hasActiveChild && this.pendingSpawns.size === 0 && !parent.tailer.hasFileChanged()) continue
        const { changed, records } = parent.tailer.poll()
        if (!changed && this.pendingSpawns.size === 0) continue
        const spawns = extractParentSpawnRecords(records)
        for (const sp of spawns) {
          const vendorId = sp.conversationId.toLowerCase()
          if (parent.knownChildIds.has(vendorId)) continue
          if (this.sidecar?.getLiveSubagentChildByVendorId?.(vendorId)) {
            parent.knownChildIds.add(vendorId)
            this.ensureChildTracked(vendorId, parent.dshSessionId, false)
            continue
          }
          const matched = this.matchPendingSpawn(parent.acpSessionId, sp)
          if (matched) {
            if (matched.toolCallId) this.pendingSpawns.delete(matched.toolCallId)
            await this.bindSpawnedChild(vendorId, matched)
          } else if (parent.dshSessionId) {
            await this.bindSpawnedChild(vendorId, {
              dshSessionId: parent.dshSessionId,
              acpSessionId: parent.acpSessionId,
              bindingGeneration: parent.bindingGeneration,
              parentCwd: parent.cwd,
              parentDelegationDepth: parent.delegationDepth,
              role: sp.role || '',
              typeName: sp.typeName || '',
              prompt: sp.prompt || '',
              startedAt: sp.createdAt ?? Date.now(),
            })
          }
        }
        if (changed) {
          const freshSignals: ParentTerminationSignal[] = []
          for (const sig of extractParentTerminationSignals(records)) {
            if (parent.seenTerminationKeys.has(sig.key)) continue
            parent.seenTerminationKeys.add(sig.key)
            freshSignals.push(sig)
          }
          if (freshSignals.length > 0) {
            await this.applyTerminationSignals(parent.dshSessionId, freshSignals, false)
          }
        }
      }

      for (const [vendorId, entry] of this.children.entries()) {
        if (entry.lastTurnOpen || entry.hotUntil > 0) {
          await this.pollSingleChild(vendorId, entry)
        }
      }
    } finally {
      this.pollingFast = false
    }
  }

  async pollIdle(): Promise<void> {
    if (this.disposed || this.pollingIdle) return
    this.pollingIdle = true
    try {
      const now = Date.now()
      for (const [vendorId, entry] of this.children.entries()) {
        if (entry.lastTurnOpen || entry.hotUntil > 0) continue
        if (entry.tailer.hasFileChanged()) {
          entry.hotUntil = now + WAKE_HOT_MS
          await this.pollSingleChild(vendorId, entry)
        }
      }
    } finally {
      this.pollingIdle = false
    }
  }

  private async pollSingleChild(vendorId: string, entry: WatchedChildEntry): Promise<void> {
    const w = this.writer()
    if (!w || this.disposed) return
    const { changed, records } = entry.tailer.poll()
    const now = Date.now()
    const inWakeWindow = now < entry.hotUntil
    const wakeDeadline = entry.hotUntil
    if (!changed && !entry.lastTurnOpen && !wakeDeadline) return
    const steps = normalizeAgyTranscriptSteps(records)
    const result = await w.syncSteps(vendorId, steps, {
      forceRunning: inWakeWindow,
      fileMtimeMs: entry.tailer.lastMtimeMs,
    })
    if (!result) return
    entry.lastTurnOpen = result.turnOpen === true
    if (entry.hotUntil !== wakeDeadline) {
      if (entry.hotUntil > Date.now()) w.signalWakeRunning(vendorId)
      return
    }
    if (!inWakeWindow) entry.hotUntil = 0
    if (result.appended > 0 && !result.turnOpen) {
      entry.hotUntil = 0
      if (result.dshChildSessionId) w.setExternalRunning(result.dshChildSessionId, false)
      try {
        this.onChildSettled?.({
          parentDshSessionId: entry.parentDshSessionId,
          vendorChildId: vendorId,
          dshChildSessionId: result.dshChildSessionId,
        })
      } catch (error) {
        this.warn(
          `dsh-acp: onChildSettled callback failed for agy child ${vendorId}: ${errorMessage(error)}`,
        )
      }
    }
  }

  private matchPendingSpawn(acpSessionId: string, spawnRecord: ParentSpawnRecord): PendingSpawnInfo | undefined {
    const candidates = [...this.pendingSpawns.values()].filter((p) => p.acpSessionId === acpSessionId)
    if (candidates.length === 0) return undefined
    const exact = candidates.find(
      (p) => spawnRecord.role && p.role === spawnRecord.role && spawnRecord.prompt && p.prompt === spawnRecord.prompt,
    )
    if (exact) return exact
    if (spawnRecord.role) {
      const byRole = candidates.filter((p) => p.role === spawnRecord.role)
      if (byRole.length === 1) return byRole[0]
    }
    if (spawnRecord.prompt) {
      const prefix = spawnRecord.prompt.slice(0, 80)
      const byPrompt = candidates.filter((p) => p.prompt.startsWith(prefix))
      if (byPrompt.length === 1) return byPrompt[0]
    }
    if (candidates.length === 1) return candidates[0]
    return undefined
  }

  collectCompletedDelegationsForTurn(): Array<never> {
    return []
  }

  collectCompletedForTurn(_turnToken?: string): Array<{
    readonly observation: ExternalDelegationObservation
    readonly entry: { readonly anchor: string }
  }> {
    return []
  }

  markProjected(): void {
    /* no-op: handled directly by live writer */
  }

  setProjectedChild(_anchor?: string, _toolCallId?: string, _childSessionId?: string): void {
    /* no-op: handled directly by live writer */
  }

  markTurnEnded(_turnToken?: string, _committedBinding?: unknown): void {
    void this.pollFast().catch((error: unknown) => {
      this.warn(`dsh-acp: antigravity subagent poll after turn end failed: ${errorMessage(error)}`)
    })
  }

  dispose(): void {
    this.close()
  }

  close(): void {
    this.disposed = true
    if (this.fastTimer) {
      clearInterval(this.fastTimer)
      this.fastTimer = undefined
    }
    if (this.idleTimer) {
      clearInterval(this.idleTimer)
      this.idleTimer = undefined
    }
    this.parents.clear()
    this.pendingSpawns.clear()
    this.children.clear()
    this.seenWakeToolCalls.clear()
  }
}
