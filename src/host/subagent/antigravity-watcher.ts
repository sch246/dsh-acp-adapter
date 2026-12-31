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
import type { AcpSwarmView } from '../../contract/swarm.ts'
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
import {
  buildAcpSwarmView,
  extractBoardWakeTargets,
  readSwarmDiskState,
  resolveAgySwarmDir,
  sortWorkersTopologically,
  statSwarmFiles,
  type ParsedSwarmDiskState,
  type RawSwarmMember,
} from './antigravity-swarm.ts'

export { resolveAgyBrainRoot, resolveAgyFullTranscriptPath, resolveAgyTranscriptPath }

const FAST_POLL_MS = 500
const IDLE_POLL_MS = 3_000
const COLD_POLL_MS = 30_000
const CHILD_COLD_AFTER_MS = 10 * 60_000
const TAILER_CACHE_EVICT_IDLE_MS = 60_000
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

interface ParentSwarmState {
  readonly swarmDir: string
  lastStamp: string | null
  parsed: ParsedSwarmDiskState | null
  lastLatestSeq: number
  hotUntil: number
  lastEmittedViewKey: string | null
  readonly killedVendorIds: Set<string>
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
  readonly swarm: ParentSwarmState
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
  parentDshSessionId?: string | undefined
  rootDshSessionId?: string | undefined
  swarmAcpSessionId?: string | undefined
  tailer: SafeJsonlTailer
  hotUntil: number
  lastTurnOpen: boolean
  lastActiveMs: number
  lastColdCheckMs: number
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
  private fullTranscriptLines: string[] | undefined
  private fullTranscriptStamp: string | undefined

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

  getObservedStat(): { readonly inode: number; readonly size: number; readonly mtimeMs: number } | undefined {
    if (this.inode === undefined) return undefined
    return { inode: this.inode, size: this.lastSize, mtimeMs: this.lastMtimeMs }
  }

  hasCachedRecords(): boolean {
    return this.lines.length > 0 || this.fullLineCache.size > 0 || this.fullTranscriptLines !== undefined
  }

  /**
   * Seed file-stat observation without reading/parsing the transcript into RAM.
   * Subsequent `hasFileChanged()` returns false until the file actually mutates,
   * at which point `poll()` reloads cleanly from offset 0.
   */
  primeObservedStat(stat: { readonly inode: number; readonly size: number; readonly mtimeMs: number }): void {
    this.offset = 0
    this.inode = stat.inode
    this.lastSize = stat.size
    this.lastMtimeMs = stat.mtimeMs
    this.remainder = Buffer.alloc(0)
    this.lines = []
    this.fullLineCache.clear()
    this.fullTranscriptLines = undefined
    this.fullTranscriptStamp = undefined
  }

  /**
   * Release parsed records while retaining observed file-stat metadata so cold
   * sessions occupy ~O(1) RAM yet still detect future edits via `hasFileChanged()`.
   */
  evictMemoryCache(): void {
    if (
      this.lines.length === 0 &&
      this.fullLineCache.size === 0 &&
      this.fullTranscriptLines === undefined &&
      this.remainder.length === 0
    ) {
      return
    }
    this.offset = 0
    this.remainder = Buffer.alloc(0)
    this.lines = []
    this.fullLineCache.clear()
    this.fullTranscriptLines = undefined
    this.fullTranscriptStamp = undefined
  }

  reset(): void {
    this.offset = 0
    this.inode = undefined
    this.lastMtimeMs = 0
    this.lastSize = 0
    this.remainder = Buffer.alloc(0)
    this.lines = []
    this.fullLineCache.clear()
    this.fullTranscriptLines = undefined
    this.fullTranscriptStamp = undefined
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
    try {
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
    } finally {
      // Full-transcript line buffer only serves single-poll batch hydration; release immediately.
      this.fullTranscriptLines = undefined
      this.fullTranscriptStamp = undefined
    }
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
      createdAt: typeof obj.created_at === 'string' ? obj.created_at : undefined,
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
  private readonly swarmSubscribers = new Map<string, Set<() => void>>()
  private readonly swarmSyncInFlight = new Map<string, Promise<boolean>>()

  private fastTimer: ReturnType<typeof setInterval> | undefined
  private idleTimer: ReturnType<typeof setInterval> | undefined
  private pollingFast = false
  private pollingIdle = false
  private disposed = false
  private bootstrapPromise: Promise<void> | undefined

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
    if (!this.writer()) return
    if (this.bootstrapPromise !== undefined) return this.bootstrapPromise
    this.bootstrapPromise = this.runBootstrapFromSidecar().catch((error: unknown) => {
      this.bootstrapPromise = undefined
      throw error
    })
    return this.bootstrapPromise
  }

  private async runBootstrapFromSidecar(): Promise<void> {
    if (this.disposed || !this.sidecar) return
    const w = this.writer()
    if (!w) return
    const stored = this.sidecar.listLiveSubagentChildren?.() ?? []
    for (const rec of stored) {
      if (this.disposed) return
      const entry = this.ensureChildTracked(rec.vendorChildId, rec.parentDshSessionId, false)
      entry.lastActiveMs = rec.updatedAt || 0
      const recState = rec.state as {
        turnOpen?: unknown
        lastStepErrored?: unknown
        catalogPublished?: unknown
        syncedFileInode?: unknown
        syncedFileSize?: unknown
        syncedFileMtimeMs?: unknown
      }
      if (
        recState.turnOpen === false &&
        recState.lastStepErrored !== true &&
        recState.catalogPublished === true &&
        typeof recState.syncedFileInode === 'number' &&
        typeof recState.syncedFileSize === 'number' &&
        typeof recState.syncedFileMtimeMs === 'number'
      ) {
        try {
          const st = statSync(entry.tailer.filePath)
          if (
            st.ino === recState.syncedFileInode &&
            st.size === recState.syncedFileSize &&
            Math.trunc(st.mtimeMs) === Math.trunc(recState.syncedFileMtimeMs)
          ) {
            entry.tailer.primeObservedStat({ inode: st.ino, size: st.size, mtimeMs: st.mtimeMs })
            entry.lastTurnOpen = false
            continue
          }
        } catch {
          /* fall through to normal poll if transcript cannot be stat'd */
        }
      }
      const { records } = entry.tailer.poll()
      if (records.length > 0) {
        const observed = entry.tailer.getObservedStat()
        const res = await w
          .syncSteps(rec.vendorChildId, normalizeAgyTranscriptSteps(records), {
            forceRunning: false,
            isBootstrap: true,
            fileInode: observed?.inode,
            fileSize: observed?.size,
            fileMtimeMs: entry.tailer.lastMtimeMs,
          })
          .catch((error: unknown) => {
            this.warn(
              `dsh-acp: failed to sync bootstrapped agy child ${rec.vendorChildId}: ${errorMessage(error)}`,
            )
            return undefined
          })
        if (res) {
          entry.lastTurnOpen = res.turnOpen === true
          if (!res.running && !res.turnOpen) entry.tailer.evictMemoryCache()
        }
      } else {
        entry.tailer.evictMemoryCache()
      }
    }
    try {
      const bindings = (await this.sidecar.listBindings?.()) ?? []
      for (const entry of bindings) {
        if (this.disposed) return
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
    let parentStat: { readonly ino: number; readonly size: number; readonly mtimeMs: number } | undefined
    if (parentTranscript) {
      try {
        const st = statSync(parentTranscript)
        parentStat = { ino: st.ino, size: st.size, mtimeMs: st.mtimeMs }
      } catch {
        parentStat = undefined
      }
    }
    const hasParentTranscript = parentStat !== undefined
    const swarmDir = resolveAgySwarmDir(info.acpSessionId, this.brainRoot)
    const hasSwarm = swarmDir !== undefined && statSwarmFiles(swarmDir) !== null
    if (!hasParentTranscript && !hasSwarm) return

    if (hasParentTranscript && parentTranscript && parentStat) {
      const prevAdoption = this.sidecar?.getAntigravityParentAdoption?.(info.dshSessionId)
      const parentUnchanged =
        prevAdoption !== undefined &&
        prevAdoption.acpSessionId === info.acpSessionId &&
        prevAdoption.fileInode === parentStat.ino &&
        prevAdoption.fileSize === parentStat.size &&
        prevAdoption.fileMtimeMs === Math.trunc(parentStat.mtimeMs)

      if (!parentUnchanged) {
        const legacyIdByVendor = new Map<string, string>()
        try {
          const links =
            this.sidecar?.listLegacyProjectedChildLinks !== undefined
              ? await this.sidecar.listLegacyProjectedChildLinks(SessionId(info.dshSessionId))
              : ((await this.sidecar?.activitySnapshot?.(SessionId(info.dshSessionId), 200)) ?? []).flatMap((act) =>
                  act.rawDetail ? [{ activityId: act.activityId, rawDetail: act.rawDetail }] : [],
                )
          for (const act of links) {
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
            `dsh-acp: failed to read legacy delegated links for agy child adoption (${info.dshSessionId}): ${errorMessage(error)}`,
          )
        }

        const tailer = new SafeJsonlTailer(parentTranscript, parentFull, (msg) => this.warn(msg))
        const { records } = tailer.poll()
        const spawns = extractParentSpawnRecords(records)
        let adoptedAllCleanly = true
        for (const sp of spawns) {
          const vendorId = sp.conversationId.toLowerCase()
          const existingChildRec = this.sidecar?.getLiveSubagentChildByVendorId?.(vendorId)
          const existingTracked = this.children.get(vendorId)
          if (
            existingChildRec !== undefined &&
            existingTracked !== undefined &&
            !existingTracked.lastTurnOpen &&
            !existingTracked.tailer.hasFileChanged()
          ) {
            continue
          }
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
              adoptedAllCleanly = false
              this.warn(
                `dsh-acp: failed to adopt historical agy child ${vendorId}: ${err instanceof Error ? err.message : String(err)}`,
              )
            })
          const entry = this.ensureChildTracked(vendorId, info.dshSessionId, false)
          entry.tailer = childTailer
          const observed = childTailer.getObservedStat()
          const res = await w
            .syncSteps(vendorId, initialSteps, {
              forceRunning: false,
              isBootstrap: true,
              fileInode: observed?.inode,
              fileSize: observed?.size,
              fileMtimeMs: childTailer.lastMtimeMs,
            })
            .catch((error: unknown) => {
              adoptedAllCleanly = false
              this.warn(`dsh-acp: failed to sync historical agy child ${vendorId}: ${errorMessage(error)}`)
              return undefined
            })
          if (res) {
            entry.lastTurnOpen = res.turnOpen === true
            if (!res.running && !res.turnOpen) entry.tailer.evictMemoryCache()
          }
        }
        const termSignals = extractParentTerminationSignals(records)
        const parentState = this.parents.get(info.acpSessionId)
        for (const sig of termSignals) {
          parentState?.seenTerminationKeys?.add(sig.key)
        }
        await this.applyTerminationSignals(info.dshSessionId, termSignals, true)
        tailer.evictMemoryCache()
        if (adoptedAllCleanly) {
          try {
            this.sidecar?.upsertAntigravityParentAdoption?.({
              dshSessionId: info.dshSessionId,
              acpSessionId: info.acpSessionId,
              fileInode: parentStat.ino,
              fileSize: parentStat.size,
              fileMtimeMs: Math.trunc(parentStat.mtimeMs),
            })
          } catch (error) {
            this.warn(
              `dsh-acp: failed to persist parent adoption checkpoint (${info.dshSessionId}): ${errorMessage(error)}`,
            )
          }
        }
      }
    }

    if (hasSwarm) {
      const parentState = this.ensureParentState(info.acpSessionId, {
        dshSessionId: info.dshSessionId,
        bindingGeneration: info.bindingGeneration ?? 1,
        parentCwd: info.cwd,
        parentDelegationDepth: info.parentDelegationDepth ?? 0,
      })
      if (parentState) {
        await this.syncSwarmForParent(parentState, { isBootstrap: true }).catch((error: unknown) => {
          this.warn(`dsh-acp: failed to adopt historical agy swarm ${info.acpSessionId}: ${errorMessage(error)}`)
        })
      }
    }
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

  private ensureParentState(
    acpSessionId: string,
    meta: {
      readonly dshSessionId?: string | undefined
      readonly bindingGeneration?: number | undefined
      readonly parentCwd?: string | undefined
      readonly parentDelegationDepth?: number | undefined
    } = {},
  ): ParentWatchState | undefined {
    if (this.disposed || typeof acpSessionId !== 'string' || !UUID_RE.test(acpSessionId)) return undefined
    let state = this.parents.get(acpSessionId)
    if (!state) {
      const transcriptPath = resolveAgyTranscriptPath(acpSessionId, this.brainRoot)
      const fullPath = resolveAgyFullTranscriptPath(acpSessionId, this.brainRoot)
      const swarmDir = resolveAgySwarmDir(acpSessionId, this.brainRoot)
      if (!transcriptPath || !swarmDir) return undefined
      state = {
        acpSessionId,
        dshSessionId: meta.dshSessionId,
        bindingGeneration: meta.bindingGeneration ?? 1,
        cwd: meta.parentCwd,
        delegationDepth: meta.parentDelegationDepth ?? 0,
        tailer: new SafeJsonlTailer(transcriptPath, fullPath, (msg) => this.warn(msg)),
        knownChildIds: new Set(),
        seenTerminationKeys: new Set(),
        swarm: {
          swarmDir,
          lastStamp: null,
          parsed: null,
          lastLatestSeq: 0,
          hotUntil: 0,
          lastEmittedViewKey: null,
          killedVendorIds: new Set(),
        },
      }
      this.parents.set(acpSessionId, state)
      const initialPoll = state.tailer.poll()
      for (const sig of extractParentTerminationSignals(initialPoll.records)) {
        state.seenTerminationKeys.add(sig.key)
      }
    } else {
      if (meta.dshSessionId) state.dshSessionId = meta.dshSessionId
      if (meta.parentCwd) state.cwd = meta.parentCwd
      if (typeof meta.bindingGeneration === 'number') state.bindingGeneration = meta.bindingGeneration
      if (typeof meta.parentDelegationDepth === 'number') state.delegationDepth = meta.parentDelegationDepth
    }
    return state
  }

  primeParent(
    acpSessionId: string,
    meta: {
      readonly dshSessionId?: string | undefined
      readonly bindingGeneration?: number | undefined
      readonly parentCwd?: string | undefined
      readonly parentDelegationDepth?: number | undefined
    } = {},
  ): void {
    const existed = this.parents.has(acpSessionId)
    const state = this.ensureParentState(acpSessionId, meta)
    if (!state) return
    if (!existed && meta.dshSessionId) {
      void this.adoptHistoricalChildrenForParent({
        dshSessionId: meta.dshSessionId,
        acpSessionId,
        bindingGeneration: meta.bindingGeneration ?? 1,
        cwd: meta.parentCwd,
        parentDelegationDepth: meta.parentDelegationDepth ?? 0,
      })
    }
    state.tailer.poll()
    this.ensureTimers()
    if (statSwarmFiles(state.swarm.swarmDir) !== null) {
      void this.syncSwarmForParent(state).catch((error: unknown) => {
        this.warn(`dsh-acp: failed to sync agy swarm on prime (${acpSessionId}): ${errorMessage(error)}`)
      })
    }
  }

  /** Immediately refresh swarm state for a parent when AGY invokes `swarm` / board tools. */
  pokeSwarm(info: {
    readonly dshSessionId: string
    readonly acpSessionId: string
    readonly bindingGeneration?: number
    readonly parentCwd?: string
    readonly parentDelegationDepth?: number
  }): void {
    if (this.disposed || typeof info.acpSessionId !== 'string' || !UUID_RE.test(info.acpSessionId)) return
    this.primeParent(info.acpSessionId, info)
    const state = this.parents.get(info.acpSessionId)
    if (!state) return
    state.swarm.hotUntil = Math.max(state.swarm.hotUntil, Date.now() + WAKE_HOT_MS)
    this.ensureTimers()
    void this.syncSwarmForParent(state).catch((error: unknown) => {
      this.warn(`dsh-acp: failed to sync agy swarm after poke (${info.acpSessionId}): ${errorMessage(error)}`)
    })
  }

  subscribeSwarm(rootDshSessionId: string, listener: () => void): () => void {
    let bucket = this.swarmSubscribers.get(rootDshSessionId)
    if (bucket === undefined) {
      bucket = new Set()
      this.swarmSubscribers.set(rootDshSessionId, bucket)
    }
    bucket.add(listener)
    this.ensureTimers()
    return () => {
      bucket?.delete(listener)
      if (bucket !== undefined && bucket.size === 0) {
        this.swarmSubscribers.delete(rootDshSessionId)
      }
    }
  }

  private notifySwarmChanged(rootDshSessionId: string | undefined, parent?: ParentWatchState): void {
    if (!rootDshSessionId) return
    if (parent !== undefined) {
      const currentView = this.buildSwarmViewForParent(parent)
      const key = JSON.stringify(currentView)
      if (key === parent.swarm.lastEmittedViewKey) return
      parent.swarm.lastEmittedViewKey = key
    }
    const listeners = this.swarmSubscribers.get(rootDshSessionId)
    if (!listeners || listeners.size === 0) return
    for (const notify of [...listeners]) {
      try {
        notify()
      } catch {
        /* subscriber errors never disrupt polling */
      }
    }
  }

  private buildSwarmViewForParent(parent: ParentWatchState): AcpSwarmView | null {
    const parsed = parent.swarm.parsed
    if (parsed === null) return null
    const rootDshSessionId = parent.dshSessionId ?? null
    const workerByName = new Map<string, RawSwarmMember>()
    for (const m of parsed.members) {
      if (m.role === 'worker') workerByName.set(m.name, m)
    }
    const now = Date.now()
    return buildAcpSwarmView(parsed, (member) => {
      if (member.role === 'coordinator') {
        return {
          dshSessionId: rootDshSessionId,
          parentDshSessionId: null,
          liveWorking: false,
        }
      }
      const vendorId = member.conversationId
      const childRec = this.sidecar?.getLiveSubagentChildByVendorId?.(vendorId)
      const watched = this.children.get(vendorId)
      const liveWorking = watched !== undefined && (watched.lastTurnOpen || now < watched.hotUntil)
      let parentDshSessionId: string | null = childRec?.parentDshSessionId ?? null
      if (parentDshSessionId === null) {
        if (member.addedBy !== null) {
          const addingWorker = workerByName.get(member.addedBy)
          const addingRec =
            addingWorker !== undefined
              ? this.sidecar?.getLiveSubagentChildByVendorId?.(addingWorker.conversationId)
              : undefined
          parentDshSessionId = addingRec?.dshChildSessionId ?? rootDshSessionId
        } else {
          parentDshSessionId = rootDshSessionId
        }
      }
      return {
        dshSessionId: childRec?.dshChildSessionId ?? null,
        parentDshSessionId,
        liveWorking,
      }
    })
  }

  /** Read (and lazily adopt/sync) the latest `AcpSwarmView` for a root AGY session, or `null` if no swarm exists. */
  async getSwarmSnapshot(info: {
    readonly dshSessionId: string
    readonly acpSessionId: string
    readonly bindingGeneration?: number
    readonly cwd?: string | undefined
    readonly delegationDepth?: number | undefined
  }): Promise<AcpSwarmView | null> {
    if (this.disposed || typeof info.acpSessionId !== 'string' || !UUID_RE.test(info.acpSessionId)) return null
    const swarmDir = resolveAgySwarmDir(info.acpSessionId, this.brainRoot)
    if (!swarmDir) return null
    const existingParent = this.parents.get(info.acpSessionId)
    const stat = statSwarmFiles(swarmDir)
    if (stat === null) {
      if (existingParent !== undefined && existingParent.swarm.lastStamp !== null) {
        existingParent.swarm.lastStamp = null
        existingParent.swarm.parsed = null
        existingParent.swarm.lastLatestSeq = 0
        this.notifySwarmChanged(info.dshSessionId, existingParent)
      }
      return null
    }
    const parent = this.ensureParentState(info.acpSessionId, {
      dshSessionId: info.dshSessionId,
      bindingGeneration: info.bindingGeneration ?? 1,
      parentCwd: info.cwd,
      parentDelegationDepth: info.delegationDepth ?? 0,
    })
    if (!parent) return null
    this.ensureTimers()
    if (parent.swarm.lastStamp !== stat.stamp || parent.swarm.parsed === null) {
      await this.syncSwarmForParent(parent, { isBootstrap: !existingParent })
    }
    return this.buildSwarmViewForParent(parent)
  }

  private syncSwarmForParent(
    parent: ParentWatchState,
    opts: { readonly isBootstrap?: boolean; readonly force?: boolean } = {},
  ): Promise<boolean> {
    const existing = this.swarmSyncInFlight.get(parent.acpSessionId)
    if (existing !== undefined) return existing
    const task = this.doSyncSwarmForParent(parent, opts).finally(() => {
      if (this.swarmSyncInFlight.get(parent.acpSessionId) === task) {
        this.swarmSyncInFlight.delete(parent.acpSessionId)
      }
    })
    this.swarmSyncInFlight.set(parent.acpSessionId, task)
    return task
  }

  private async doSyncSwarmForParent(
    parent: ParentWatchState,
    opts: { readonly isBootstrap?: boolean; readonly force?: boolean },
  ): Promise<boolean> {
    if (this.disposed) return false
    const swarm = parent.swarm
    const stat = statSwarmFiles(swarm.swarmDir)
    if (stat === null) {
      if (swarm.lastStamp !== null) {
        swarm.lastStamp = null
        swarm.parsed = null
        swarm.lastLatestSeq = 0
        this.notifySwarmChanged(parent.dshSessionId, parent)
        return true
      }
      return false
    }
    if (!opts.force && stat.stamp === swarm.lastStamp && swarm.parsed !== null) {
      return false
    }
    const parsed = readSwarmDiskState(swarm.swarmDir, parent.acpSessionId, (msg) => this.warn(msg))
    swarm.lastStamp = stat.stamp
    swarm.parsed = parsed
    if (parsed === null) {
      this.notifySwarmChanged(parent.dshSessionId, parent)
      return true
    }

    const prevLatestSeq = swarm.lastLatestSeq
    const newMessages =
      !opts.isBootstrap && parsed.latestSeq > prevLatestSeq
        ? parsed.messages.filter((m) => m.seq > prevLatestSeq)
        : []
    swarm.lastLatestSeq = Math.max(prevLatestSeq, parsed.latestSeq)
    const wakeByBoard = extractBoardWakeTargets(newMessages, parsed.members)

    if (!opts.isBootstrap && newMessages.length > 0) {
      const nonCoordinatorMsg = newMessages.find((m) => m.agent !== 'coordinator')
      if (nonCoordinatorMsg !== undefined) {
        const senderMember = parsed.members.find((m) => m.name === nonCoordinatorMsg.agent)
        try {
          this.onChildSettled?.({
            parentDshSessionId: parent.dshSessionId,
            vendorChildId: senderMember?.conversationId ?? parent.acpSessionId,
          })
        } catch (error) {
          this.warn(
            `dsh-acp: swarm board wakeup callback failed for ${parent.acpSessionId}: ${errorMessage(error)}`,
          )
        }
      }
    }

    const w = this.writer()
    const rootDshSessionId = parent.dshSessionId
    if (w && rootDshSessionId) {
      const rawWorkers = parsed.members.filter(
        (m) => m.role === 'worker' && m.conversationId !== parent.acpSessionId.toLowerCase(),
      )
      const orderedWorkers = sortWorkersTopologically(rawWorkers)
      const workerSessionByName = new Map<string, { readonly dshSessionId: string; readonly delegationDepth: number }>()
      const createdAtMs = parsed.createdAt ? Date.parse(parsed.createdAt) : NaN
      const defaultCreatedAt = Number.isFinite(createdAtMs) ? createdAtMs : Date.now()

      // Pass 1: Register all workers in topological order (parents before helpers)
      // so nested `added_by` helpers can publish into their live parent worker's catalog.
      const preparedInitialSteps = new Map<string, { tailer: SafeJsonlTailer; steps: NormalizedAgyStep[] }>()
      for (const worker of orderedWorkers) {
        const vendorId = worker.conversationId
        const parentWorker = worker.addedBy !== null ? workerSessionByName.get(worker.addedBy) : undefined
        const targetParentDshId = parentWorker?.dshSessionId ?? rootDshSessionId
        const targetDepth =
          parentWorker !== undefined ? parentWorker.delegationDepth + 1 : (parent.delegationDepth ?? 0) + 1
        const childPath = resolveAgyTranscriptPath(vendorId, this.brainRoot)
        const existingRec = this.sidecar?.getLiveSubagentChildByVendorId?.(vendorId)
        const needsRegister =
          existingRec === undefined ||
          (existingRec.label === 'Subagent' && worker.name.length > 0 && worker.name !== 'Subagent')

        let initialSteps: NormalizedAgyStep[] | undefined
        if (needsRegister && opts.isBootstrap && childPath && existsSync(childPath)) {
          const childTailer = new SafeJsonlTailer(
            childPath,
            resolveAgyFullTranscriptPath(vendorId, this.brainRoot),
            (msg) => this.warn(msg),
          )
          const steps = normalizeAgyTranscriptSteps(childTailer.poll().records)
          preparedInitialSteps.set(vendorId, { tailer: childTailer, steps })
          initialSteps = steps
        }

        let rec = existingRec
        if (needsRegister) {
          rec = await w
            .registerChild({
              vendorChildId: vendorId,
              parentDshSessionId: targetParentDshId,
              rootAcpSessionId: parent.acpSessionId,
              profileId: this.profileId,
              profileKind: 'antigravity',
              bindingGeneration: parent.bindingGeneration,
              label: worker.name || 'Subagent',
              cwd: parent.cwd,
              delegationDepth: targetDepth,
              transcriptPath: childPath ?? '',
              createdAt: defaultCreatedAt,
              initialSteps,
            })
            .catch((error: unknown) => {
              this.warn(`dsh-acp: failed to register agy swarm worker ${worker.name} (${vendorId}): ${errorMessage(error)}`)
              return existingRec
            })
        }
        if (rec) {
          workerSessionByName.set(worker.name, {
            dshSessionId: rec.dshChildSessionId,
            delegationDepth: rec.delegationDepth,
          })
        }
        parent.knownChildIds.add(vendorId)
        const entry = this.ensureChildTracked(vendorId, rec?.parentDshSessionId ?? targetParentDshId, false)
        entry.rootDshSessionId = rootDshSessionId
        entry.swarmAcpSessionId = parent.acpSessionId
        const prepared = preparedInitialSteps.get(vendorId)
        if (prepared) {
          entry.tailer = prepared.tailer
        }
      }

      // Pass 2: Drive worker lifecycle states (killed / working / waiting / stopped)
      const now = Date.now()
      for (const worker of orderedWorkers) {
        const vendorId = worker.conversationId
        const entry = this.children.get(vendorId)
        if (!entry) continue
        const rec = this.sidecar?.getLiveSubagentChildByVendorId?.(vendorId)
        const isKilled = worker.killed || worker.phase === 'KILLED' || worker.desiredState === 'KILLED'
        const isRunningPhase =
          worker.phase === 'RUNNING' || (worker.phase.length === 0 && worker.desiredState === 'RUNNING')
        const isWorkingMode = !isKilled && isRunningPhase && worker.wakeMode === 'working'
        const isBoardWoken = !isKilled && wakeByBoard.has(worker.name)

        if (isKilled) {
          entry.hotUntil = 0
          const { changed, records } = entry.tailer.poll()
          if (changed || (opts.isBootstrap && records.length > 0)) {
            await w
              .syncSteps(vendorId, normalizeAgyTranscriptSteps(records), {
                forceRunning: false,
                isBootstrap: opts.isBootstrap === true,
                fileMtimeMs: entry.tailer.lastMtimeMs,
              })
              .catch((error: unknown) => {
                this.warn(`dsh-acp: failed to sync killed swarm worker ${worker.name}: ${errorMessage(error)}`)
              })
          }
          entry.lastTurnOpen = false
          if (!swarm.killedVendorIds.has(vendorId)) {
            swarm.killedVendorIds.add(vendorId)
            await w
              .markChildTerminated(vendorId, { kind: 'aborted', message: `Swarm worker "${worker.name}" killed` })
              .catch((error: unknown) => {
                this.warn(`dsh-acp: failed to mark swarm worker ${worker.name} terminated: ${errorMessage(error)}`)
              })
          } else if (rec) {
            w.setExternalRunning(rec.dshChildSessionId, false)
          }
          continue
        }

        swarm.killedVendorIds.delete(vendorId)

        if (opts.isBootstrap) {
          const prepared = preparedInitialSteps.get(vendorId)
          const steps = prepared ? prepared.steps : normalizeAgyTranscriptSteps(entry.tailer.poll().records)
          const res = await w
            .syncSteps(vendorId, steps, {
              forceRunning: false,
              isBootstrap: true,
              fileMtimeMs: entry.tailer.lastMtimeMs,
            })
            .catch((error: unknown) => {
              this.warn(`dsh-acp: failed to sync bootstrapped swarm worker ${worker.name}: ${errorMessage(error)}`)
              return undefined
            })
          if (res) {
            entry.lastTurnOpen = res.turnOpen === true
          }
          // Only mark hot on bootstrap if genuinely active recently (not an old dormant swarm)
          const recentTranscript =
            entry.tailer.lastMtimeMs > 0 && now - entry.tailer.lastMtimeMs < 5 * 60_000
          if (isWorkingMode && (recentTranscript || now - stat.latestMtimeMs < 60_000)) {
            entry.hotUntil = Math.max(entry.hotUntil, now + WAKE_HOT_MS)
            w.signalWakeRunning(vendorId)
          }
        } else if (isWorkingMode || isBoardWoken) {
          entry.hotUntil = Math.max(entry.hotUntil, now + WAKE_HOT_MS)
          w.signalWakeRunning(vendorId)
          await this.pollSingleChild(vendorId, entry).catch((error: unknown) => {
            this.warn(`dsh-acp: failed to poll active swarm worker ${worker.name}: ${errorMessage(error)}`)
          })
        } else {
          // Idle waiting (`wake_mode: mentions | anything`) or stopped: sync any final transcript
          // output without forcing running state so idle workers never spin.
          const { changed, records } = entry.tailer.poll()
          if (changed || entry.lastTurnOpen) {
            const res = await w
              .syncSteps(vendorId, normalizeAgyTranscriptSteps(records), {
                forceRunning: false,
                fileMtimeMs: entry.tailer.lastMtimeMs,
              })
              .catch((error: unknown) => {
                this.warn(`dsh-acp: failed to sync waiting swarm worker ${worker.name}: ${errorMessage(error)}`)
                return undefined
              })
            if (res) {
              entry.lastTurnOpen = res.turnOpen === true
            }
          }
          if (!entry.lastTurnOpen) {
            entry.hotUntil = 0
            if (rec) w.setExternalRunning(rec.dshChildSessionId, false)
          }
        }
      }
    }

    this.notifySwarmChanged(parent.dshSessionId, parent)
    return true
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
    const now = Date.now()
    let entry = this.children.get(id)
    if (!entry) {
      const transcriptPath = resolveAgyTranscriptPath(id, this.brainRoot) ?? ''
      const fullPath = resolveAgyFullTranscriptPath(id, this.brainRoot)
      entry = {
        vendorChildId: id,
        parentDshSessionId,
        tailer: new SafeJsonlTailer(transcriptPath, fullPath, (msg) => this.warn(msg)),
        hotUntil: hot ? now + WAKE_HOT_MS : 0,
        lastTurnOpen: false,
        lastActiveMs: hot ? now : 0,
        lastColdCheckMs: 0,
      }
      this.children.set(id, entry)
    } else if (hot) {
      entry.hotUntil = Math.max(entry.hotUntil, now + WAKE_HOT_MS)
      entry.lastActiveMs = now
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
        const now = Date.now()
        const hasSwarmSub =
          parent.dshSessionId !== undefined && (this.swarmSubscribers.get(parent.dshSessionId)?.size ?? 0) > 0
        const hasActiveSwarm =
          now < parent.swarm.hotUntil ||
          hasSwarmSub ||
          (parent.swarm.parsed !== null &&
            parent.swarm.parsed.members.some(
              (m) => m.role === 'worker' && !m.killed && m.phase !== 'KILLED' && m.desiredState !== 'KILLED',
            ))
        if (hasActiveSwarm) {
          await this.syncSwarmForParent(parent).catch((error: unknown) => {
            this.warn(`dsh-acp: fast swarm poll failed for ${parent.acpSessionId}: ${errorMessage(error)}`)
          })
        }

        const hasActiveChild = [...this.children.values()].some(
          (c) =>
            (c.parentDshSessionId === parent.dshSessionId || c.rootDshSessionId === parent.dshSessionId) &&
            (c.lastTurnOpen || now < c.hotUntil),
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
        if (entry.tailer.hasCachedRecords() && now - entry.lastActiveMs >= TAILER_CACHE_EVICT_IDLE_MS) {
          entry.tailer.evictMemoryCache()
        }
        const isCold = now - entry.lastActiveMs >= CHILD_COLD_AFTER_MS
        if (isCold && now - entry.lastColdCheckMs < COLD_POLL_MS) continue
        entry.lastColdCheckMs = now
        if (entry.tailer.hasFileChanged()) {
          entry.hotUntil = now + WAKE_HOT_MS
          entry.lastActiveMs = now
          await this.pollSingleChild(vendorId, entry)
        }
      }
      for (const parent of this.parents.values()) {
        const hasActiveChild = [...this.children.values()].some(
          (c) =>
            (c.parentDshSessionId === parent.dshSessionId || c.rootDshSessionId === parent.dshSessionId) &&
            (c.lastTurnOpen || now < c.hotUntil),
        )
        if (
          !hasActiveChild &&
          this.pendingSpawns.size === 0 &&
          parent.tailer.hasCachedRecords() &&
          now - parent.tailer.lastMtimeMs >= TAILER_CACHE_EVICT_IDLE_MS
        ) {
          parent.tailer.evictMemoryCache()
        }
        await this.syncSwarmForParent(parent).catch((error: unknown) => {
          this.warn(`dsh-acp: idle swarm poll failed for ${parent.acpSessionId}: ${errorMessage(error)}`)
        })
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
    const observed = entry.tailer.getObservedStat()
    const result = await w.syncSteps(vendorId, steps, {
      forceRunning: inWakeWindow,
      fileInode: observed?.inode,
      fileSize: observed?.size,
      fileMtimeMs: entry.tailer.lastMtimeMs,
    })
    if (!result) return
    if (changed || result.appended > 0 || result.turnOpen) entry.lastActiveMs = now
    const prevTurnOpen = entry.lastTurnOpen
    entry.lastTurnOpen = result.turnOpen === true
    const notifySwarmIfLinked = (): void => {
      if (!entry.swarmAcpSessionId) return
      const parent = this.parents.get(entry.swarmAcpSessionId)
      if (!parent) return
      if (changed) {
        void this.syncSwarmForParent(parent).catch((error: unknown) => {
          this.warn(`dsh-acp: swarm sync after worker activity failed (${entry.swarmAcpSessionId}): ${errorMessage(error)}`)
        })
      } else if (prevTurnOpen !== entry.lastTurnOpen) {
        this.notifySwarmChanged(parent.dshSessionId, parent)
      }
    }
    if (entry.hotUntil !== wakeDeadline) {
      if (entry.hotUntil > Date.now()) w.signalWakeRunning(vendorId)
      notifySwarmIfLinked()
      return
    }
    if (!inWakeWindow) entry.hotUntil = 0
    if (result.appended > 0 && !result.turnOpen) {
      entry.hotUntil = 0
      if (result.dshChildSessionId) w.setExternalRunning(result.dshChildSessionId, false)
      try {
        this.onChildSettled?.({
          parentDshSessionId: entry.rootDshSessionId ?? entry.parentDshSessionId,
          vendorChildId: vendorId,
          dshChildSessionId: result.dshChildSessionId,
        })
      } catch (error) {
        this.warn(
          `dsh-acp: onChildSettled callback failed for agy child ${vendorId}: ${errorMessage(error)}`,
        )
      }
    }
    notifySwarmIfLinked()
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
    this.swarmSubscribers.clear()
    this.swarmSyncInFlight.clear()
  }
}
