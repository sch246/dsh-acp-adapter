/// <reference types="node" />
/**
 * Reverse incremental synchronizer for Antigravity (`agy`) MAIN sessions.
 *
 * Watches a bound AGY main conversation's `transcript.jsonl` against a durable
 * `step_index` watermark so that:
 *   1. AGY automatic/manual compaction (`type: "CHECKPOINT"`) is projected cleanly
 *      into DSH main session history (even when triggered mid-turn or externally).
 *   2. Independent chats performed directly in `agy` CLI outside DSH
 *      (`USER_INPUT` + `PLANNER_RESPONSE` + tool calls/results beyond the watermark)
 *      are projected cleanly and idempotently back into the DSH main session.
 *   3. Turns owned and already rendered by DSH itself simply advance the watermark
 *      (while still projecting any `CHECKPOINT` steps that occurred inside the turn),
 *      preventing duplicate projection.
 */
import { existsSync } from 'node:fs'
import { SessionId, type Session } from '@deepseek-ai/dsh-session'
import { AssistantStreamAccumulator, type AssistantMessage } from '@deepseek-ai/dsh-llm'
import { MessageId, ToolCallId } from '@deepseek-ai/dsh-llm/brand'
import { z } from 'zod'
import { redactSecretText } from '../../domain/observability/redaction.ts'
import type { AcpSidecar } from '../../persistence/sidecar.ts'
import type { NormalizedAgyStep } from './antigravity-live-writer.ts'

type AssistantContentBlock = AssistantMessage['content'][number]
import {
  resolveAgyBrainRoot,
  resolveAgyFullTranscriptPath,
  resolveAgyTranscriptPath,
} from '../../runtime/process/agy-transcript-path.ts'
import { SafeJsonlTailer, normalizeAgyTranscriptSteps } from './antigravity-watcher.ts'

function unquoteTranscriptArg(raw: unknown): unknown {
  if (typeof raw !== 'string') return raw
  const trimmed = raw.trim()
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
    (trimmed.startsWith('{') && trimmed.endsWith('}')) ||
    (trimmed.startsWith('[') && trimmed.endsWith(']')) ||
    trimmed === 'true' ||
    trimmed === 'false' ||
    trimmed === 'null' ||
    /^-?\d+(?:\.\d+)?$/.test(trimmed)
  ) {
    try {
      return JSON.parse(trimmed) as unknown
    } catch {
      return raw
    }
  }
  return raw
}

function unquoteTranscriptArgs(args: unknown): Record<string, unknown> {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return {}
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(args)) {
    out[key] = unquoteTranscriptArg(value)
  }
  return out
}

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const IN_PROGRESS_STATUSES = new Set(['PENDING', 'RUNNING', 'IN_PROGRESS', 'QUEUED'])
const MAX_TEXT_CHARS = 64_000
const MAX_TOOL_OUTPUT_CHARS = 32_000
const CHECKPOINT_PREVIEW_CHARS = 2_000
const SYNC_POLL_MS = 5_000
const DSH_TURN_SETTLE_DELAY_MS = 250

const DSH_USER_INPUT_MARKERS = [
  'Current DSH tools connection: MCP server ',
  'Complete current DSH model context projection. This replaces earlier DSH runtime-context and skill-catalog projections for this ACP session;',
  'Current host instructions (replace earlier host instructions for this request).',
  'The host context has changed. Apply the current host instructions and context before continuing.',
] as const

const DSH_TIME_CONTEXT_RE = /Time sampled while preparing turn \d+, step \d+:/

/** Detect DSH ACP-dispatched prompts recorded in AGY's transcript so restart/crash recovery never re-projects them as external user turns. */
export function isDshOriginatedUserInput(content: unknown): boolean {
  if (typeof content !== 'string' || content.length === 0) return false
  return DSH_USER_INPUT_MARKERS.some((marker) => content.includes(marker)) || DSH_TIME_CONTEXT_RE.test(content)
}

/** Strip AGY's outer `<USER_REQUEST>...</USER_REQUEST>` and trailing `<ADDITIONAL_METADATA>` envelope when present. */
export function unwrapAgyUserRequest(content: unknown): string {
  if (typeof content !== 'string') return ''
  const trimmed = content.trim()
  if (!trimmed.startsWith('<USER_REQUEST>')) return content
  const closeIdx = trimmed.indexOf('</USER_REQUEST>')
  if (closeIdx < 0) return content
  return trimmed.slice('<USER_REQUEST>'.length, closeIdx).trim()
}

export type ProjectableMainSegment =
  | { readonly kind: 'checkpoint'; readonly step: NormalizedAgyStep; readonly lastStepIndex: number }
  | {
      readonly kind: 'external-turn'
      readonly steps: readonly NormalizedAgyStep[]
      readonly settled: boolean
      readonly lastStepIndex: number
    }

export interface MainSyncResult {
  readonly checkpoints: number
  readonly externalTurns: number
  readonly watermark: number
}

export interface SessionStoreLike {
  get(id: SessionId): Session | undefined
  flush?(session: Session): Promise<void>
}

export interface AntigravityMainTranscriptSyncDeps {
  readonly sidecar?: AcpSidecar
  readonly sessions?: SessionStoreLike
  readonly getSessions?: () => SessionStoreLike | undefined
  readonly isSessionBusy?: (dshSessionId: string) => boolean
  readonly profileId?: string
  readonly brainRoot?: string
  readonly log?: (message: string) => void
}

function bounded(text: unknown, limit = MAX_TEXT_CHARS): string {
  if (typeof text !== 'string') return ''
  const cleaned = redactSecretText(text)
  return cleaned.length <= limit ? cleaned : `${cleaned.slice(0, limit)}… [truncated]`
}

function cleanToolOutput(rawContent: unknown): string {
  if (typeof rawContent !== 'string') return ''
  const lines = rawContent.split(/\r?\n/)
  let start = 0
  while (start < lines.length && /^(?:Created At|Completed At):\s+/i.test(lines[start]!)) {
    start += 1
  }
  const stripped = lines.slice(start).join('\n').trim()
  return bounded(stripped || rawContent.trim(), MAX_TOOL_OUTPUT_CHARS)
}

function isStepPending(step: NormalizedAgyStep): boolean {
  return typeof step.status === 'string' && IN_PROGRESS_STATUSES.has(step.status.toUpperCase())
}

function extractTextBlocks(content: unknown): string {
  if (!Array.isArray(content)) return ''
  const parts: string[] = []
  for (const block of content) {
    if (block && typeof block === 'object' && (block as { type?: unknown }).type === 'text') {
      const text = (block as { text?: unknown }).text
      if (typeof text === 'string' && text.length > 0) parts.push(text)
    }
  }
  return parts.join('\n').trim()
}

/** Determine the highest step_index already present in DSH session's `:agy-ext:` events. */
function existingExtStepInfo(session: Session) {
  const seenIds = new Set<string>()
  const nativeAssistantTexts = new Set<string>()
  let lastNativeUserText: string | undefined
  let maxStepIndex = -1
  let maxTurn = 0
  let turnOpen = false
  let lastTurnStartSeq = -1
  let lastTurnEndSeq = -1
  const events = typeof session.snapshotEvents === 'function' ? session.snapshotEvents() : []
  for (const ev of events) {
    const raw = ev as {
      type?: string
      seq?: number
      data?: {
        turn?: unknown
        id?: unknown
        source?: { kind?: unknown }
        content?: unknown
        message?: { id?: unknown; content?: unknown }
      }
    }
    if (raw?.type === 'turn/start') {
      const t = Number(raw.data?.turn ?? 0)
      if (Number.isInteger(t) && t > maxTurn) maxTurn = t
      if (typeof raw.seq === 'number') lastTurnStartSeq = raw.seq
    } else if (raw?.type === 'turn/end') {
      if (typeof raw.seq === 'number') lastTurnEndSeq = raw.seq
    }
    const id = String(raw?.data?.id ?? raw?.data?.message?.id ?? '')
    if (id.includes(':agy-ext:')) {
      seenIds.add(id)
      const m = id.match(/:agy-ext:(?:checkpoint|user|asst|toolres):s(\d+)$/)
      if (m) {
        const n = Number(m[1])
        if (Number.isInteger(n) && n > maxStepIndex) maxStepIndex = n
      }
    } else if (raw?.type === 'assistant/message') {
      const text = extractTextBlocks(raw.data?.message?.content)
      if (text.length > 0) nativeAssistantTexts.add(text)
    } else if (raw?.type === 'user/message' && raw.data?.source?.kind === 'user') {
      const text = extractTextBlocks(raw.data?.content)
      if (text.length > 0) lastNativeUserText = text
    }
  }
  turnOpen = lastTurnStartSeq >= 0 && lastTurnEndSeq < lastTurnStartSeq
  return { seenIds, nativeAssistantTexts, lastNativeUserText, maxStepIndex, maxTurn, turnOpen }
}

function buildCheckpointNoticeText(stepObj: NormalizedAgyStep): string {
  const raw = typeof stepObj.content === 'string' ? stepObj.content.trim() : ''
  const preview = raw.length > 0 ? bounded(raw, CHECKPOINT_PREVIEW_CHARS) : ''
  const parts = [
    `[Antigravity 上下文压缩 CHECKPOINT #${String(stepObj.stepIndex)}]`,
    'Antigravity 会话已在底层触发上下文压缩并生成新检查点，后续推理将基于压缩摘要继续。',
  ]
  if (preview.length > 0) {
    parts.push('', preview)
  }
  return parts.join('\n')
}

const checkpointTimestamp = z.iso.datetime({ offset: true })

function buildCheckpointNoticeSummary(stepObj: NormalizedAgyStep): string {
  const base = `Antigravity 上下文压缩 (CHECKPOINT #${String(stepObj.stepIndex)})`
  const createdAt = checkpointTimestamp.safeParse(stepObj.createdAt?.trim())
  if (!createdAt.success) return base
  const date = new Date(createdAt.data)
  const local = date.toLocaleString('sv-SE', { timeZoneName: 'longOffset', hourCycle: 'h23' })
  // Native notice rows ellipsize the end of the summary on narrow screens.
  return `${local.replace('GMT', 'UTC')} · ${base}`
}

function buildMainAssistantPayload(
  dshSessionId: string,
  stepObj: NormalizedAgyStep,
  turn: number,
  step: number,
  nowMs: number,
  providerId: string,
) {
  const blocks: AssistantContentBlock[] = []
  const stream = new AssistantStreamAccumulator()
  let blockIdx = 0

  const thinking = typeof stepObj.thinking === 'string' ? stepObj.thinking.trim() : ''
  if (thinking.length > 0) {
    const safe = bounded(thinking, MAX_TEXT_CHARS)
    blocks.push({ type: 'reasoning', text: safe })
    stream.push({ time: nowMs, chunk: { type: 'block-start', index: blockIdx, blockType: 'reasoning' } })
    stream.push({ time: nowMs, chunk: { type: 'reasoning-delta', index: blockIdx, text: safe } })
    stream.push({
      time: nowMs,
      chunk: { type: 'block-end', index: blockIdx, block: { type: 'reasoning', text: safe } },
    })
    blockIdx += 1
  }

  const text = typeof stepObj.content === 'string' ? stepObj.content.trim() : ''
  if (text.length > 0) {
    const safe = bounded(text, MAX_TEXT_CHARS)
    blocks.push({ type: 'text', text: safe })
    stream.push({ time: nowMs, chunk: { type: 'block-start', index: blockIdx, blockType: 'text' } })
    stream.push({ time: nowMs, chunk: { type: 'text-delta', index: blockIdx, text: safe } })
    stream.push({
      time: nowMs,
      chunk: { type: 'block-end', index: blockIdx, block: { type: 'text', text: safe } },
    })
    blockIdx += 1
  }

  const calls: Array<{ callId: ToolCallId; name: string; argumentsJson: string }> = []
  for (let i = 0; i < stepObj.toolCalls.length; i += 1) {
    const tc = stepObj.toolCalls[i]!
    const callId = ToolCallId(`agy-ext:s${stepObj.stepIndex}:c${i}`)
    const argsObj = unquoteTranscriptArgs(tc.args)
    const argsJson = JSON.stringify(argsObj)
    const block = { type: 'tool-call' as const, id: callId, name: tc.name, arguments: argsJson }
    blocks.push(block)
    stream.push({ time: nowMs, chunk: { type: 'block-start', index: blockIdx, blockType: 'tool-call' } })
    stream.push({
      time: nowMs,
      chunk: { type: 'tool-call-delta', index: blockIdx, id: callId, name: tc.name, argumentsDelta: argsJson },
    })
    stream.push({ time: nowMs, chunk: { type: 'block-end', index: blockIdx, block } })
    blockIdx += 1
    calls.push({ callId, name: tc.name, argumentsJson: argsJson })
  }

  if (blocks.length === 0) {
    blocks.push({ type: 'text', text: ' ' })
    stream.push({ time: nowMs, chunk: { type: 'block-start', index: blockIdx, blockType: 'text' } })
    stream.push({ time: nowMs, chunk: { type: 'text-delta', index: blockIdx, text: ' ' } })
    stream.push({ time: nowMs, chunk: { type: 'block-end', index: blockIdx, block: { type: 'text', text: ' ' } } })
    blockIdx += 1
  }

  const usage =
    typeof stepObj.inputTokens === 'number' &&
    Number.isFinite(stepObj.inputTokens) &&
    typeof stepObj.outputTokens === 'number' &&
    Number.isFinite(stepObj.outputTokens)
      ? {
          inputTokens: Math.max(0, Math.round(stepObj.inputTokens)),
          outputTokens: Math.max(0, Math.round(stepObj.outputTokens)),
          ...(typeof stepObj.cacheReadTokens === 'number' &&
          Number.isFinite(stepObj.cacheReadTokens) &&
          stepObj.cacheReadTokens > 0
            ? { cacheReadTokens: Math.round(stepObj.cacheReadTokens) }
            : {}),
        }
      : undefined
  if (usage !== undefined) {
    stream.push({ time: nowMs, chunk: { type: 'usage', usage } })
  }
  stream.push({
    time: nowMs,
    chunk: { type: 'finish', reason: { kind: calls.length > 0 ? 'tool-calls' : 'stop' } },
  })

  const modelId =
    typeof stepObj.model === 'string' && stepObj.model.length > 0
      ? redactSecretText(stepObj.model)
      : 'antigravity-external'
  const message = {
    id: MessageId(`${dshSessionId}:agy-ext:asst:s${stepObj.stepIndex}`),
    role: 'assistant' as const,
    content: blocks,
    source: {
      kind: 'model' as const,
      provider: providerId,
      model: modelId,
    },
  }
  return {
    eventData: {
      turn,
      step,
      message,
      ...(usage === undefined ? {} : { usage }),
      stream: [...stream.snapshot()],
    },
    calls,
  }
}

/**
 * Group transcript steps beyond `watermark` into ordered projectable segments:
 *   - `{ kind: 'checkpoint', step }`
 *   - `{ kind: 'external-turn', steps, settled, lastStepIndex }`
 */
export function collectProjectableMainSegments(
  steps: readonly NormalizedAgyStep[],
  watermark: number,
): ProjectableMainSegment[] {
  const newer = steps.filter((s) => s.stepIndex > watermark)
  if (newer.length === 0) return []

  const segments: ProjectableMainSegment[] = []
  let currentTurn: { steps: NormalizedAgyStep[] } | null = null

  const finalizeTurn = (isEndOfList: boolean) => {
    if (!currentTurn) return
    const last = currentTurn.steps[currentTurn.steps.length - 1]!
    const hasAssistant = currentTurn.steps.some(
      (s) => s.type === 'PLANNER_RESPONSE' && String(s.status ?? 'DONE').toUpperCase() === 'DONE',
    )
    const settled =
      !isEndOfList ||
      (hasAssistant &&
        !isStepPending(last) &&
        last.type === 'PLANNER_RESPONSE' &&
        String(last.status ?? 'DONE').toUpperCase() === 'DONE' &&
        last.toolCalls.length === 0)
    segments.push({
      kind: 'external-turn',
      steps: currentTurn.steps,
      settled,
      lastStepIndex: last.stepIndex,
    })
    currentTurn = null
  }

  for (let i = 0; i < newer.length; i += 1) {
    const s = newer[i]!
    if (s.type === 'CHECKPOINT') {
      if (!isStepPending(s)) {
        finalizeTurn(false)
        segments.push({ kind: 'checkpoint', step: s, lastStepIndex: s.stepIndex })
      }
      continue
    }
    if (s.type === 'USER_INPUT') {
      finalizeTurn(false)
      currentTurn = { steps: [s] }
      continue
    }
    if (currentTurn !== null) {
      currentTurn.steps.push(s)
      continue
    }
    if (s.type === 'PLANNER_RESPONSE' || s.type === 'GENERIC') {
      currentTurn = { steps: [s] }
    }
  }
  finalizeTurn(true)
  return segments
}

export class AntigravityMainTranscriptSync {
  private readonly sidecar: AcpSidecar | undefined
  private readonly sessions: SessionStoreLike | undefined
  private readonly getSessions: (() => SessionStoreLike | undefined) | undefined
  private readonly isSessionBusy: (dshSessionId: string) => boolean
  private readonly profileId: string
  private readonly brainRoot: string
  private readonly log: ((message: string) => void) | undefined
  private readonly watched = new Map<
    string,
    { readonly dshSessionId: string; readonly acpSessionId: string; readonly tailer: SafeJsonlTailer }
  >()
  private readonly memoryWatermarks = new Map<string, { acpSessionId: string; lastSyncedStepIndex: number }>()
  private readonly queues = new Map<string, Promise<MainSyncResult>>()
  private readonly dshTurnLeases = new Map<string, Set<symbol>>()
  private readonly finishingLeases = new Set<symbol>()
  private readonly pendingSettleTimers = new Set<ReturnType<typeof setTimeout>>()
  private readonly pendingSettleCancels = new Set<() => void>()
  private timer: ReturnType<typeof setInterval> | undefined
  private polling = false
  private disposed = false

  constructor(deps: AntigravityMainTranscriptSyncDeps) {
    this.sidecar = deps.sidecar
    this.sessions = deps.sessions
    this.getSessions = deps.getSessions
    this.isSessionBusy = deps.isSessionBusy ?? (() => false)
    this.profileId = deps.profileId ?? 'antigravity'
    this.brainRoot = deps.brainRoot ?? resolveAgyBrainRoot()
    this.log = deps.log
  }

  private sessionStore(): SessionStoreLike | undefined {
    return this.sessions ?? this.getSessions?.()
  }

  private enqueue(dshSessionId: string, task: () => Promise<MainSyncResult>): Promise<MainSyncResult> {
    if (this.disposed) return Promise.resolve({ checkpoints: 0, externalTurns: 0, watermark: -1 })
    const prev = this.queues.get(dshSessionId) ?? Promise.resolve()
    // Keep queue isolated across consecutive tasks; callers observe or log the returned promise.
    const next = prev
      .catch(() => undefined)
      .then(() => {
        if (this.disposed) return { checkpoints: 0, externalTurns: 0, watermark: -1 }
        return task()
      })
    this.queues.set(dshSessionId, next)
    const cleanup = () => {
      if (this.queues.get(dshSessionId) === next) this.queues.delete(dshSessionId)
    }
    void next.then(cleanup, cleanup)
    return next
  }

  readWatermark(dshSessionId: string, acpSessionId: string): number | undefined {
    const stored = this.sidecar?.readAgyMainSyncState?.(dshSessionId)
    if (stored && stored.acpSessionId === acpSessionId && Number.isInteger(stored.lastSyncedStepIndex)) {
      return stored.lastSyncedStepIndex
    }
    const mem = this.memoryWatermarks.get(dshSessionId)
    if (mem && mem.acpSessionId === acpSessionId) return mem.lastSyncedStepIndex
    return undefined
  }

  writeWatermark(dshSessionId: string, acpSessionId: string, stepIndex: number): void {
    this.memoryWatermarks.set(dshSessionId, { acpSessionId, lastSyncedStepIndex: stepIndex })
    try {
      this.sidecar?.writeAgyMainSyncState?.({
        dshSessionId,
        acpSessionId,
        lastSyncedStepIndex: stepIndex,
        updatedAt: Date.now(),
      })
    } catch (error) {
      this.log?.(
        `dsh-acp: failed to persist agy main sync watermark for ${dshSessionId}: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
  }

  private ensureTailer(dshSessionId: string, acpSessionId: string) {
    if (typeof acpSessionId !== 'string' || !UUID_RE.test(acpSessionId)) return undefined
    let entry = this.watched.get(dshSessionId)
    if (!entry || entry.acpSessionId !== acpSessionId) {
      const transcriptPath = resolveAgyTranscriptPath(acpSessionId, this.brainRoot)
      if (!transcriptPath) return undefined
      entry = {
        dshSessionId,
        acpSessionId,
        tailer: new SafeJsonlTailer(
          transcriptPath,
          resolveAgyFullTranscriptPath(acpSessionId, this.brainRoot),
          (message) => this.log?.(message),
        ),
      }
      this.watched.set(dshSessionId, entry)
    }
    return entry
  }

  watchSession(dshSessionId: string, acpSessionId: string): void {
    if (this.disposed || !dshSessionId || !acpSessionId || !UUID_RE.test(acpSessionId)) return
    const entry = this.ensureTailer(dshSessionId, acpSessionId)
    if (!entry) return
    if (this.readWatermark(dshSessionId, acpSessionId) === undefined) {
      const { records } = entry.tailer.poll()
      const steps = normalizeAgyTranscriptSteps(records)
      const tip = steps.length > 0 ? steps[steps.length - 1]!.stepIndex : -1
      this.writeWatermark(dshSessionId, acpSessionId, tip)
    }
    this.ensureTimer()
  }

  hasActiveDshTurn(dshSessionId: string): boolean {
    const leases = this.dshTurnLeases.get(dshSessionId)
    return leases !== undefined && leases.size > 0
  }

  private isBlockedByDshTurn(dshSessionId: string): boolean {
    return this.hasActiveDshTurn(dshSessionId) || this.isSessionBusy(dshSessionId)
  }

  private releaseDshTurnLease(dshSessionId: string, lease: symbol): void {
    this.finishingLeases.delete(lease)
    const leases = this.dshTurnLeases.get(dshSessionId)
    if (!leases) return
    leases.delete(lease)
    if (leases.size === 0) {
      this.dshTurnLeases.delete(dshSessionId)
    }
  }

  beginDshTurn(dshSessionId: string, acpSessionId?: string): symbol {
    const lease = Symbol('dsh-turn')
    if (this.disposed || !dshSessionId) return lease
    let leases = this.dshTurnLeases.get(dshSessionId)
    if (!leases) {
      leases = new Set()
      this.dshTurnLeases.set(dshSessionId, leases)
    }
    leases.add(lease)
    if (typeof acpSessionId === 'string' && UUID_RE.test(acpSessionId)) {
      this.watchSession(dshSessionId, acpSessionId)
    }
    return lease
  }

  finishDshTurn(
    dshSessionId: string,
    acpSessionId: string | undefined,
    lease: symbol,
    opts: { readonly settleDelayMs?: number } = {},
  ): Promise<MainSyncResult> {
    const leases = this.dshTurnLeases.get(dshSessionId)
    if (this.disposed || !dshSessionId || !leases?.has(lease) || this.finishingLeases.has(lease)) {
      if (this.disposed && dshSessionId) this.releaseDshTurnLease(dshSessionId, lease)
      return Promise.resolve({ checkpoints: 0, externalTurns: 0, watermark: -1 })
    }
    this.finishingLeases.add(lease)

    if (typeof acpSessionId !== 'string' || !UUID_RE.test(acpSessionId)) {
      this.releaseDshTurnLease(dshSessionId, lease)
      return Promise.resolve({ checkpoints: 0, externalTurns: 0, watermark: -1 })
    }

    const delayMs = Math.max(0, opts.settleDelayMs ?? DSH_TURN_SETTLE_DELAY_MS)
    return new Promise<MainSyncResult>((resolve) => {
      let settled = false
      let timer: ReturnType<typeof setTimeout> | undefined
      const complete = (result: MainSyncResult): void => {
        if (settled) return
        settled = true
        if (timer !== undefined) {
          clearTimeout(timer)
          this.pendingSettleTimers.delete(timer)
          timer = undefined
        }
        this.pendingSettleCancels.delete(cancelOnDispose)
        this.releaseDshTurnLease(dshSessionId, lease)
        resolve(result)
      }
      const cancelOnDispose = (): void => {
        complete({ checkpoints: 0, externalTurns: 0, watermark: -1 })
      }
      this.pendingSettleCancels.add(cancelOnDispose)
      const settle = () => {
        if (settled) return
        if (this.disposed) {
          cancelOnDispose()
          return
        }
        const hasOtherActiveLease = (this.dshTurnLeases.get(dshSessionId)?.size ?? 0) > 1
        void this.advanceAfterDshTurn(dshSessionId, acpSessionId, {
          deferCheckpointsIfTurnOpen: hasOtherActiveLease,
        })
          .catch((error: unknown) => {
            this.log?.(
              `dsh-acp: failed to advance agy main sync after DSH turn for ${dshSessionId}: ${error instanceof Error ? error.message : String(error)}`,
            )
            return {
              checkpoints: 0,
              externalTurns: 0,
              watermark: this.readWatermark(dshSessionId, acpSessionId) ?? -1,
            }
          })
          .then((result) => {
            complete(result)
          })
      }
      if (delayMs === 0) {
        settle()
        return
      }
      timer = setTimeout(() => {
        if (timer !== undefined) this.pendingSettleTimers.delete(timer)
        timer = undefined
        settle()
      }, delayMs)
      timer.unref?.()
      this.pendingSettleTimers.add(timer)
    })
  }

  advanceAfterDshTurn(
    dshSessionId: string,
    acpSessionId: string,
    opts: { readonly deferCheckpointsIfTurnOpen?: boolean } = {},
  ): Promise<MainSyncResult> {
    return this.enqueue(dshSessionId, async () => {
      const entry = this.ensureTailer(dshSessionId, acpSessionId)
      if (!entry) return { checkpoints: 0, externalTurns: 0, watermark: -1 }
      const { records } = entry.tailer.poll()
      const steps = normalizeAgyTranscriptSteps(records)
      if (steps.length === 0)
        return { checkpoints: 0, externalTurns: 0, watermark: this.readWatermark(dshSessionId, acpSessionId) ?? -1 }

      const prevWatermark = this.readWatermark(dshSessionId, acpSessionId) ?? -1
      const newCheckpoints = steps.filter(
        (s) => s.stepIndex > prevWatermark && s.type === 'CHECKPOINT' && !isStepPending(s),
      )
      let checkpointsProjected = 0
      let checkpointDeferredByOpenTurn = false
      if (newCheckpoints.length > 0) {
        const res = await this.projectCheckpointsOnly(dshSessionId, newCheckpoints)
        checkpointsProjected = res.projected
        checkpointDeferredByOpenTurn = res.deferredByOpenTurn
      }
      const newTip = steps[steps.length - 1]!.stepIndex
      const nextWatermark =
        checkpointDeferredByOpenTurn && opts.deferCheckpointsIfTurnOpen === true
          ? Math.max(prevWatermark, newCheckpoints[0]!.stepIndex - 1)
          : Math.max(prevWatermark, newTip)
      this.writeWatermark(dshSessionId, acpSessionId, nextWatermark)
      this.ensureTimer()
      return { checkpoints: checkpointsProjected, externalTurns: 0, watermark: nextWatermark }
    })
  }

  syncSession(
    dshSessionId: string,
    acpSessionId: string,
    opts: { readonly ignoreBusy?: boolean; readonly syncFromStart?: boolean } = {},
  ): Promise<MainSyncResult> {
    return this.enqueue(dshSessionId, async () => {
      if (!opts.ignoreBusy && this.isBlockedByDshTurn(dshSessionId)) {
        return { checkpoints: 0, externalTurns: 0, watermark: this.readWatermark(dshSessionId, acpSessionId) ?? -1 }
      }
      const entry = this.ensureTailer(dshSessionId, acpSessionId)
      if (!entry || !existsSync(entry.tailer.filePath)) {
        return { checkpoints: 0, externalTurns: 0, watermark: this.readWatermark(dshSessionId, acpSessionId) ?? -1 }
      }
      const store = this.sessionStore()
      if (!store)
        return { checkpoints: 0, externalTurns: 0, watermark: this.readWatermark(dshSessionId, acpSessionId) ?? -1 }
      const session = store.get(SessionId(dshSessionId))
      if (session === undefined)
        return { checkpoints: 0, externalTurns: 0, watermark: this.readWatermark(dshSessionId, acpSessionId) ?? -1 }

      const { records } = entry.tailer.poll()
      const steps = normalizeAgyTranscriptSteps(records)
      if (steps.length === 0)
        return { checkpoints: 0, externalTurns: 0, watermark: this.readWatermark(dshSessionId, acpSessionId) ?? -1 }

      const existing = existingExtStepInfo(session)
      if (existing.turnOpen) {
        return { checkpoints: 0, externalTurns: 0, watermark: this.readWatermark(dshSessionId, acpSessionId) ?? -1 }
      }

      let watermark = this.readWatermark(dshSessionId, acpSessionId)
      if (watermark === undefined) {
        if (opts.syncFromStart === true) {
          watermark = existing.maxStepIndex
        } else {
          watermark = Math.max(existing.maxStepIndex, steps[steps.length - 1]!.stepIndex)
          this.writeWatermark(dshSessionId, acpSessionId, watermark)
          return { checkpoints: 0, externalTurns: 0, watermark }
        }
      } else if (existing.maxStepIndex > watermark) {
        watermark = existing.maxStepIndex
      }

      const segments = collectProjectableMainSegments(steps, watermark)
      if (segments.length === 0) return { checkpoints: 0, externalTurns: 0, watermark }

      let turnNum = existing.maxTurn
      let checkpointsProjected = 0
      let externalTurnsProjected = 0
      let advancedWatermark = watermark
      let appendedAny = false
      const nowMs = Date.now()
      const providerId = `acp-${this.profileId}`

      for (const seg of segments) {
        if (seg.kind === 'checkpoint') {
          const msgId = `${dshSessionId}:agy-ext:checkpoint:s${seg.step.stepIndex}`
          if (!existing.seenIds.has(msgId)) {
            turnNum += 1
            session.append('turn/start', { turn: turnNum })
            session.append('step/start', { turn: turnNum, step: 1 })
            try {
              session.append(
                'user/message',
                {
                  id: MessageId(msgId),
                  role: 'user',
                  content: [{ type: 'text', text: buildCheckpointNoticeText(seg.step) }],
                  source: {
                    kind: 'runtime-context',
                    form: 'notice',
                    summary: buildCheckpointNoticeSummary(seg.step),
                  },
                } as never,
                { surfaceOp: 'append' },
              )
              existing.seenIds.add(msgId)
              checkpointsProjected += 1
              appendedAny = true
            } finally {
              session.append('step/end', { turn: turnNum, step: 1 })
              session.append('turn/end', { turn: turnNum, reason: { kind: 'stop' } } as never)
            }
          }
          advancedWatermark = Math.max(advancedWatermark, seg.lastStepIndex)
          continue
        }

        if (seg.kind === 'external-turn') {
          if (!seg.settled) {
            break
          }
          const userSteps = seg.steps.filter((st) => st.type === 'USER_INPUT')
          const hasDshPrompt = userSteps.some((st) => isDshOriginatedUserInput(st.content))
          const donePlannerSteps = seg.steps.filter(
            (st) => st.type === 'PLANNER_RESPONSE' && String(st.status ?? 'DONE').toUpperCase() === 'DONE',
          )
          let finalAssistantText = ''
          for (let idx = donePlannerSteps.length - 1; idx >= 0; idx -= 1) {
            const candidate = bounded(donePlannerSteps[idx]!.content, MAX_TEXT_CHARS).trim()
            if (candidate.length > 0) {
              finalAssistantText = candidate
              break
            }
          }
          const assistantAlreadyInDsh =
            finalAssistantText.length > 0 && existing.nativeAssistantTexts.has(finalAssistantText)
          const bareDshDuplicate =
            !hasDshPrompt &&
            userSteps.length > 0 &&
            existing.lastNativeUserText !== undefined &&
            assistantAlreadyInDsh &&
            unwrapAgyUserRequest(userSteps[0]!.content).trim() === existing.lastNativeUserText
          if ((hasDshPrompt && (donePlannerSteps.length === 0 || assistantAlreadyInDsh)) || bareDshDuplicate) {
            advancedWatermark = Math.max(advancedWatermark, seg.lastStepIndex)
            continue
          }

          const hasUnprojected = seg.steps.some((st) => {
            if (st.type === 'USER_INPUT') {
              if (hasDshPrompt || isDshOriginatedUserInput(st.content)) return false
              return !existing.seenIds.has(`${dshSessionId}:agy-ext:user:s${st.stepIndex}`)
            }
            if (st.type === 'PLANNER_RESPONSE' && String(st.status ?? 'DONE').toUpperCase() === 'DONE')
              return !existing.seenIds.has(`${dshSessionId}:agy-ext:asst:s${st.stepIndex}`)
            return false
          })
          if (!hasUnprojected) {
            advancedWatermark = Math.max(advancedWatermark, seg.lastStepIndex)
            continue
          }

          turnNum += 1
          let stepNum = 1
          let stepOpen = true
          let pendingCalls: Array<{ callId: ToolCallId; name: string; argumentsJson: string }> = []
          session.append('turn/start', { turn: turnNum })
          session.append('step/start', { turn: turnNum, step: stepNum })
          try {
            for (const st of seg.steps) {
              if (st.type === 'USER_INPUT') {
                if (hasDshPrompt || isDshOriginatedUserInput(st.content)) continue
                const msgId = `${dshSessionId}:agy-ext:user:s${st.stepIndex}`
                if (!existing.seenIds.has(msgId)) {
                  const text = bounded(unwrapAgyUserRequest(st.content) || ' ', MAX_TEXT_CHARS)
                  session.append(
                    'user/message',
                    {
                      id: MessageId(msgId),
                      role: 'user',
                      content: [{ type: 'text', text: text.length > 0 ? text : ' ' }],
                      source: { kind: 'user' },
                    },
                    { surfaceOp: 'append' },
                  )
                  existing.seenIds.add(msgId)
                  appendedAny = true
                }
                continue
              }
              if (st.type === 'PLANNER_RESPONSE') {
                const statusUpper = String(st.status ?? 'DONE').toUpperCase()
                if (statusUpper !== 'DONE') continue
                const msgId = `${dshSessionId}:agy-ext:asst:s${st.stepIndex}`
                if (!existing.seenIds.has(msgId)) {
                  if (!stepOpen) {
                    stepNum += 1
                    stepOpen = true
                    session.append('step/start', { turn: turnNum, step: stepNum })
                  }
                  const built = buildMainAssistantPayload(dshSessionId, st, turnNum, stepNum, nowMs, providerId)
                  session.append('assistant/message', built.eventData as never, { surfaceOp: 'append' })
                  existing.seenIds.add(msgId)
                  pendingCalls = built.calls
                  appendedAny = true
                  if (pendingCalls.length > 0) {
                    for (const call of pendingCalls) {
                      session.append('tool/call', {
                        turn: turnNum,
                        step: stepNum,
                        callId: call.callId,
                        name: call.name,
                        arguments: call.argumentsJson ?? '{}',
                      })
                    }
                  } else {
                    session.append('step/end', { turn: turnNum, step: stepNum })
                    stepOpen = false
                  }
                }
                continue
              }
              if (st.type === 'GENERIC' && pendingCalls.length > 0) {
                const matched = pendingCalls.shift()!
                const resId = `${dshSessionId}:agy-ext:toolres:s${st.stepIndex}`
                if (!existing.seenIds.has(resId)) {
                  const output = cleanToolOutput(st.content)
                  session.append(
                    'tool/result',
                    {
                      turn: turnNum,
                      step: stepNum,
                      message: {
                        id: MessageId(resId),
                        role: 'tool',
                        source: { kind: 'tool', callId: matched.callId },
                        toolCallId: matched.callId,
                        content: [{ type: 'text', text: output.length > 0 ? output : '(no output)' }],
                        ...(st.error ? { isError: true } : {}),
                      },
                    } as never,
                    { surfaceOp: 'append' },
                  )
                  existing.seenIds.add(resId)
                  appendedAny = true
                }
                if (pendingCalls.length === 0 && stepOpen) {
                  session.append('step/end', { turn: turnNum, step: stepNum })
                  stepOpen = false
                }
              }
            }
          } finally {
            if (stepOpen) {
              session.append('step/end', { turn: turnNum, step: stepNum })
            }
            session.append('turn/end', { turn: turnNum, reason: { kind: 'stop' } } as never)
          }
          externalTurnsProjected += 1
          advancedWatermark = Math.max(advancedWatermark, seg.lastStepIndex)
        }
      }

      if (appendedAny) {
        await store.flush?.(session)
      }
      if (advancedWatermark > watermark) {
        this.writeWatermark(dshSessionId, acpSessionId, advancedWatermark)
      }
      return {
        checkpoints: checkpointsProjected,
        externalTurns: externalTurnsProjected,
        watermark: advancedWatermark,
      }
    })
  }

  private async projectCheckpointsOnly(
    dshSessionId: string,
    checkpointSteps: readonly NormalizedAgyStep[],
  ): Promise<{ readonly projected: number; readonly deferredByOpenTurn: boolean }> {
    const store = this.sessionStore()
    if (!store) return { projected: 0, deferredByOpenTurn: false }
    const session = store.get(SessionId(dshSessionId))
    if (session === undefined) return { projected: 0, deferredByOpenTurn: false }
    const existing = existingExtStepInfo(session)
    if (existing.turnOpen) return { projected: 0, deferredByOpenTurn: true }
    let turnNum = existing.maxTurn
    let count = 0
    for (const cp of checkpointSteps) {
      const msgId = `${dshSessionId}:agy-ext:checkpoint:s${cp.stepIndex}`
      if (existing.seenIds.has(msgId)) continue
      turnNum += 1
      session.append('turn/start', { turn: turnNum })
      session.append('step/start', { turn: turnNum, step: 1 })
      try {
        session.append(
          'user/message',
          {
            id: MessageId(msgId),
            role: 'user',
            content: [{ type: 'text', text: buildCheckpointNoticeText(cp) }],
            source: {
              kind: 'runtime-context',
              form: 'notice',
              summary: buildCheckpointNoticeSummary(cp),
            },
          } as never,
          { surfaceOp: 'append' },
        )
        existing.seenIds.add(msgId)
        count += 1
      } finally {
        session.append('step/end', { turn: turnNum, step: 1 })
        session.append('turn/end', { turn: turnNum, reason: { kind: 'stop' } } as never)
      }
    }
    if (count > 0) {
      await store.flush?.(session)
    }
    return { projected: count, deferredByOpenTurn: false }
  }

  async bootstrapFromSidecar(): Promise<void> {
    if (this.disposed || !this.sidecar) return
    try {
      const store = this.sessionStore()
      const bindings = (await this.sidecar.listBindings?.()) ?? []
      for (const entry of bindings) {
        const binding = entry?.binding
        if (!binding || binding.provider !== `acp-${this.profileId}`) continue
        if (typeof binding.agentSessionId !== 'string' || !UUID_RE.test(binding.agentSessionId)) continue
        this.watchSession(entry.dshSessionId, binding.agentSessionId)
        if (store === undefined || store.get(SessionId(entry.dshSessionId)) === undefined) continue
        await this.syncSession(entry.dshSessionId, binding.agentSessionId).catch((error: unknown) => {
          this.log?.(
            `dsh-acp: antigravity main sync bootstrap failed for ${entry.dshSessionId}: ${error instanceof Error ? error.message : String(error)}`,
          )
        })
      }
    } catch (error) {
      this.log?.(
        `dsh-acp: antigravity main transcript sync bootstrap failed: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
    this.ensureTimer()
  }

  private ensureTimer(): void {
    if (this.disposed || this.timer !== undefined || this.watched.size === 0) return
    this.timer = setInterval(() => {
      void this.pollAll().catch((error: unknown) => {
        this.log?.(
          `dsh-acp: antigravity main sync poll failed: ${error instanceof Error ? error.message : String(error)}`,
        )
      })
    }, SYNC_POLL_MS)
    this.timer.unref?.()
  }

  async pollAll(): Promise<void> {
    if (this.disposed || this.polling) return
    this.polling = true
    try {
      const store = this.sessionStore()
      for (const [dshSessionId, entry] of [...this.watched.entries()]) {
        if (this.disposed) break
        if (this.isBlockedByDshTurn(dshSessionId)) continue
        if (store === undefined || store.get(SessionId(dshSessionId)) === undefined) {
          entry.tailer.evictMemoryCache()
          continue
        }
        if (!entry.tailer.hasFileChanged()) continue
        await this.syncSession(dshSessionId, entry.acpSessionId).catch((error: unknown) => {
          this.log?.(
            `dsh-acp: antigravity main sync failed for ${dshSessionId}: ${error instanceof Error ? error.message : String(error)}`,
          )
        })
      }
    } finally {
      this.polling = false
    }
  }

  dispose(): void {
    this.disposed = true
    if (this.timer !== undefined) {
      clearInterval(this.timer)
      this.timer = undefined
    }
    for (const cancel of [...this.pendingSettleCancels]) {
      cancel()
    }
    this.pendingSettleCancels.clear()
    for (const timer of this.pendingSettleTimers) {
      clearTimeout(timer)
    }
    this.pendingSettleTimers.clear()
    this.dshTurnLeases.clear()
    this.finishingLeases.clear()
    for (const entry of this.watched.values()) {
      entry.tailer.evictMemoryCache()
    }
    this.watched.clear()
    this.queues.clear()
  }
}
