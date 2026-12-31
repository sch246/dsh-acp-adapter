/// <reference types="node" />
/**
 * Live incremental DSH child-session writer for Antigravity (`agy`) subagents.
 *
 * Each `agy` subagent conversation maps stably 1:1 to one real DSH child Session
 * (origin: 'subagent', mode: 'one-shot' so browser remains read-only while the
 * host observer streams all turns, tool calls, tool results, and peer messages
 * into the same native child session).
 */
import { createHash } from 'node:crypto'
import {
  SESSION_FORMAT_VERSION,
  SessionId,
  SessionLogOffset,
  type Session,
  type SessionEvent,
  type SessionHeader,
} from '@deepseek-ai/dsh-session'
import { SUBAGENT_DESCRIPTOR_VERSION } from '@deepseek-ai/dsh-subagent'
import { AssistantStreamAccumulator, type AssistantMessage } from '@deepseek-ai/dsh-llm'
import { MessageId, ToolCallId } from '@deepseek-ai/dsh-llm/brand'
import { SessionPersistenceNotFoundError, type SessionPersistence } from '@deepseek-ai/dsh-session-persistence'
import { EXTERNAL_SUBAGENT_DESCRIPTOR_PROVIDER } from '../../contract/external-subagent.ts'
import { redactSecretText } from '../../domain/observability/redaction.ts'
import type { AcpSidecar, AcpLiveSubagentChildRecord as LiveSubagentChildRecord } from '../../persistence/sidecar.ts'

type AssistantContentBlock = AssistantMessage['content'][number]

const MAX_TOOL_OUTPUT_CHARS = 32_000
const MAX_MESSAGE_CHARS = 64_000
const STALE_RUNNING_MS = 30 * 60_000
const ERROR_STALE_RUNNING_MS = 2 * 60_000
const BOOTSTRAP_STALE_MS = 5 * 60_000
const IN_PROGRESS_STATUSES = new Set(['PENDING', 'RUNNING', 'IN_PROGRESS', 'QUEUED'])

export interface NormalizedAgyToolCall {
  readonly name: string
  readonly args: Record<string, unknown>
}

export interface NormalizedAgyStep {
  readonly stepIndex: number
  readonly type: string
  readonly createdAt?: string | undefined
  readonly status?: string | undefined
  readonly model?: string | undefined
  readonly thinking: string
  readonly content: string
  readonly error?: string | undefined
  readonly toolCalls: readonly NormalizedAgyToolCall[]
  readonly inputTokens?: number | undefined
  readonly cacheReadTokens?: number | undefined
  readonly outputTokens?: number | undefined
}

export interface PendingAgyCallState {
  callId: string
  name: string
  recipient?: string | undefined
}

export interface LiveSubagentChildState {
  committedStepIndex: number
  turn: number
  step: number
  turnOpen: boolean
  stepOpen: boolean
  pendingCalls: PendingAgyCallState[]
  adoptedLegacyPrefix: boolean
  catalogPublished: boolean
  lastModel?: string | undefined
  lastActiveAt: number
  lastStepErrored: boolean
  lastErrorMessage?: string | undefined
  syncedFileInode?: number | undefined
  syncedFileSize?: number | undefined
  syncedFileMtimeMs?: number | undefined
}

export interface ParsedAgySystemMessage {
  readonly sender: string
  readonly timestamp?: number | undefined
  readonly priority?: string | undefined
  readonly content: string
  readonly isSystem: boolean
  readonly callbackKind?: 'tool-jobs' | 'schedule' | 'runtime-context' | undefined
  readonly summary?: string | undefined
}

export interface RegisterAgyChildInfo {
  readonly vendorChildId: string
  readonly existingDshChildSessionId?: string | undefined
  readonly parentDshSessionId: string
  readonly rootAcpSessionId: string
  readonly profileId: string
  readonly profileKind?: string | undefined
  readonly bindingGeneration?: number | undefined
  readonly label?: string | undefined
  readonly cwd?: string | undefined
  readonly delegationDepth?: number | undefined
  readonly transcriptPath?: string | undefined
  readonly createdAt?: number | undefined
  readonly initialSteps?: readonly NormalizedAgyStep[] | undefined
}

export interface SyncAgyStepsOptions {
  readonly forceRunning?: boolean | undefined
  readonly isBootstrap?: boolean | undefined
  readonly fileInode?: number | undefined
  readonly fileSize?: number | undefined
  readonly fileMtimeMs?: number | undefined
}

export interface AntigravityLiveSubagentWriterDeps {
  readonly ctx?: { get?: (name: string, strict?: boolean) => unknown } | undefined
  readonly sidecar: AcpSidecar
  readonly persistence: SessionPersistence
  readonly sessions: {
    get(id: SessionId): Session | undefined
    prepare(
      id: SessionId,
      options: {
        seed?: readonly SessionEvent[]
        meta: SessionHeader
        inheritedEventCount?: SessionLogOffset
        eventState?: 'detached' | 'live'
      },
    ): Session
    enter(session: Session): () => Promise<void> | void
    announce(session: Session): void
    flush(session: Session): Promise<boolean | void>
  }
  readonly publishChild?: ((header: SessionHeader, label: string) => Promise<void>) | undefined
  readonly log?: { warn?: (message: string, fields?: Record<string, unknown>) => void }
  readonly onPeerMessageSent?: (targetVendorId: string, parentDshSessionId: string) => void
}

function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`
  if (value !== null && typeof value === 'object') {
    return `{${Object.entries(value)
      .filter(([, item]) => item !== undefined)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`)
      .join(',')}}`
  }
  return JSON.stringify(value)
}

function digestHex(value: unknown): string {
  return createHash('sha256').update(canonical(value)).digest('hex')
}

export function deterministicAgyChildSessionId(input: {
  readonly profileId: string
  readonly bindingGeneration?: number
  readonly rootAcpSessionId: string
  readonly vendorChildId: string
}): string {
  const key = {
    profileId: input.profileId,
    bindingGeneration: input.bindingGeneration ?? 1,
    rootAcpSessionId: input.rootAcpSessionId,
    vendorDelegationKey: input.vendorChildId,
  }
  return `session-dsh-acp-${digestHex(key).slice(0, 32)}`
}

function boundedText(value: unknown, limit = MAX_MESSAGE_CHARS): string {
  if (typeof value !== 'string') return ''
  const cleaned = redactSecretText(value)
  return cleaned.length <= limit ? cleaned : `${cleaned.slice(0, limit)}… [truncated]`
}

export function unquoteTranscriptArg(raw: unknown): unknown {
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

export function unquoteTranscriptArgs(args: unknown): Record<string, unknown> {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return {}
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(args)) {
    out[key] = unquoteTranscriptArg(value)
  }
  return out
}

/**
 * Summarize an internal Antigravity callback sender (e.g. `<uuid>/task-54`, `<uuid>/timer-1`)
 * into a native DSH collapsible notice descriptor (`tool-jobs` / `schedule` / `runtime-context`).
 */
function classifyInternalCallback(
  sender: string,
  content: string,
): { callbackKind: 'tool-jobs' | 'schedule' | 'runtime-context'; summary: string } | undefined {
  if (typeof sender !== 'string' || !sender.includes('/')) return undefined
  const suffix = sender.slice(sender.indexOf('/') + 1).trim()
  const lowerSuffix = suffix.toLowerCase()
  const isTask = /^task(?:[-_]|$)/i.test(suffix) || lowerSuffix.includes('task')
  const isSchedule = /^(?:timer|cron|schedule)(?:[-_]|$)/i.test(suffix)
  const callbackKind: 'tool-jobs' | 'schedule' | 'runtime-context' = isTask
    ? 'tool-jobs'
    : isSchedule
      ? 'schedule'
      : 'runtime-context'

  const text = typeof content === 'string' ? content : ''
  const durMatch = text.match(/Duration:\s*([^\r\n]+)/i)
  const exitMatch = text.match(/Command exited with code\s+(-?\d+)/i)
  const stillRunningMatch = text.match(/still running after\s+([^\s:]+)/i)

  let summary: string
  if (isTask) {
    const tag = suffix || 'task'
    if (/was canceled/i.test(text)) {
      summary = `后台任务 ${tag} 已取消`
    } else if (stillRunningMatch) {
      summary = `后台任务 ${tag} 仍在运行 (${stillRunningMatch[1]})`
    } else if (/finished with result/i.test(text)) {
      const parts: string[] = []
      if (durMatch) parts.push(durMatch[1]!.trim())
      if (exitMatch) parts.push(`exit ${exitMatch[1]}`)
      summary = parts.length > 0 ? `后台任务 ${tag} 已完成 (${parts.join(', ')})` : `后台任务 ${tag} 已完成`
    } else {
      summary = `后台任务通知 (${tag})`
    }
  } else if (isSchedule) {
    summary = suffix ? `定时任务通知 (${suffix})` : '定时任务通知'
  } else {
    summary = suffix ? `系统回调 (${suffix})` : '系统回调'
  }

  return { callbackKind, summary }
}

/**
 * Parse Antigravity's `<SYSTEM_MESSAGE>` envelope into
 * `{ sender, timestamp, priority, content, isSystem, callbackKind?, summary? }`.
 */
export function parseAgySystemMessage(rawContent: string): ParsedAgySystemMessage | undefined {
  if (typeof rawContent !== 'string' || rawContent.length === 0) return undefined
  // The preamble itself literally contains the phrase "a <SYSTEM_MESSAGE>",
  // so slice from the LAST opening <SYSTEM_MESSAGE> tag before </SYSTEM_MESSAGE>.
  const openIdx = rawContent.lastIndexOf('<SYSTEM_MESSAGE>')
  const closeIdx = rawContent.lastIndexOf('</SYSTEM_MESSAGE>')
  const body = (
    openIdx >= 0 && closeIdx > openIdx ? rawContent.slice(openIdx + '<SYSTEM_MESSAGE>'.length, closeIdx) : rawContent
  ).trim()
  const headerMatch = body.match(
    /\[Message\]\s+timestamp=([^\s]+)\s+sender=([^\s]+)(?:\s+priority=([^\s]+))?\s+content=([\s\S]*)$/,
  )
  if (!headerMatch) {
    return {
      sender: 'system',
      timestamp: undefined,
      priority: undefined,
      content: body,
      isSystem: true,
    }
  }
  const timestamp = Date.parse(headerMatch[1]!)
  const sender = headerMatch[2]!.trim()
  const priority = headerMatch[3]?.trim()
  const content = headerMatch[4]!.trim()
  const callback = classifyInternalCallback(sender, content)
  return {
    sender,
    timestamp: Number.isFinite(timestamp) ? timestamp : undefined,
    priority,
    content,
    isSystem: sender === 'system' || sender.toLowerCase() === 'system',
    ...(callback ?? {}),
  }
}

function cleanGenericToolOutput(rawContent: unknown): string {
  if (typeof rawContent !== 'string') return ''
  // Strip standard Created At / Completed At header lines for clean native tool output display
  const lines = rawContent.split(/\r?\n/)
  let start = 0
  while (start < lines.length && /^(?:Created At|Completed At):\s+/i.test(lines[start]!)) {
    start += 1
  }
  const stripped = lines.slice(start).join('\n').trim()
  return boundedText(stripped || rawContent.trim(), MAX_TOOL_OUTPUT_CHARS)
}

function isLegacyOneShotSnapshot(events: readonly SessionEvent[]): boolean {
  if (!Array.isArray(events) || events.length !== 7) return false
  const e0 = events[0] as { type?: string }
  const e1 = events[1] as { type?: string }
  const e2 = events[2] as { type?: string }
  const e3 = events[3] as { type?: string; data?: { id?: unknown } }
  const e4 = events[4] as { type?: string; data?: { message?: { id?: unknown } } }
  const e5 = events[5] as { type?: string }
  const e6 = events[6] as { type?: string }
  return (
    e0?.type === 'subagent/descriptor' &&
    e1?.type === 'turn/start' &&
    e2?.type === 'step/start' &&
    e3?.type === 'user/message' &&
    String(e3?.data?.id ?? '').endsWith(':external-task') &&
    e4?.type === 'assistant/message' &&
    String(e4?.data?.message?.id ?? '').endsWith(':external-result') &&
    e5?.type === 'step/end' &&
    e6?.type === 'turn/end'
  )
}

function inferLegacyCoveredStepIndex(parsedSteps: readonly NormalizedAgyStep[]): number {
  let firstRealSystemSeen = false
  for (let i = 0; i < parsedSteps.length; i++) {
    const s = parsedSteps[i]!
    if (s.type === 'SYSTEM_MESSAGE') {
      const parsed = parseAgySystemMessage(s.content)
      if (parsed && !parsed.isSystem) {
        if (!firstRealSystemSeen) {
          firstRealSystemSeen = true
        } else {
          return i > 0 ? parsedSteps[i - 1]!.stepIndex : -1
        }
      }
    }
    if (s.type === 'PLANNER_RESPONSE' && s.status === 'DONE' && s.toolCalls.length === 0) {
      return s.stepIndex
    }
  }
  return parsedSteps.length > 0 ? parsedSteps[parsedSteps.length - 1]!.stepIndex : -1
}

function defaultChildState(): LiveSubagentChildState {
  return {
    committedStepIndex: -1,
    turn: 0,
    step: 0,
    turnOpen: false,
    stepOpen: false,
    pendingCalls: [],
    adoptedLegacyPrefix: false,
    catalogPublished: false,
    lastModel: undefined,
    lastActiveAt: 0,
    lastStepErrored: false,
    lastErrorMessage: undefined,
  }
}

function buildAssistantPayload(
  childSessionId: string,
  record: LiveSubagentChildRecord,
  stepObj: NormalizedAgyStep,
  turn: number,
  step: number,
  nowMs: number,
) {
  const blocks: AssistantContentBlock[] = []
  const stream = new AssistantStreamAccumulator()
  let blockIdx = 0
  const thinking = typeof stepObj.thinking === 'string' ? stepObj.thinking.trim() : ''
  if (thinking.length > 0) {
    const safeThinking = boundedText(thinking, MAX_MESSAGE_CHARS)
    blocks.push({ type: 'reasoning', text: safeThinking })
    stream.push({ time: nowMs, chunk: { type: 'block-start', index: blockIdx, blockType: 'reasoning' } })
    stream.push({ time: nowMs, chunk: { type: 'reasoning-delta', index: blockIdx, text: safeThinking } })
    stream.push({
      time: nowMs,
      chunk: { type: 'block-end', index: blockIdx, block: { type: 'reasoning', text: safeThinking } },
    })
    blockIdx += 1
  }
  const text = typeof stepObj.content === 'string' ? stepObj.content.trim() : ''
  if (text.length > 0) {
    const safeText = boundedText(text, MAX_MESSAGE_CHARS)
    blocks.push({ type: 'text', text: safeText })
    stream.push({ time: nowMs, chunk: { type: 'block-start', index: blockIdx, blockType: 'text' } })
    stream.push({ time: nowMs, chunk: { type: 'text-delta', index: blockIdx, text: safeText } })
    stream.push({
      time: nowMs,
      chunk: { type: 'block-end', index: blockIdx, block: { type: 'text', text: safeText } },
    })
    blockIdx += 1
  }
  const calls: Array<{ callId: ToolCallId; name: string; argumentsJson: string; recipient?: string | undefined }> = []
  for (let i = 0; i < stepObj.toolCalls.length; i++) {
    const tc = stepObj.toolCalls[i]!
    const callId = ToolCallId(`agy:${record.vendorChildId.slice(0, 8)}:s${stepObj.stepIndex}:c${i}`)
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
    calls.push({
      callId,
      name: tc.name,
      argumentsJson: argsJson,
      recipient:
        tc.name === 'send_message' && typeof argsObj.Recipient === 'string' ? argsObj.Recipient.trim() : undefined,
    })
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
  const stateLastModel = typeof record.state?.lastModel === 'string' ? record.state.lastModel : undefined
  const modelId =
    typeof stepObj.model === 'string' && stepObj.model.length > 0
      ? redactSecretText(stepObj.model)
      : (stateLastModel ?? 'antigravity-subagent')
  const message = {
    id: MessageId(`${childSessionId}:agy-asst:s${stepObj.stepIndex}`),
    role: 'assistant' as const,
    content: blocks,
    source: {
      kind: 'model' as const,
      provider: EXTERNAL_SUBAGENT_DESCRIPTOR_PROVIDER,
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
    modelId,
  }
}

export class AntigravityLiveSubagentWriter {
  private readonly ctx?: AntigravityLiveSubagentWriterDeps['ctx']
  private readonly sidecar: AcpSidecar
  private readonly persistence: SessionPersistence
  private readonly sessions: AntigravityLiveSubagentWriterDeps['sessions']
  private readonly publishChild?: AntigravityLiveSubagentWriterDeps['publishChild']
  private readonly log?: AntigravityLiveSubagentWriterDeps['log']
  private readonly onPeerMessageSent?: AntigravityLiveSubagentWriterDeps['onPeerMessageSent']
  /** Per vendorChildId serialized write queue */
  private readonly queues = new Map<string, Promise<unknown>>()
  /** Owned live session detach callbacks: dshChildSessionId -> detach() */
  private readonly ownedDetachers = new Map<string, () => Promise<void> | void>()
  /** Currently reported externally-running child session IDs */
  private readonly runningSessions = new Set<string>()
  private disposed = false

  constructor(deps: AntigravityLiveSubagentWriterDeps) {
    this.ctx = deps.ctx
    this.sidecar = deps.sidecar
    this.persistence = deps.persistence
    this.sessions = deps.sessions
    this.publishChild = deps.publishChild
    this.log = deps.log
    this.onPeerMessageSent = deps.onPeerMessageSent
  }

  private warn(message: string, fields?: Record<string, unknown>): void {
    this.log?.warn?.(message, fields)
  }

  private getSessionController():
    | { setExternalObservedRunning?: (id: SessionId, running: boolean) => void }
    | undefined {
    if (typeof this.ctx?.get !== 'function') return undefined
    try {
      return this.ctx.get('sessionController', false) as
        | { setExternalObservedRunning?: (id: SessionId, running: boolean) => void }
        | undefined
    } catch (error) {
      this.warn(
        `dsh-acp: failed to resolve sessionController service: ${error instanceof Error ? error.message : String(error)}`,
      )
      return undefined
    }
  }

  setExternalRunning(dshChildSessionId: string, running: boolean): void {
    if (this.disposed && running) return
    const was = this.runningSessions.has(dshChildSessionId)
    if (running === was) return
    const controller = this.getSessionController()
    if (typeof controller?.setExternalObservedRunning !== 'function') return
    if (running) this.runningSessions.add(dshChildSessionId)
    else this.runningSessions.delete(dshChildSessionId)
    try {
      controller.setExternalObservedRunning(SessionId(dshChildSessionId), running)
    } catch (error) {
      // Revert local tracking so a subsequent update can retry, and surface the fault.
      if (was) this.runningSessions.add(dshChildSessionId)
      else this.runningSessions.delete(dshChildSessionId)
      this.warn(
        `dsh-acp: failed to update external running state (${String(running)}) for ${dshChildSessionId}: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
  }

  private enqueue<T>(vendorChildId: string, task: () => Promise<T>): Promise<T | undefined> {
    if (this.disposed) return Promise.resolve(undefined)
    const prev = this.queues.get(vendorChildId) ?? Promise.resolve()
    // Keep queue isolated across consecutive tasks; callers observe or log the returned promise.
    const next = prev
      .catch(() => undefined)
      .then(() => {
        if (this.disposed) return undefined
        return task()
      })
    this.queues.set(vendorChildId, next)
    const cleanup = () => {
      if (this.queues.get(vendorChildId) === next) this.queues.delete(vendorChildId)
    }
    void next.then(cleanup, cleanup)
    return next
  }

  resolveVendorConversation(vendorChildId: string) {
    const rec = this.sidecar?.getLiveSubagentChildByVendorId?.(vendorChildId)
    if (!rec) return undefined
    return {
      vendorChildId: rec.vendorChildId,
      parentSessionId: rec.parentDshSessionId,
      childSessionId: rec.dshChildSessionId,
      mode: rec.mode,
      label: rec.label,
      transcriptPath: rec.transcriptPath,
    }
  }

  private resolveRootDshSessionId(record: LiveSubagentChildRecord): string {
    let current = record.parentDshSessionId
    const visited = new Set<string>([record.dshChildSessionId])
    for (let depth = 0; depth < 16; depth++) {
      if (visited.has(current)) break
      visited.add(current)
      const parentRec = this.sidecar?.getLiveSubagentChildByDshSessionId?.(current)
      if (!parentRec) break
      current = parentRec.parentDshSessionId
    }
    return current
  }

  private resolveSenderSessionId(senderVendorId: string, record: LiveSubagentChildRecord): SessionId | undefined {
    if (typeof senderVendorId !== 'string' || senderVendorId.length === 0) return undefined
    if (senderVendorId === record.rootAcpSessionId) return SessionId(this.resolveRootDshSessionId(record))
    const peer = this.sidecar?.getLiveSubagentChildByVendorId?.(senderVendorId)
    if (
      peer &&
      (peer.parentDshSessionId === record.parentDshSessionId || peer.rootAcpSessionId === record.rootAcpSessionId)
    )
      return SessionId(peer.dshChildSessionId)
    return undefined
  }

  private resolveSenderLabel(senderVendorId: string, record: LiveSubagentChildRecord): string | undefined {
    if (senderVendorId === record.rootAcpSessionId) return undefined
    const peer = this.sidecar?.getLiveSubagentChildByVendorId?.(senderVendorId)
    if (
      peer &&
      peer.label &&
      (peer.parentDshSessionId === record.parentDshSessionId || peer.rootAcpSessionId === record.rootAcpSessionId)
    )
      return peer.label
    return undefined
  }

  private async publishChildCatalogWithParent(
    sessionHeader: SessionHeader,
    parentDshSessionId: string,
    label: string,
    visited = new Set<string>(),
  ): Promise<boolean> {
    if (!this.publishChild) return false
    const parentSid = SessionId(parentDshSessionId)
    let parent = this.sessions.get(parentSid)
    let openedTransientParent = false
    if (parent === undefined && !visited.has(parentDshSessionId)) {
      const parentRec = this.sidecar?.getLiveSubagentChildByDshSessionId?.(parentDshSessionId)
      if (parentRec !== undefined) {
        visited.add(parentDshSessionId)
        parent = await this.ensureLiveSession(parentRec)
        openedTransientParent = !this.runningSessions.has(parentDshSessionId)
      }
    }
    try {
      if (parent !== undefined) {
        await this.sessions.flush(parent)
      }
      await this.publishChild(sessionHeader, boundedText(label || 'Subagent', 256))
      return true
    } finally {
      if (openedTransientParent) {
        const detach = this.ownedDetachers.get(parentDshSessionId)
        if (detach) {
          this.ownedDetachers.delete(parentDshSessionId)
          await detach()
        }
      }
    }
  }

  /**
   * Ensure a persistent mapping and live DSH child Session exist for `vendorChildId`.
   * Immediately publishes the child into the parent's native `subagent/catalog`.
   */
  registerChild(info: RegisterAgyChildInfo): Promise<LiveSubagentChildRecord | undefined> {
    return this.enqueue(info.vendorChildId, async () => {
      const existing = this.sidecar.getLiveSubagentChildByVendorId(info.vendorChildId)
      const now = Date.now()
      const dshChildSessionId =
        existing?.dshChildSessionId ??
        info.existingDshChildSessionId ??
        deterministicAgyChildSessionId({
          profileId: info.profileId,
          bindingGeneration: info.bindingGeneration ?? 1,
          rootAcpSessionId: info.rootAcpSessionId,
          vendorChildId: info.vendorChildId,
        })
      const state: LiveSubagentChildState =
        existing?.state && Object.keys(existing.state).length > 0
          ? { ...defaultChildState(), ...(existing.state as Partial<LiveSubagentChildState>) }
          : defaultChildState()
      const record = this.sidecar.upsertLiveSubagentChild({
        vendorChildId: info.vendorChildId,
        dshChildSessionId,
        parentDshSessionId: existing?.parentDshSessionId ?? info.parentDshSessionId,
        rootAcpSessionId: existing?.rootAcpSessionId ?? info.rootAcpSessionId,
        profileId: existing?.profileId ?? info.profileId,
        profileKind: existing?.profileKind ?? info.profileKind ?? 'antigravity',
        bindingGeneration: existing?.bindingGeneration ?? info.bindingGeneration ?? 1,
        label:
          info.label && info.label !== 'Subagent' ? info.label : (existing?.label ?? info.label ?? 'Subagent'),
        mode: existing?.mode ?? 'one-shot',
        cwd: existing?.cwd ?? info.cwd,
        delegationDepth: existing?.delegationDepth ?? info.delegationDepth ?? 1,
        transcriptPath: info.transcriptPath || existing?.transcriptPath || '',
        takeoverState: existing?.takeoverState ?? 'active',
        state: state as unknown as Record<string, unknown>,
        createdAt: existing?.createdAt ?? info.createdAt ?? now,
        updatedAt: now,
      })
      if (!record) return undefined
      await this.ensureLiveSession(record, info.initialSteps)
      return this.sidecar.getLiveSubagentChildByVendorId(info.vendorChildId) ?? record
    })
  }

  async ensureLiveSession(
    record: LiveSubagentChildRecord,
    parsedStepsForAdoption?: readonly NormalizedAgyStep[],
  ): Promise<Session> {
    const sid = SessionId(record.dshChildSessionId)
    let session = this.sessions.get(sid)
    let stateChanged = false
    const state: LiveSubagentChildState = {
      ...defaultChildState(),
      ...(record.state as Partial<LiveSubagentChildState>),
    }

    if (session === undefined) {
      let handle
      try {
        handle = await this.persistence.open(sid, 'write')
      } catch (error) {
        if (!(error instanceof SessionPersistenceNotFoundError)) throw error
        handle = undefined
      }

      if (handle !== undefined) {
        let entered = false
        let existingEvents: readonly SessionEvent[] = []
        try {
          const readResult = await handle.read()
          existingEvents = readResult.events
          const prepared = this.sessions.prepare(sid, {
            seed: existingEvents,
            meta: handle.header,
            inheritedEventCount: handle.inheritedEventCount ?? SessionLogOffset(0),
            eventState: 'detached',
          })
          // Persist any constructor-synthesized suffix (e.g. `session/end-seed` at seq=7)
          // BEFORE entering/announcing so strict restore never sees a seq gap!
          const suffix = prepared.snapshotEvents(SessionLogOffset(existingEvents.length))
          if (suffix.length > 0) {
            await handle.append(suffix)
            await handle.flush()
          }
          const detach = this.sessions.enter(prepared)
          entered = true
          this.ownedDetachers.set(record.dshChildSessionId, detach)
          this.sessions.announce(prepared)
          session = prepared
        } catch (error) {
          if (!entered) {
            await handle.close().catch((closeError: unknown) => {
              this.warn(
                `dsh-acp: failed to close persistence handle during rollback for ${record.dshChildSessionId}: ${closeError instanceof Error ? closeError.message : String(closeError)}`,
              )
            })
          }
          throw error
        }

        if (!state.adoptedLegacyPrefix && state.committedStepIndex < 0 && isLegacyOneShotSnapshot(existingEvents)) {
          const covered =
            Array.isArray(parsedStepsForAdoption) && parsedStepsForAdoption.length > 0
              ? inferLegacyCoveredStepIndex(parsedStepsForAdoption)
              : -1
          state.adoptedLegacyPrefix = true
          state.committedStepIndex = covered
          state.turn = 1
          state.step = 1
          state.turnOpen = false
          state.stepOpen = false
          state.pendingCalls = []
          state.catalogPublished = true
          stateChanged = true
        } else if (state.committedStepIndex < 0 && existingEvents.length > 0) {
          let maxStep = -1
          for (const ev of existingEvents) {
            const data = (ev as { data?: { id?: unknown; message?: { id?: unknown } } }).data
            const mid = String(data?.id ?? data?.message?.id ?? '')
            const m = mid.match(/:agy-(?:in|asst|toolres):s(\d+)$/)
            if (m) {
              const n = Number(m[1])
              if (Number.isInteger(n) && n > maxStep) maxStep = n
            }
          }
          if (maxStep >= 0) {
            state.committedStepIndex = maxStep
          }
          const reversed = [...existingEvents].reverse()
          const lastTurnStart = reversed.find((e) => e.type === 'turn/start') as
            | { seq: number; data?: { turn?: unknown } }
            | undefined
          const lastTurnEnd = reversed.find((e) => e.type === 'turn/end') as { seq: number } | undefined
          state.turn = Number(lastTurnStart?.data?.turn ?? 1)
          state.turnOpen =
            lastTurnStart !== undefined && (lastTurnEnd === undefined || lastTurnEnd.seq < lastTurnStart.seq)
          state.stepOpen = false
          state.pendingCalls = []
          stateChanged = true
        }
      } else {
        const parent = this.sessions.get(SessionId(record.parentDshSessionId))
        const cwd = record.cwd ?? parent?.header?.cwd ?? process.cwd()
        const header: SessionHeader = {
          version: SESSION_FORMAT_VERSION,
          id: sid,
          createdAt: record.createdAt || Date.now(),
          cwd,
          parentSession: SessionId(record.parentDshSessionId),
          isSeeded: false,
          origin: 'subagent',
          delegationDepth: record.delegationDepth || 1,
        }
        const prepared = this.sessions.prepare(sid, { meta: header })
        const createHandle = await this.persistence.create(prepared.header, {
          inheritedEventCount: prepared.inheritedEventCount,
        })
        let entered = false
        try {
          const detach = this.sessions.enter(prepared)
          entered = true
          this.ownedDetachers.set(record.dshChildSessionId, detach)
          this.sessions.announce(prepared)
          prepared.append('subagent/descriptor', {
            version: SUBAGENT_DESCRIPTOR_VERSION,
            mode: 'one-shot',
            provider: EXTERNAL_SUBAGENT_DESCRIPTOR_PROVIDER,
            label: boundedText(record.label || 'Subagent', 256),
          })
          await this.sessions.flush(prepared)
          session = prepared
        } catch (error) {
          if (!entered) {
            await createHandle.close().catch((closeError: unknown) => {
              this.warn(
                `dsh-acp: failed to close newly created persistence handle during rollback for ${record.dshChildSessionId}: ${closeError instanceof Error ? closeError.message : String(closeError)}`,
              )
            })
          }
          throw error
        }
      }
    }

    if (!state.catalogPublished && this.publishChild) {
      try {
        if (
          await this.publishChildCatalogWithParent(
            session.header,
            record.parentDshSessionId,
            record.label || 'Subagent',
          )
        ) {
          state.catalogPublished = true
          stateChanged = true
        }
      } catch (error) {
        this.log?.warn?.(
          `dsh-acp: antigravity live child catalog publish deferred for ${record.dshChildSessionId}: ${error instanceof Error ? error.message : String(error)}`,
        )
      }
    }

    if (stateChanged) {
      this.sidecar.upsertLiveSubagentChild({
        ...record,
        state: state as unknown as Record<string, unknown>,
        updatedAt: Date.now(),
      })
    }
    return session
  }

  syncSteps(
    vendorChildId: string,
    parsedSteps: readonly NormalizedAgyStep[],
    opts: SyncAgyStepsOptions = {},
  ): Promise<{ appended: number; turnOpen: boolean; running?: boolean; dshChildSessionId?: string } | undefined> {
    return this.enqueue(vendorChildId, async () => {
      const record = this.sidecar.getLiveSubagentChildByVendorId(vendorChildId)
      if (!record) return { appended: 0, turnOpen: false }
      const session = await this.ensureLiveSession(record, parsedSteps)
      const freshRecord = this.sidecar.getLiveSubagentChildByVendorId(vendorChildId) ?? record
      const state: LiveSubagentChildState = {
        ...defaultChildState(),
        ...(freshRecord.state as Partial<LiveSubagentChildState>),
        pendingCalls: Array.isArray((freshRecord.state as Partial<LiveSubagentChildState>)?.pendingCalls)
          ? [...((freshRecord.state as Partial<LiveSubagentChildState>).pendingCalls ?? [])]
          : [],
      }
      const peerTargetsToWake = new Set<string>()

      let appended = 0
      let stateDirty = false
      let sawPendingStep = false
      const now = Date.now()

      if (!state.catalogPublished && this.publishChild) {
        try {
          if (
            await this.publishChildCatalogWithParent(
              session.header,
              freshRecord.parentDshSessionId,
              freshRecord.label || 'Subagent',
            )
          ) {
            state.catalogPublished = true
            stateDirty = true
          }
        } catch (error) {
          this.warn(
            `dsh-acp: antigravity live child catalog publish retry failed for ${freshRecord.dshChildSessionId}: ${error instanceof Error ? error.message : String(error)}`,
          )
        }
      }

      for (let idx = 0; idx < parsedSteps.length; idx++) {
        const stepObj = parsedSteps[idx]!
        if (stepObj.stepIndex <= state.committedStepIndex) continue

        const isLastStep = idx === parsedSteps.length - 1
        if (isLastStep && stepObj.status && IN_PROGRESS_STATUSES.has(stepObj.status.toUpperCase())) {
          const isBgToolNotice =
            stepObj.type === 'GENERIC' &&
            typeof stepObj.content === 'string' &&
            stepObj.content.includes('Tool is running as a background task')
          if (!isBgToolNotice) {
            sawPendingStep = true
            break
          }
        }

        if (stepObj.type === 'SYSTEM_MESSAGE' || stepObj.type === 'USER_INPUT') {
          const parsed: ParsedAgySystemMessage | undefined =
            stepObj.type === 'USER_INPUT'
              ? {
                  sender: freshRecord.rootAcpSessionId,
                  timestamp: undefined,
                  content: stepObj.content,
                  isSystem: false,
                }
              : parseAgySystemMessage(stepObj.content)
          if (!parsed || parsed.isSystem) {
            state.committedStepIndex = stepObj.stepIndex
            continue
          }
          if (!state.turnOpen) {
            state.turn = (state.turn || 0) + 1
            state.step = 1
            state.turnOpen = true
            state.stepOpen = true
            state.pendingCalls = []
            session.append('turn/start', { turn: state.turn })
            session.append('step/start', { turn: state.turn, step: state.step })
            appended += 2
          } else if (!state.stepOpen) {
            state.step = (state.step || 0) + 1
            state.stepOpen = true
            state.pendingCalls = []
            session.append('step/start', { turn: state.turn, step: state.step })
            appended += 1
          } else if (state.pendingCalls.length > 0) {
            session.append('step/end', { turn: state.turn, step: state.step })
            state.step += 1
            state.pendingCalls = []
            session.append('step/start', { turn: state.turn, step: state.step })
            appended += 2
          }

          const senderSessionId = parsed.callbackKind
            ? undefined
            : this.resolveSenderSessionId(parsed.sender, freshRecord)
          const senderLabel = parsed.callbackKind ? undefined : this.resolveSenderLabel(parsed.sender, freshRecord)
          const source = parsed.callbackKind
            ? ({
                kind: parsed.callbackKind,
                form: 'notice',
                summary: parsed.summary || '后台任务通知',
              } as const)
            : senderSessionId !== undefined
              ? ({ kind: 'agent-message', form: 'relay', senderSessionId } as const)
              : ({ kind: 'user' } as const)
          const displayText =
            senderLabel !== undefined
              ? `[来自 ${senderLabel}]\n${boundedText(parsed.content, MAX_MESSAGE_CHARS)}`
              : boundedText(parsed.content, MAX_MESSAGE_CHARS)
          session.append(
            'user/message',
            {
              id: MessageId(`${freshRecord.dshChildSessionId}:agy-in:s${stepObj.stepIndex}`),
              role: 'user',
              content: [{ type: 'text', text: displayText || ' ' }],
              source: source as never,
            },
            { surfaceOp: 'append' },
          )
          appended += 1
          state.lastStepErrored = false
          state.lastErrorMessage = undefined
          state.lastActiveAt = now
          state.committedStepIndex = stepObj.stepIndex
          stateDirty = true
          continue
        }

        if (stepObj.type === 'PLANNER_RESPONSE') {
          const statusUpper = String(stepObj.status ?? 'DONE').toUpperCase()
          if (statusUpper === 'ERROR') {
            state.lastStepErrored = true
            if (typeof stepObj.error === 'string' && stepObj.error.trim().length > 0) {
              state.lastErrorMessage = boundedText(stepObj.error.trim(), 512)
            }
            state.lastActiveAt = now
            state.committedStepIndex = stepObj.stepIndex
            stateDirty = true
            continue
          }
          if (statusUpper === 'CANCELED' || statusUpper === 'CANCELLED') {
            if (state.stepOpen) {
              session.append('step/end', { turn: state.turn, step: state.step })
              appended += 1
              state.stepOpen = false
            }
            if (state.turnOpen) {
              session.append('turn/end', { turn: state.turn, reason: { kind: 'aborted', reason: { kind: 'parent' } } })
              appended += 1
              state.turnOpen = false
            }
            state.pendingCalls = []
            state.lastStepErrored = false
            state.lastErrorMessage = undefined
            state.lastActiveAt = now
            state.committedStepIndex = stepObj.stepIndex
            stateDirty = true
            continue
          }
          if (!state.turnOpen) {
            state.turn = (state.turn || 0) + 1
            state.step = 1
            state.turnOpen = true
            state.stepOpen = true
            state.pendingCalls = []
            session.append('turn/start', { turn: state.turn })
            session.append('step/start', { turn: state.turn, step: state.step })
            appended += 2
          } else if (!state.stepOpen) {
            state.step = (state.step || 0) + 1
            state.stepOpen = true
            state.pendingCalls = []
            session.append('step/start', { turn: state.turn, step: state.step })
            appended += 1
          }

          const built = buildAssistantPayload(
            freshRecord.dshChildSessionId,
            freshRecord,
            stepObj,
            state.turn,
            state.step,
            now,
          )
          state.lastModel = built.modelId
          session.append('assistant/message', built.eventData as never, { surfaceOp: 'append' })
          appended += 1

          if (built.calls.length > 0) {
            for (const call of built.calls) {
              session.append('tool/call', {
                turn: state.turn,
                step: state.step,
                callId: call.callId,
                name: call.name,
                arguments: call.argumentsJson,
              })
              appended += 1
              state.pendingCalls.push({
                callId: call.callId,
                name: call.name,
                ...(call.recipient ? { recipient: call.recipient } : {}),
              })
              if (call.recipient && call.recipient !== freshRecord.rootAcpSessionId) {
                peerTargetsToWake.add(call.recipient)
              }
            }
          } else {
            session.append('step/end', { turn: state.turn, step: state.step })
            session.append('turn/end', { turn: state.turn, reason: { kind: 'completed' } } as never)
            appended += 2
            state.stepOpen = false
            state.turnOpen = false
            state.pendingCalls = []
          }
          state.lastStepErrored = false
          state.lastErrorMessage = undefined
          state.lastActiveAt = now
          state.committedStepIndex = stepObj.stepIndex
          stateDirty = true
          continue
        }

        if (stepObj.type === 'GENERIC') {
          const text = cleanGenericToolOutput(stepObj.content)
          const statusUpper = String(stepObj.status ?? 'DONE').toUpperCase()
          const sentMatch =
            typeof stepObj.content === 'string' ? stepObj.content.match(/Message sent to "([0-9a-f-]{8,})"/i) : null
          if (sentMatch && sentMatch[1] && sentMatch[1] !== freshRecord.rootAcpSessionId) {
            peerTargetsToWake.add(sentMatch[1])
          }
          if (state.pendingCalls.length > 0) {
            let matchIdx = 0
            if (sentMatch && sentMatch[1]) {
              const byRecip = state.pendingCalls.findIndex(
                (c) => c.name === 'send_message' && c.recipient === sentMatch[1],
              )
              if (byRecip >= 0) matchIdx = byRecip
            }
            const [matched] = state.pendingCalls.splice(matchIdx, 1)
            if (matched) {
              const callId = ToolCallId(matched.callId)
              const isError =
                statusUpper === 'ERROR' ||
                statusUpper === 'INVALID' ||
                /\b(?:Command exited with code [1-9]|Error:|failed:)/i.test(text)
              session.append(
                'tool/result',
                {
                  turn: state.turn,
                  step: state.step,
                  message: {
                    id: MessageId(`${freshRecord.dshChildSessionId}:agy-toolres:s${stepObj.stepIndex}`),
                    role: 'tool',
                    source: { kind: 'tool', callId },
                    toolCallId: callId,
                    content: [{ type: 'text', text: text || '(empty output)' }],
                    ...(isError ? { isError: true } : {}),
                  },
                } as never,
                { surfaceOp: 'append' },
              )
              appended += 1
              if (state.pendingCalls.length === 0 && state.stepOpen) {
                session.append('step/end', { turn: state.turn, step: state.step })
                appended += 1
                state.stepOpen = false
              }
            }
          }
          state.lastStepErrored = false
          state.lastErrorMessage = undefined
          state.lastActiveAt = now
          state.committedStepIndex = stepObj.stepIndex
          stateDirty = true
          continue
        }

        if (stepObj.type === 'ERROR_MESSAGE') {
          state.lastStepErrored = true
          if (typeof stepObj.error === 'string' && stepObj.error.trim().length > 0) {
            state.lastErrorMessage = boundedText(stepObj.error.trim(), 512)
          }
          state.lastActiveAt = now
          state.committedStepIndex = stepObj.stepIndex
          stateDirty = true
          continue
        }

        state.committedStepIndex = stepObj.stepIndex
        stateDirty = true
      }

      const lastParsedStep = parsedSteps.length > 0 ? parsedSteps[parsedSteps.length - 1] : undefined
      const trailingErrored =
        state.lastStepErrored === true ||
        (lastParsedStep !== undefined &&
          (lastParsedStep.type === 'ERROR_MESSAGE' ||
            (lastParsedStep.type === 'PLANNER_RESPONSE' &&
              String(lastParsedStep.status ?? '').toUpperCase() === 'ERROR')))

      const fileAgeMs =
        typeof opts.fileMtimeMs === 'number' && opts.fileMtimeMs > 0 ? Math.max(0, now - opts.fileMtimeMs) : 0
      const staleThreshold =
        opts.isBootstrap === true
          ? BOOTSTRAP_STALE_MS
          : trailingErrored
            ? ERROR_STALE_RUNNING_MS
            : STALE_RUNNING_MS
      const fileTooOld = fileAgeMs > staleThreshold
      const stale =
        opts.forceRunning !== true &&
        (fileTooOld ||
          (!sawPendingStep && state.turnOpen && state.lastActiveAt > 0 && now - state.lastActiveAt > staleThreshold))

      if (trailingErrored && state.turnOpen && stale) {
        if (state.stepOpen) {
          session.append('step/end', { turn: state.turn, step: state.step })
          appended += 1
          state.stepOpen = false
        }
        const errMsg =
          state.lastErrorMessage ||
          (typeof lastParsedStep?.error === 'string' && lastParsedStep.error.trim().length > 0
            ? boundedText(lastParsedStep.error.trim(), 512)
            : 'Antigravity subagent stopped after model error')
        session.append('turn/end', {
          turn: state.turn,
          reason: { kind: 'error', error: { message: errMsg, code: 'ACP_SUBAGENT_ERROR' } },
        } as never)
        appended += 1
        state.turnOpen = false
        state.pendingCalls = []
        state.lastStepErrored = false
        stateDirty = true
      }

      if (appended > 0) {
        await this.sessions.flush(session)
      }

      const shouldRun = (state.turnOpen || sawPendingStep || opts.forceRunning === true) && !stale
      if (
        !shouldRun &&
        !state.turnOpen &&
        !sawPendingStep &&
        !state.lastStepErrored &&
        typeof opts.fileInode === 'number' &&
        typeof opts.fileSize === 'number' &&
        typeof opts.fileMtimeMs === 'number' &&
        opts.fileMtimeMs > 0
      ) {
        const truncatedMtime = Math.trunc(opts.fileMtimeMs)
        if (
          state.syncedFileInode !== opts.fileInode ||
          state.syncedFileSize !== opts.fileSize ||
          state.syncedFileMtimeMs !== truncatedMtime
        ) {
          state.syncedFileInode = opts.fileInode
          state.syncedFileSize = opts.fileSize
          state.syncedFileMtimeMs = truncatedMtime
          stateDirty = true
        }
      }

      if (appended > 0 || stateDirty) {
        this.sidecar.upsertLiveSubagentChild({
          ...freshRecord,
          state: state as unknown as Record<string, unknown>,
          updatedAt: now,
        })
      }

      this.setExternalRunning(freshRecord.dshChildSessionId, shouldRun)

      if (opts.isBootstrap === true && !shouldRun) {
        const detach = this.ownedDetachers.get(freshRecord.dshChildSessionId)
        if (detach) {
          this.ownedDetachers.delete(freshRecord.dshChildSessionId)
          try {
            await detach()
          } catch (error) {
            this.warn(
              `dsh-acp: failed to detach bootstrapped agy child session ${freshRecord.dshChildSessionId}: ${error instanceof Error ? error.message : String(error)}`,
            )
          }
        }
      }

      if (peerTargetsToWake.size > 0 && this.onPeerMessageSent) {
        for (const targetId of peerTargetsToWake) {
          this.onPeerMessageSent(targetId, freshRecord.parentDshSessionId)
        }
      }

      return {
        appended,
        turnOpen: state.turnOpen,
        running: shouldRun,
        dshChildSessionId: freshRecord.dshChildSessionId,
      }
    })
  }

  markChildTerminated(
    vendorChildId: string,
    opts: { readonly kind?: 'error' | 'aborted'; readonly message?: string } = {},
  ): Promise<{ closed: boolean; dshChildSessionId?: string } | undefined> {
    return this.enqueue(vendorChildId, async () => {
      const record = this.sidecar?.getLiveSubagentChildByVendorId?.(vendorChildId)
      if (!record) return { closed: false }
      const state: LiveSubagentChildState = {
        ...defaultChildState(),
        ...(record.state as Partial<LiveSubagentChildState>),
      }
      let closed = false
      if (state.turnOpen) {
        const session = await this.ensureLiveSession(record)
        const freshRecord = this.sidecar.getLiveSubagentChildByVendorId(vendorChildId) ?? record
        const freshState: LiveSubagentChildState = {
          ...defaultChildState(),
          ...(freshRecord.state as Partial<LiveSubagentChildState>),
        }
        if (freshState.turnOpen) {
          if (freshState.stepOpen) {
            session.append('step/end', { turn: freshState.turn, step: freshState.step })
            freshState.stepOpen = false
          }
          const reason =
            opts.kind === 'error'
              ? {
                  kind: 'error' as const,
                  error: {
                    message: boundedText(
                      opts.message || freshState.lastErrorMessage || 'Antigravity subagent stopped with error',
                      512,
                    ),
                    code: 'ACP_SUBAGENT_ERROR',
                  },
                }
              : { kind: 'aborted' as const, reason: { kind: 'parent' as const } }
          session.append('turn/end', { turn: freshState.turn, reason } as never)
          freshState.turnOpen = false
          freshState.pendingCalls = []
          freshState.lastStepErrored = false
          await this.sessions.flush(session)
          this.sidecar.upsertLiveSubagentChild({
            ...freshRecord,
            state: freshState as unknown as Record<string, unknown>,
            updatedAt: Date.now(),
          })
          closed = true
        }
      }
      this.setExternalRunning(record.dshChildSessionId, false)
      return { closed, dshChildSessionId: record.dshChildSessionId }
    })
  }

  signalWakeRunning(vendorChildId: string): void {
    const rec = this.sidecar?.getLiveSubagentChildByVendorId?.(vendorChildId)
    if (!rec) return
    this.setExternalRunning(rec.dshChildSessionId, true)
  }

  async close(): Promise<void> {
    this.disposed = true
    for (const id of [...this.runningSessions]) {
      this.setExternalRunning(id, false)
    }
    await Promise.allSettled([...this.queues.values()])
    this.queues.clear()
    for (const [id, detach] of [...this.ownedDetachers.entries()]) {
      const live = this.sessions.get(SessionId(id))
      if (live !== undefined) {
        await this.sessions.flush(live).catch((error: unknown) => {
          this.warn(
            `dsh-acp: failed to flush agy child session ${id} during close: ${error instanceof Error ? error.message : String(error)}`,
          )
        })
      }
      try {
        await detach()
      } catch (error) {
        this.warn(
          `dsh-acp: failed to detach agy child session ${id} during close: ${error instanceof Error ? error.message : String(error)}`,
        )
      }
    }
    this.ownedDetachers.clear()
  }
}
