/**
 * Antigravity (`agy`) Hook-driven mid-turn steering & subagent-waiting bridge.
 *
 * Bridges AGY's official `PreInvocation`, `PostInvocation`, and `Stop` hooks to
 * DSH's `runtime.steer()` contract (`'injected' | 'promptRequired'`) and exposes
 * fine-grained main-agent execution state (`idle` | `active` | `waiting_subagents`).
 */
import { readFileSync, statSync } from 'node:fs'
import path from 'node:path'
import {
  HOOK_EVENT_POST_INVOCATION,
  HOOK_EVENT_POST_TOOL_USE,
  HOOK_EVENT_PRE_INVOCATION,
  HOOK_EVENT_STOP,
  HOOK_PASSTHROUGH,
  type AgyLifecycleHookEvent,
  type AgyLifecycleHookReply,
} from '../process/agy-hook-wire.ts'
import { resolveAgyTranscriptPath } from '../process/agy-transcript-path.ts'

/** Stay below AGY's internal MAX_FORCED_INVOCATIONS guard across consecutive Stop->continue wakes. */
export const AGY_MAX_SAFE_FORCED_CONTINUATIONS = 4
/** Short hold window for `Stop(fullyIdle === false)` when only non-subagent timers/tasks are suspected. */
export const AGY_DEFAULT_STOP_HOLD_MS = 25_000
/** Long hold window for `Stop(fullyIdle === false)` while subagents or background commands are active (below hooks.json 1860s timeout). */
export const AGY_LONG_STOP_HOLD_MS = 1_800_000
const TRANSCRIPT_POLL_MS = 400

export type AgyExecutionPhase = 'idle' | 'active' | 'waiting_subagents'

export interface AgyHookBridgeState {
  readonly phase: AgyExecutionPhase
  readonly subagentWaiting: boolean
  readonly forcedContinuations: number
}

export interface AgyHookBridgeOptions {
  readonly stopHoldMs?: number
  readonly longStopHoldMs?: number
  readonly maxForcedContinuations?: number
  readonly isPromptActive?: () => boolean
  readonly getSessionId?: () => string | undefined
  readonly getTranscriptPath?: () => string | undefined
  readonly hasBackgroundWork?: () => boolean
  readonly hasActiveSwarm?: () => boolean
  readonly onStateChange?: (state: AgyHookBridgeState) => void
  readonly onWarn?: (message: string) => void
}

interface PendingSteerEntry {
  readonly text: string
  readonly onDispatch?: (() => void) | undefined
  readonly resolve: (outcome: 'injected' | 'promptRequired') => void
}

interface ActiveStopWaiter {
  readonly wakeForSteer: () => void
  readonly releaseForBackground: () => void
  readonly upgradeToLongHold: () => void
}

function readTranscriptStamp(filePath: string | undefined): string | undefined {
  if (!filePath) return undefined
  try {
    const st = statSync(filePath)
    return `${st.ino}:${st.size}:${st.mtimeMs}`
  } catch {
    return undefined
  }
}

function fileExists(filePath: string): boolean {
  try {
    statSync(filePath)
    return true
  } catch {
    return false
  }
}

/**
 * Return true when an Antigravity conversation currently owns a native `/swarm`
 * with at least one non-killed worker (or a freshly created swarm whose
 * `members.json` has not been flushed yet).
 */
export function hasActiveAgySwarm(conversationId: string | undefined, brainRoot?: string): boolean {
  if (typeof conversationId !== 'string') return false
  const transcriptPath = resolveAgyTranscriptPath(conversationId, brainRoot)
  if (transcriptPath === undefined) return false
  // transcriptPath = <brainRoot>/<uuid>/.system_generated/logs/transcript.jsonl
  const swarmDir = path.resolve(path.dirname(transcriptPath), '..', 'swarm')
  const membersPath = path.join(swarmDir, 'members.json')
  try {
    const raw = JSON.parse(readFileSync(membersPath, 'utf8')) as unknown
    if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
      return fileExists(path.join(swarmDir, 'swarm.json'))
    }
    const members = (raw as { readonly members?: unknown }).members
    if (typeof members !== 'object' || members === null || Array.isArray(members)) {
      return fileExists(path.join(swarmDir, 'swarm.json'))
    }
    for (const [name, entry] of Object.entries(members as Record<string, unknown>)) {
      if (name === 'coordinator') continue
      if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) continue
      const record = entry as Record<string, unknown>
      if (record.role === 'coordinator') continue
      const killed = record.killed === true || record.phase === 'KILLED' || record.desired_state === 'KILLED'
      if (!killed) return true
    }
    return false
  } catch {
    // If members.json is missing or mid-write while swarm.json already exists,
    // treat the swarm as active so Stop never deadlocks on board wakeups.
    return fileExists(path.join(swarmDir, 'swarm.json'))
  }
}

export class AgyHookBridge {
  private phase: AgyExecutionPhase = 'idle'
  private forcedContinuations = 0
  /** Currently queued steer requests waiting for the next PreInvocation or Stop hook. */
  private readonly pendingSteers: PendingSteerEntry[] = []
  /** Active Stop(fullyIdle === false) long-poll waiter, if any. */
  private activeStopWaiter: ActiveStopWaiter | undefined
  /** Active child subagent conversation IDs observed sharing this process's hook socket. */
  private readonly activeChildSessions = new Set<string>()
  /** Child sessions that parked via `swarm_wait` and must not upgrade coordinator Stop holds. */
  private readonly swarmParkedChildSessions = new Set<string>()
  closed = false

  private readonly stopHoldMs: number
  private readonly longStopHoldMs: number
  private readonly maxForcedContinuations: number
  private readonly isPromptActive: () => boolean
  private readonly getSessionId: () => string | undefined
  private readonly getTranscriptPath: () => string | undefined
  private readonly hasBackgroundWork: () => boolean
  private readonly hasActiveSwarm: () => boolean
  private readonly onStateChange: ((state: AgyHookBridgeState) => void) | undefined
  private readonly onWarn: ((message: string) => void) | undefined

  constructor(options: AgyHookBridgeOptions = {}) {
    this.stopHoldMs = options.stopHoldMs ?? AGY_DEFAULT_STOP_HOLD_MS
    this.longStopHoldMs = options.longStopHoldMs ?? Math.max(this.stopHoldMs, AGY_LONG_STOP_HOLD_MS)
    this.maxForcedContinuations = options.maxForcedContinuations ?? AGY_MAX_SAFE_FORCED_CONTINUATIONS
    this.isPromptActive = options.isPromptActive ?? (() => true)
    this.getSessionId = options.getSessionId ?? (() => undefined)
    this.getTranscriptPath = options.getTranscriptPath ?? (() => undefined)
    this.hasBackgroundWork = options.hasBackgroundWork ?? (() => false)
    this.hasActiveSwarm = options.hasActiveSwarm ?? (() => false)
    this.onStateChange = options.onStateChange
    this.onWarn = options.onWarn
  }

  get executionPhase(): AgyExecutionPhase {
    return this.phase
  }

  get isWaitingSubagents(): boolean {
    return this.phase === 'waiting_subagents'
  }

  get canContinueFromStop(): boolean {
    return this.forcedContinuations < this.maxForcedContinuations
  }

  private setPhase(nextPhase: AgyExecutionPhase): void {
    if (this.phase === nextPhase) return
    this.phase = nextPhase
    try {
      this.onStateChange?.({
        phase: this.phase,
        subagentWaiting: this.phase === 'waiting_subagents',
        forcedContinuations: this.forcedContinuations,
      })
    } catch (error) {
      this.onWarn?.(
        `AGY hook bridge state listener failed for phase "${this.phase}": ${error instanceof Error ? error.message : String(error)}`,
      )
    }
  }

  /**
   * Queue a mid-turn steer message and wait until AGY's `PreInvocation` or `Stop`
   * hook actually consumes it. Strictly honors the `'injected' | 'promptRequired'`
   * contract: `onDispatch()` is ONLY called at the exact hook handoff boundary.
   */
  enqueueSteer(
    text: string,
    onDispatch?: () => void,
    signal?: AbortSignal,
  ): Promise<'injected' | 'promptRequired'> {
    if (this.closed || !this.isPromptActive() || signal?.aborted === true) {
      return Promise.resolve('promptRequired')
    }
    return new Promise((resolve) => {
      let settled = false
      const entry: PendingSteerEntry = {
        text,
        onDispatch,
        resolve: (outcome) => {
          if (settled) return
          settled = true
          signal?.removeEventListener('abort', onAbort)
          const idx = this.pendingSteers.indexOf(entry)
          if (idx >= 0) this.pendingSteers.splice(idx, 1)
          resolve(outcome)
        },
      }
      const onAbort = () => {
        entry.resolve('promptRequired')
      }
      signal?.addEventListener('abort', onAbort, { once: true })
      this.pendingSteers.push(entry)

      // If AGY is currently parked inside `Stop(fullyIdle === false)`, wake it immediately!
      if (this.activeStopWaiter !== undefined) {
        this.activeStopWaiter.wakeForSteer()
      }
    })
  }

  /** Drain all queued steer entries into one combined message and invoke their dispatch hooks. */
  private consumePendingSteers(): { text: string; confirmAll: () => void } | undefined {
    if (this.pendingSteers.length === 0) return undefined
    const batch = this.pendingSteers.splice(0, this.pendingSteers.length)
    const texts: string[] = []
    for (const entry of batch) {
      try {
        entry.onDispatch?.()
      } catch (error) {
        // If projection handoff throws before sending to AGY, abort this entry safely.
        this.onWarn?.(
          `AGY hook steer dispatch callback failed; falling back to promptRequired: ${error instanceof Error ? error.message : String(error)}`,
        )
        entry.resolve('promptRequired')
        continue
      }
      texts.push(entry.text)
    }
    if (texts.length === 0) return undefined
    return {
      text: texts.join('\n\n---\n\n'),
      confirmAll: () => {
        for (const entry of batch) entry.resolve('injected')
      },
    }
  }

  /** Signal that a background task or subagent completed / progressed while waiting in Stop. */
  notifyBackgroundActivity(): void {
    if (this.activeStopWaiter !== undefined) {
      this.activeStopWaiter.releaseForBackground()
    }
  }

  /** Called by runtime when a prompt turn starts. */
  onPromptStarted(): void {
    this.forcedContinuations = 0
    this.activeChildSessions.clear()
    this.swarmParkedChildSessions.clear()
    this.setPhase('active')
  }

  /** Called by runtime when a prompt turn ends or cancels. */
  onPromptEnded(): void {
    this.activeStopWaiter?.releaseForBackground()
    this.rejectPendingSteersAsPromptRequired()
    this.activeChildSessions.clear()
    this.swarmParkedChildSessions.clear()
    this.forcedContinuations = 0
    this.setPhase('idle')
  }

  private rejectPendingSteersAsPromptRequired(): void {
    const pending = this.pendingSteers.splice(0, this.pendingSteers.length)
    for (const entry of pending) {
      entry.resolve('promptRequired')
    }
  }

  /** Handle one incoming AGY lifecycle hook event from the Unix Socket bridge. */
  async handleHookEvent(event: AgyLifecycleHookEvent, signal?: AbortSignal): Promise<AgyLifecycleHookReply> {
    if (this.closed || signal?.aborted === true) return HOOK_PASSTHROUGH
    const expectedSessionId = this.getSessionId()
    // Child subagent conversations share `--add-dir` hooks: never inject into them,
    // but track their lifecycle so we hold main Stop while they run and release
    // main Stop in <1ms the instant a child finishes or messages parent.
    if (expectedSessionId !== undefined && event.sessionId !== expectedSessionId) {
      if (event.hookEventName === HOOK_EVENT_STOP && event.fullyIdle === true) {
        this.activeChildSessions.delete(event.sessionId)
        this.swarmParkedChildSessions.delete(event.sessionId)
        this.notifyBackgroundActivity()
      } else if (
        event.hookEventName === HOOK_EVENT_POST_TOOL_USE &&
        (event.toolName === 'send_message' || event.toolName === 'post_message')
      ) {
        this.notifyBackgroundActivity()
      } else if (event.hookEventName === HOOK_EVENT_POST_TOOL_USE && event.toolName === 'swarm_wait') {
        this.activeChildSessions.delete(event.sessionId)
        this.swarmParkedChildSessions.add(event.sessionId)
        this.notifyBackgroundActivity()
      } else if (
        event.hookEventName === HOOK_EVENT_PRE_INVOCATION ||
        event.hookEventName === HOOK_EVENT_POST_INVOCATION
      ) {
        this.swarmParkedChildSessions.delete(event.sessionId)
        if (this.hasActiveSwarm()) {
          // Never upgrade coordinator Stop into a 30-minute hold while a native `/swarm`
          // is active; release any existing Stop waiter so AGY can park the coordinator
          // and deliver worker board mentions.
          this.notifyBackgroundActivity()
        } else {
          this.activeChildSessions.add(event.sessionId)
          this.activeStopWaiter?.upgradeToLongHold()
        }
      } else if (event.hookEventName === HOOK_EVENT_STOP && event.fullyIdle === false) {
        if (this.hasActiveSwarm() || this.swarmParkedChildSessions.has(event.sessionId)) {
          this.activeChildSessions.delete(event.sessionId)
          this.notifyBackgroundActivity()
        } else {
          this.activeChildSessions.add(event.sessionId)
          this.activeStopWaiter?.upgradeToLongHold()
        }
      }
      return HOOK_PASSTHROUGH
    }
    if (event.hookEventName === HOOK_EVENT_POST_TOOL_USE) {
      if (event.toolName === 'post_message' || event.toolName === 'swarm_wait') {
        this.notifyBackgroundActivity()
      }
      return HOOK_PASSTHROUGH
    }

    if (event.hookEventName === HOOK_EVENT_PRE_INVOCATION) {
      this.setPhase('active')
      if (event.continuationActive === false) {
        this.forcedContinuations = 0
      }
      if (!this.isPromptActive()) return HOOK_PASSTHROUGH
      const consumed = this.consumePendingSteers()
      if (consumed === undefined) return HOOK_PASSTHROUGH
      consumed.confirmAll()
      // Inject via `systemMessage` so AGY does NOT echo a redundant `user_message_chunk` to ACP.
      return {
        injectSteps: [
          {
            systemMessage: {
              systemMessage: consumed.text,
            },
          },
        ],
      }
    }

    if (event.hookEventName === HOOK_EVENT_POST_INVOCATION) {
      if (this.isPromptActive()) this.setPhase('active')
      return HOOK_PASSTHROUGH
    }

    if (event.hookEventName === HOOK_EVENT_STOP) {
      if (!this.isPromptActive()) {
        this.setPhase('idle')
        return HOOK_PASSTHROUGH
      }

      // If user already queued a mid-turn steer while the model was finishing this step,
      // consume it right here in Stop (both fullyIdle=true and fullyIdle=false) as long as
      // we are safely below MAX_FORCED_INVOCATIONS.
      if (this.pendingSteers.length > 0) {
        if (!this.canContinueFromStop) {
          this.onWarn?.(
            `AGY forced continuation limit (${this.maxForcedContinuations}) reached; falling back to promptRequired.`,
          )
          this.rejectPendingSteersAsPromptRequired()
          this.setPhase(event.fullyIdle === false ? 'waiting_subagents' : 'idle')
          return HOOK_PASSTHROUGH
        }
        const consumed = this.consumePendingSteers()
        if (consumed !== undefined) {
          this.forcedContinuations += 1
          this.setPhase('active')
          consumed.confirmAll()
          return {
            decision: 'continue',
            reason: consumed.text,
          }
        }
      }

      if (event.fullyIdle === false) {
        // Main agent has stopped calling tools while background tasks/subagents are still running.
        this.setPhase('waiting_subagents')
        // Native AGY `/swarm` coordinators must exit `Stop` immediately so AGY transitions
        // `members.json` `wake_mode` from `"working"` back to parked (`"mentions"` / `"all"`).
        // Holding `Stop` here blocks AGY from delivering worker `@coordinator` board messages,
        // causing a 30-minute bidirectional deadlock until `longStopHoldMs` expires.
        if (!this.canContinueFromStop || this.stopHoldMs <= 0 || this.hasActiveSwarm()) {
          return HOOK_PASSTHROUGH
        }
        const outcome = await this.waitInSubagentStop(signal)
        if (outcome === 'steer' && this.isPromptActive() && !this.closed && !signal?.aborted) {
          const consumed = this.consumePendingSteers()
          if (consumed !== undefined) {
            this.forcedContinuations += 1
            this.setPhase('active')
            consumed.confirmAll()
            return {
              decision: 'continue',
              reason: consumed.text,
            }
          }
        }
        return HOOK_PASSTHROUGH
      }

      // fullyIdle === true and no pending steer: main agent turn is finishing.
      this.setPhase('idle')
      return HOOK_PASSTHROUGH
    }

    return HOOK_PASSTHROUGH
  }

  /**
   * Cancellable dual-path wait inside `Stop(fullyIdle === false)`:
   *  - Path A: user sends a mid-turn `steer()` -> wake in <1ms and return `'steer'`.
   *  - Path B: background task / subagent completes or transcript advances or safety timeout -> return `'release'`.
   */
  private waitInSubagentStop(signal?: AbortSignal): Promise<'steer' | 'release'> {
    if (this.pendingSteers.length > 0) return Promise.resolve('steer')
    if (this.closed || signal?.aborted === true || this.hasActiveSwarm()) return Promise.resolve('release')

    const transcriptPath = this.getTranscriptPath()
    const initialStamp = readTranscriptStamp(transcriptPath)
    const startedAt = Date.now()
    let currentHoldMs =
      this.activeChildSessions.size > 0 || this.hasBackgroundWork() ? this.longStopHoldMs : this.stopHoldMs

    return new Promise((resolve) => {
      let settled = false
      let holdTimer: ReturnType<typeof setTimeout> | undefined
      let pollTimer: ReturnType<typeof setInterval> | undefined

      const finish = (outcome: 'steer' | 'release') => {
        if (settled) return
        settled = true
        if (holdTimer !== undefined) clearTimeout(holdTimer)
        if (pollTimer !== undefined) clearInterval(pollTimer)
        signal?.removeEventListener('abort', onAbort)
        if (this.activeStopWaiter === waiter) this.activeStopWaiter = undefined
        resolve(outcome)
      }

      const armHoldTimer = (durationMs: number) => {
        if (holdTimer !== undefined) clearTimeout(holdTimer)
        const remaining = Math.max(0, durationMs - (Date.now() - startedAt))
        holdTimer = setTimeout(() => finish('release'), remaining)
      }

      const onAbort = () => finish('release')
      const waiter: ActiveStopWaiter = {
        wakeForSteer: () => finish('steer'),
        releaseForBackground: () => finish('release'),
        upgradeToLongHold: () => {
          if (settled) return
          if (this.hasActiveSwarm()) {
            finish('release')
            return
          }
          if (currentHoldMs >= this.longStopHoldMs) return
          currentHoldMs = this.longStopHoldMs
          armHoldTimer(currentHoldMs)
        },
      }
      this.activeStopWaiter = waiter
      signal?.addEventListener('abort', onAbort, { once: true })

      armHoldTimer(currentHoldMs)

      if (transcriptPath !== undefined) {
        pollTimer = setInterval(() => {
          const currentStamp = readTranscriptStamp(transcriptPath)
          if (currentStamp !== undefined && initialStamp !== undefined && currentStamp !== initialStamp) {
            finish('release')
          }
        }, TRANSCRIPT_POLL_MS)
        pollTimer.unref?.()
      }
    })
  }

  close(): void {
    this.closed = true
    this.activeStopWaiter?.releaseForBackground()
    this.rejectPendingSteersAsPromptRequired()
    this.setPhase('idle')
  }
}
