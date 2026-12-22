/** Private exchange between the Google hook client and its owning ACP connection. */
import type { Readable } from 'node:stream'

export const HOOK_EVENT_PRE_TOOL_USE = 'PreToolUse' as const
export const HOOK_EVENT_POST_TOOL_USE = 'PostToolUse' as const
export const HOOK_EVENT_PRE_INVOCATION = 'PreInvocation' as const
export const HOOK_EVENT_POST_INVOCATION = 'PostInvocation' as const
export const HOOK_EVENT_STOP = 'Stop' as const

export type AgyLifecycleHookEventName =
  | typeof HOOK_EVENT_POST_TOOL_USE
  | typeof HOOK_EVENT_PRE_INVOCATION
  | typeof HOOK_EVENT_POST_INVOCATION
  | typeof HOOK_EVENT_STOP

export const LIFECYCLE_HOOK_EVENTS: ReadonlySet<string> = new Set([
  HOOK_EVENT_POST_TOOL_USE,
  HOOK_EVENT_PRE_INVOCATION,
  HOOK_EVENT_POST_INVOCATION,
  HOOK_EVENT_STOP,
])

export interface AgyPreToolUseInput {
  readonly hookEventName?: typeof HOOK_EVENT_PRE_TOOL_USE
  readonly sessionId: string
  readonly cwd: string
  readonly toolName: string
  readonly args: Readonly<Record<string, unknown>>
}

export interface AgyLifecycleHookEvent {
  readonly hookEventName: AgyLifecycleHookEventName
  readonly sessionId: string
  readonly cwd?: string
  readonly toolName?: string
  readonly fullyIdle?: boolean
  readonly continuationActive?: boolean
  readonly invocationNum?: number
  readonly executionNum?: number
  readonly [key: string]: unknown
}

export type AgyPreToolUseReply = { decision: 'delegate' } | { decision: 'deny'; reason: string }

export type AgyLifecycleHookReply =
  | Record<string, never>
  | { decision: 'continue'; reason: string }
  | {
      injectSteps: ReadonlyArray<{
        systemMessage: {
          systemMessage: string
        }
      }>
    }

export function isAgyHookInput(value: unknown): value is AgyPreToolUseInput {
  if (typeof value !== 'object' || value === null) return false
  const input = value as Partial<AgyPreToolUseInput> & { hookEventName?: unknown }
  if (input.hookEventName !== undefined && input.hookEventName !== HOOK_EVENT_PRE_TOOL_USE) return false
  return (
    typeof input.sessionId === 'string' &&
    input.sessionId.length > 0 &&
    typeof input.cwd === 'string' &&
    input.cwd.length > 0 &&
    input.toolName === 'run_command' &&
    typeof input.args === 'object' &&
    input.args !== null &&
    !Array.isArray(input.args)
  )
}

export function isAgyLifecycleHookEvent(value: unknown): value is AgyLifecycleHookEvent {
  if (typeof value !== 'object' || value === null) return false
  const input = value as { hookEventName?: unknown; sessionId?: unknown }
  return (
    typeof input.hookEventName === 'string' &&
    LIFECYCLE_HOOK_EVENTS.has(input.hookEventName) &&
    typeof input.sessionId === 'string' &&
    input.sessionId.length > 0
  )
}

// A lost PreToolUse response might already be a denial. An approval prompt could honor an earlier grant.
export const HOOK_UNAVAILABLE = { decision: 'deny', reason: 'The tool policy could not be verified.' } as const
// Lifecycle hooks (PreInvocation/PostInvocation/Stop) fail open so they never wedge AGY.
export const HOOK_PASSTHROUGH: Readonly<Record<string, never>> = {}
export const HOOK_DEADLINE_MS = 8_000
export const HOOK_LIFECYCLE_DEADLINE_MS = 12_000
export const HOOK_STOP_DEADLINE_MS = 1_860_000
export const HOOK_SOCKET_ENV = 'DSH_ACP_AGY_HOOK_SOCKET'
export const HOOK_KEY_ENV = 'DSH_ACP_AGY_HOOK_KEY'

export async function readHookJson(stream: Readable, maxBytes = 512 * 1024): Promise<unknown> {
  const chunks: Buffer[] = []
  let bytes = 0
  for await (const chunk of stream) {
    const buffer: Buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
    bytes += buffer.length
    if (bytes > maxBytes) throw new Error('ACP_AGY_HOOK_INPUT_TOO_LARGE')
    chunks.push(buffer)
  }
  const text = Buffer.concat(chunks).toString('utf8').trim()
  if (!text) return {}
  return JSON.parse(text) as unknown
}
