/** Google Antigravity hook command client. Forward only structured metadata, never the user's prompt or transcript. */
import { request } from 'node:http'
import {
  HOOK_DEADLINE_MS,
  HOOK_EVENT_POST_INVOCATION,
  HOOK_EVENT_POST_TOOL_USE,
  HOOK_EVENT_PRE_INVOCATION,
  HOOK_EVENT_PRE_TOOL_USE,
  HOOK_EVENT_STOP,
  HOOK_KEY_ENV,
  HOOK_LIFECYCLE_DEADLINE_MS,
  HOOK_PASSTHROUGH,
  HOOK_SOCKET_ENV,
  HOOK_STOP_DEADLINE_MS,
  HOOK_UNAVAILABLE,
  isAgyHookInput,
  isAgyLifecycleHookEvent,
  readHookJson,
} from './agy-hook-wire.ts'
import type { AgyLifecycleHookEventName } from './agy-hook-wire.ts'

function sendHookRequest(socketPath: string, key: string, payload: unknown, deadlineMs: number): Promise<unknown> {
  return new Promise<unknown>((resolve, reject) => {
    const req = request(
      {
        socketPath,
        method: 'POST',
        path: '/',
        headers: {
          authorization: 'Bearer ' + key,
          'content-type': 'application/json',
        },
        signal: AbortSignal.timeout(deadlineMs),
      },
      (res) => {
        if (res.statusCode !== 200) {
          res.resume()
          resolve(null)
          return
        }
        readHookJson(res).then(resolve, reject)
      },
    )
    req.once('error', reject)
    req.end(JSON.stringify(payload))
  })
}

function sanitizeLifecycleReply(eventName: AgyLifecycleHookEventName, reply: unknown): Record<string, unknown> {
  if (typeof reply !== 'object' || reply === null) return HOOK_PASSTHROUGH
  const record = reply as Record<string, unknown>
  if (eventName === HOOK_EVENT_PRE_INVOCATION) {
    if (Array.isArray(record.injectSteps) && record.injectSteps.length > 0) {
      return { injectSteps: record.injectSteps }
    }
    return HOOK_PASSTHROUGH
  }
  if (eventName === HOOK_EVENT_STOP) {
    if (record.decision === 'continue' && typeof record.reason === 'string' && record.reason.length > 0) {
      return { decision: 'continue', reason: record.reason }
    }
    return HOOK_PASSTHROUGH
  }
  return HOOK_PASSTHROUGH
}

async function handleHook(): Promise<unknown> {
  const socketPath = process.env[HOOK_SOCKET_ENV]
  const key = process.env[HOOK_KEY_ENV]
  const input = (await readHookJson(process.stdin)) as {
    hookEventName?: unknown
    conversationId?: unknown
    cwd?: unknown
    toolCall?: { name?: unknown; args?: unknown }
    invocationNum?: unknown
    executionNum?: unknown
    fullyIdle?: unknown
    terminationReason?: unknown
    continuationActive?: unknown
  } | null
  const eventName = typeof input?.hookEventName === 'string' ? input.hookEventName : ''
  const fallback = eventName === HOOK_EVENT_PRE_TOOL_USE ? HOOK_UNAVAILABLE : HOOK_PASSTHROUGH
  if (!socketPath || !key) return fallback

  if (eventName === HOOK_EVENT_PRE_TOOL_USE) {
    const facts = {
      hookEventName: HOOK_EVENT_PRE_TOOL_USE,
      sessionId: input?.conversationId,
      cwd: input?.cwd,
      toolName: input?.toolCall?.name,
      args: input?.toolCall?.args,
    }
    if (!isAgyHookInput(facts)) return HOOK_UNAVAILABLE
    const reply = await sendHookRequest(socketPath, key, facts, HOOK_DEADLINE_MS)
    if (typeof reply === 'object' && reply !== null && 'decision' in reply) {
      if (reply.decision === 'deny' && 'reason' in reply && typeof reply.reason === 'string') {
        return { decision: 'deny', reason: reply.reason }
      }
      // Google's "allow" delegates to the next hook or its normal policy. It is distinct from "auto_approve".
      if (reply.decision === 'delegate') return { decision: 'allow' }
    }
    return HOOK_UNAVAILABLE
  }

  if (
    eventName === HOOK_EVENT_POST_TOOL_USE ||
    eventName === HOOK_EVENT_PRE_INVOCATION ||
    eventName === HOOK_EVENT_POST_INVOCATION ||
    eventName === HOOK_EVENT_STOP
  ) {
    const event = {
      hookEventName: eventName,
      sessionId: input?.conversationId,
      ...(typeof input?.cwd === 'string' && input.cwd.length > 0 ? { cwd: input.cwd } : {}),
      ...(typeof input?.toolCall?.name === 'string' && input.toolCall.name.length > 0
        ? { toolName: input.toolCall.name }
        : {}),
      ...(typeof input?.invocationNum === 'number' ? { invocationNum: input.invocationNum } : {}),
      ...(typeof input?.executionNum === 'number' ? { executionNum: input.executionNum } : {}),
      ...(typeof input?.fullyIdle === 'boolean' ? { fullyIdle: input.fullyIdle } : {}),
      ...(typeof input?.terminationReason === 'string' ? { terminationReason: input.terminationReason } : {}),
      ...(typeof input?.continuationActive === 'boolean' ? { continuationActive: input.continuationActive } : {}),
    }
    if (!isAgyLifecycleHookEvent(event)) return HOOK_PASSTHROUGH
    const deadlineMs = eventName === HOOK_EVENT_STOP ? HOOK_STOP_DEADLINE_MS : HOOK_LIFECYCLE_DEADLINE_MS
    const reply = await sendHookRequest(socketPath, key, event, deadlineMs)
    return sanitizeLifecycleReply(eventName, reply)
  }

  return HOOK_PASSTHROUGH
}

const result = await handleHook().catch(() => HOOK_PASSTHROUGH)
process.stdout.write(JSON.stringify(result) + '\n')
