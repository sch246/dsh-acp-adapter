/** One private customization workspace and hook endpoint per agy process. */
import { randomBytes } from 'node:crypto'
import { chmod, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  HOOK_DEADLINE_MS,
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
import type {
  AgyLifecycleHookEvent,
  AgyLifecycleHookReply,
  AgyPreToolUseInput,
  AgyPreToolUseReply,
} from './agy-hook-wire.ts'

export type AgyHookEvaluator = (input: AgyPreToolUseInput, signal: AbortSignal) => Promise<AgyPreToolUseReply>
export type AgyLifecycleHookHandler = (
  event: AgyLifecycleHookEvent,
  signal: AbortSignal,
) => Promise<AgyLifecycleHookReply> | AgyLifecycleHookReply

export interface AgyHookWorkspaceHandlers {
  readonly onPreToolUse?: AgyHookEvaluator
  readonly onHookEvent?: AgyLifecycleHookHandler
  readonly enablePreToolUse?: boolean
  readonly enableLifecycleHooks?: boolean
}

export interface AgyHookLaunch {
  readonly argv: readonly string[]
  readonly env: Record<string, string>
  close(): Promise<void>
  readonly socketPath?: string
  readonly workspaceDir?: string
}

function shellQuote(path: string): string {
  return "'" + path.replaceAll("'", "'\\''") + "'"
}

export async function openAgyHookWorkspace(
  argv: readonly string[],
  env: Record<string, string>,
  handlersOrEvaluate?: AgyHookEvaluator | AgyHookWorkspaceHandlers,
): Promise<AgyHookLaunch> {
  const handlers =
    typeof handlersOrEvaluate === 'function'
      ? { onPreToolUse: handlersOrEvaluate, onHookEvent: undefined, enablePreToolUse: true, enableLifecycleHooks: false }
      : {
          onPreToolUse: handlersOrEvaluate?.onPreToolUse,
          onHookEvent: handlersOrEvaluate?.onHookEvent,
          enablePreToolUse: handlersOrEvaluate?.enablePreToolUse ?? handlersOrEvaluate?.onPreToolUse !== undefined,
          enableLifecycleHooks:
            handlersOrEvaluate?.enableLifecycleHooks ?? handlersOrEvaluate?.onHookEvent !== undefined,
        }
  // Darwin's per-user TMPDIR can exceed its UNIX socket path limit. mkdtemp creates a private 0700 directory.
  const root = await mkdtemp('/tmp/dsh-agy-')
  const socketPath = join(root, 'policy.sock')
  const customizations = join(root, 'workspace')
  const key = randomBytes(32).toString('hex')
  const lifetime = new AbortController()
  const evaluating = new Set<Promise<unknown>>()
  const server = createServer(async (req, res) => {
    if (req.method !== 'POST' || req.url !== '/' || req.headers.authorization !== 'Bearer ' + key) {
      res.writeHead(403).end()
      return
    }
    const client = new AbortController()
    res.once('close', () => client.abort())
    let reply: unknown = HOOK_PASSTHROUGH
    let isPreTool = false
    try {
      const readSignal = AbortSignal.any([lifetime.signal, client.signal, AbortSignal.timeout(HOOK_DEADLINE_MS)])
      const input = await readHookJson(req)
      if (readSignal.aborted) return
      if (isAgyHookInput(input)) {
        isPreTool = true
        reply = HOOK_UNAVAILABLE
        const signal = AbortSignal.any([lifetime.signal, client.signal, AbortSignal.timeout(HOOK_DEADLINE_MS)])
        if (handlers.onPreToolUse !== undefined && !signal.aborted) {
          const accepted = Promise.resolve().then(() => handlers.onPreToolUse!(input, signal))
          evaluating.add(accepted)
          try {
            reply = await accepted
          } finally {
            evaluating.delete(accepted)
          }
        }
      } else if (isAgyLifecycleHookEvent(input)) {
        reply = HOOK_PASSTHROUGH
        const deadlineMs =
          input.hookEventName === HOOK_EVENT_STOP ? HOOK_STOP_DEADLINE_MS : HOOK_LIFECYCLE_DEADLINE_MS
        const signal = AbortSignal.any([lifetime.signal, client.signal, AbortSignal.timeout(deadlineMs)])
        if (handlers.onHookEvent !== undefined && !signal.aborted) {
          const accepted = Promise.resolve().then(() => handlers.onHookEvent!(input, signal))
          evaluating.add(accepted)
          try {
            reply = (await accepted) ?? HOOK_PASSTHROUGH
          } finally {
            evaluating.delete(accepted)
          }
        }
      }
    } catch {
      reply = isPreTool ? HOOK_UNAVAILABLE : HOOK_PASSTHROUGH
    }
    if (!lifetime.signal.aborted && !client.signal.aborted && !res.writableEnded) {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify(reply))
    }
  })
  // Allow Stop hook long-polling up to HOOK_STOP_DEADLINE_MS + buffer.
  server.requestTimeout = HOOK_STOP_DEADLINE_MS + 10_000
  server.headersTimeout = HOOK_DEADLINE_MS
  let closing: Promise<void> | undefined
  function close() {
    return (closing ??= (async () => {
      lifetime.abort()
      if (server.listening) {
        const stopped = new Promise<void>((resolve) => server.close(() => resolve()))
        server.closeAllConnections()
        await stopped
      }
      await Promise.allSettled(evaluating)
      await rm(root, { recursive: true, force: true })
    })())
  }
  try {
    await mkdir(join(customizations, '.agents'), { recursive: true, mode: 0o700 })
    const hookClient = fileURLToPath(new URL('./agy-hook-client.js', import.meta.url))
    const command = '/usr/bin/env ELECTRON_RUN_AS_NODE=1 ' + shellQuote(process.execPath) + ' ' + shellQuote(hookClient)
    const hooks: Record<string, unknown> = {}
    if (handlers.enablePreToolUse) {
      hooks.dshAcpAdapterPolicy = {
        enabled: true,
        PreToolUse: [{ matcher: '^run_command$', hooks: [{ type: 'command', command, timeout: 12 }] }],
      }
    }
    if (handlers.enableLifecycleHooks) {
      hooks.dshAcpAdapterBridge = {
        enabled: true,
        PostToolUse: [
          { matcher: '^(send_message|post_message|swarm_wait)$', hooks: [{ type: 'command', command, timeout: 15 }] },
        ],
        PreInvocation: [{ type: 'command', command, timeout: 15 }],
        PostInvocation: [{ type: 'command', command, timeout: 15 }],
        Stop: [{ type: 'command', command, timeout: 1860 }],
      }
    }
    await writeFile(join(customizations, '.agents', 'hooks.json'), JSON.stringify(hooks), { mode: 0o600, flag: 'wx' })
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(socketPath, () => {
        server.off('error', reject)
        resolve()
      })
    })
    await chmod(socketPath, 0o600)
    return {
      argv: [...argv, '--add-dir', customizations],
      env: { ...env, [HOOK_SOCKET_ENV]: socketPath, [HOOK_KEY_ENV]: key },
      close,
      socketPath,
      workspaceDir: customizations,
    }
  } catch (error) {
    await close()
    throw error
  }
}
