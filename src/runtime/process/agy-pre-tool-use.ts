/**
 * Antigravity CLI hook launch preparation.
 *
 * - PreToolUse permission gating keeps the strict darwin arm64 verified-binary gate.
 * - Lifecycle hooks (PreInvocation / PostInvocation / Stop) are enabled on Linux & macOS
 *   for native `agy acp` launches via `--add-dir <private-workspace>` + Unix Socket bridge.
 */
import { createHash } from 'node:crypto'
import { open, realpath } from 'node:fs/promises'
import { basename, isAbsolute, resolve } from 'node:path'
import { openAgyHookWorkspace } from './agy-hook-workspace.ts'
import type { AgyHookLaunch, AgyLifecycleHookHandler } from './agy-hook-workspace.ts'
import type { AgyPreToolUseInput, AgyPreToolUseReply } from './agy-hook-wire.ts'

export type {
  AgyLifecycleHookEvent,
  AgyLifecycleHookReply,
  AgyPreToolUseInput,
  AgyPreToolUseReply,
} from './agy-hook-wire.ts'

const VERIFIED_BINARY_SHA256 = 'ef265356c3e5d3c6c241509cf71187bae086ac935ef5c5c037dadf62d5876835'
const VERIFIED_BINARY_BYTES = 226_575_952

export function isAgyPreToolUseCandidate(argv: readonly string[]): boolean {
  return (
    process.platform === 'darwin' &&
    process.arch === 'arm64' &&
    basename(argv[0] ?? '') === 'agy' &&
    argv[1] === 'acp' &&
    (argv.length === 2 || (argv.length === 3 && argv[2] === '--stdio'))
  )
}

export function isAgyLifecycleHookCandidate(argv: readonly string[]): boolean {
  if (process.platform !== 'linux' && process.platform !== 'darwin') return false
  const bin = basename(argv[0] ?? '')
  if (bin !== 'agy') return false
  return argv[1] === 'acp'
}

async function resolveAgyBinaryPath(
  command: string,
  cwd: string,
  env: Record<string, string>,
  resolveExecutable: (command: string, env: Record<string, string>) => Promise<string>,
): Promise<string | undefined> {
  const candidate = command.includes('/') ? resolve(cwd, command) : await resolveExecutable(command, env)
  if (!isAbsolute(candidate)) return undefined
  return await realpath(candidate)
}

async function isVerifiedPreToolBinary(path: string): Promise<boolean> {
  const file = await open(path, 'r')
  try {
    const stat = await file.stat()
    if (!stat.isFile() || stat.size !== VERIFIED_BINARY_BYTES) return false
    const hash = createHash('sha256')
    for await (const chunk of file.createReadStream({ autoClose: false })) hash.update(chunk)
    return hash.digest('hex') === VERIFIED_BINARY_SHA256
  } finally {
    await file.close()
  }
}

export interface PrepareAgyHookLaunchOptions {
  readonly argv: readonly string[]
  readonly env: Record<string, string>
  readonly cwd: string
  readonly resolveExecutable: (command: string, env: Record<string, string>) => Promise<string>
  readonly onPreToolUse?: (input: AgyPreToolUseInput, signal: AbortSignal) => Promise<AgyPreToolUseReply>
  readonly onHookEvent?: AgyLifecycleHookHandler
}

export async function prepareAgyHookLaunch(options: PrepareAgyHookLaunchOptions): Promise<AgyHookLaunch | undefined> {
  const { argv, env, cwd } = options
  const command = argv[0]
  if (!command) return undefined
  const wantPreTool = options.onPreToolUse !== undefined && isAgyPreToolUseCandidate(argv)
  const wantLifecycle = options.onHookEvent !== undefined && isAgyLifecycleHookCandidate(argv)
  if (!wantPreTool && !wantLifecycle) return undefined
  let resolvedPath: string | undefined
  let enablePreToolUse = false
  try {
    resolvedPath = await resolveAgyBinaryPath(command, cwd, env, options.resolveExecutable)
    if (!resolvedPath) return undefined
    if (wantPreTool) {
      enablePreToolUse = await isVerifiedPreToolBinary(resolvedPath)
    }
  } catch {
    // Discovery, wrappers and unverified builds keep their ordinary native ACP launch.
    return undefined
  }
  if (!enablePreToolUse && !wantLifecycle) return undefined
  return openAgyHookWorkspace([resolvedPath, ...argv.slice(1)], env, {
    ...(enablePreToolUse && options.onPreToolUse !== undefined ? { onPreToolUse: options.onPreToolUse } : {}),
    ...(wantLifecycle && options.onHookEvent !== undefined ? { onHookEvent: options.onHookEvent } : {}),
    enablePreToolUse,
    enableLifecycleHooks: wantLifecycle,
  })
}

export async function prepareAgyPreToolUseLaunch(
  options: PrepareAgyHookLaunchOptions,
): Promise<AgyHookLaunch | undefined> {
  return prepareAgyHookLaunch(options)
}
