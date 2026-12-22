import { mkdtemp, rm } from 'node:fs/promises'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { Readable } from 'node:stream'
import type { AcpAgentConfig } from '../../contract/agent-config.ts'
import type { SubprocessSeam } from '../../runtime/process/subprocess.ts'
import { readHookJson } from '../../runtime/process/agy-hook-wire.ts'
import { stopSubprocess } from '../../runtime/process/cleanup.ts'
import { agyFields, agyUsageCliFields, type AccountFields } from './fields.ts'

const MAX_USAGE_OUTPUT_BYTES = 512 * 1024
const MAX_USAGE_STDERR_BYTES = 64 * 1024
const AUTH_ERROR_RE =
  /authentication required|not logged in|not signed in|auth_required|unauthorized|invalid_grant|sign in|login required/i

async function collectText(stream: Readable | null | undefined, maxBytes: number): Promise<string> {
  if (!stream) return ''
  stream.setEncoding('utf8')
  let bytes = 0
  let out = ''
  for await (const chunk of stream) {
    const text = String(chunk)
    bytes += Buffer.byteLength(text)
    if (bytes > maxBytes) throw new Error('Account query output exceeded limit')
    out += text
  }
  return out
}

function parseUsageJson(stdout: string): unknown {
  const trimmed = stdout.trim()
  if (!trimmed) return null
  try {
    return JSON.parse(trimmed) as unknown
  } catch {
    const lines = trimmed.split(/\r?\n/).reverse()
    for (const line of lines) {
      const candidate = line.trim()
      if (!candidate.startsWith('{')) continue
      try {
        return JSON.parse(candidate) as unknown
      } catch {
        // continue
      }
    }
    return null
  }
}

/** Cross-platform official `agy usage --json` query (used on Linux and when PTY sandbox is unavailable). */
export async function readAntigravityUsageCli(
  seam: SubprocessSeam,
  profile: AcpAgentConfig,
  signal: AbortSignal,
): Promise<AccountFields> {
  const executable = await seam.resolveExecutable(profile.command, profile.env, signal)
  const handle = seam.spawn({
    argv: [executable, 'usage', '--json'],
    env: { ...profile.env, BROWSER: '/usr/bin/false' },
    cwd: tmpdir(),
    graceMs: 300,
    signal,
  })
  const done = handle.done.catch(() => null)
  const { stdin, stdout, stderr } = handle
  const stopped = Promise.withResolvers<null>()
  const interrupt = () => {
    stopped.resolve(null)
    stdout?.destroy()
    stderr?.destroy()
  }
  try {
    if (!stdout) throw new Error('Account query stdout unavailable')
    stdin?.on('error', () => {})
    stdin?.end()
    signal.addEventListener('abort', interrupt, { once: true })
    signal.throwIfAborted()
    const [out, err, exit] = await Promise.all([
      collectText(stdout, MAX_USAGE_OUTPUT_BYTES).catch(() => ''),
      collectText(stderr, MAX_USAGE_STDERR_BYTES).catch(() => ''),
      Promise.race([done, stopped.promise]),
    ])
    signal.throwIfAborted()
    if (AUTH_ERROR_RE.test(err) || AUTH_ERROR_RE.test(out))
      return { signInRequired: true, plan: null, credits: null, windows: [] }
    const parsed = parseUsageJson(out)
    if (!parsed) {
      if (exit?.exitCode !== 0) throw new Error('Antigravity usage CLI unavailable')
      return { plan: null, credits: null, windows: [] }
    }
    return agyUsageCliFields(parsed)
  } finally {
    signal.removeEventListener('abort', interrupt)
    await stopSubprocess(handle, { eofGraceMs: 100, exitWaitMs: 1200 })
  }
}

// agy normally opens the system browser if its saved login expires. Keep local keychain
// access, but prevent this private terminal and its children from launching GUI sign-in on macOS.
export const MACOS_ACCOUNT_SANDBOX = `(version 1)
(allow default)
(deny process-exec (literal "/usr/bin/open") (literal "/usr/bin/osascript"))
(deny mach-lookup (global-name "com.apple.coreservices.launchservicesd")
                  (global-name "com.apple.lsd.open") (global-name "com.apple.appleeventsd"))`

/**
 * Google emits its status over a per-process callback. Receive it inside a private
 * socket directory so the raw payload (which includes email and session IDs) never hits disk.
 * No input is written to the terminal, including when the CLI asks for authentication.
 */
export async function readAntigravityAccount(
  seam: SubprocessSeam,
  profile: AcpAgentConfig,
  signal: AbortSignal,
  platform: string = process.platform,
): Promise<AccountFields> {
  if (platform !== 'darwin' || !seam.spawnTerminal) return await readAntigravityUsageCli(seam, profile, signal)
  const root = await mkdtemp('/tmp/dsh-acp-account-')
  const socket = join(root, 'status.sock')
  let latest: AccountFields = { plan: null, credits: null, windows: [] }
  const ready = Promise.withResolvers<void>()
  const server = createServer(async (req, res) => {
    if (req.method !== 'POST' || req.url !== '/') {
      res.writeHead(404).end()
      return
    }
    try {
      const fields = agyFields(await readHookJson(req))
      // Fields arrive at different initialization stages, within this one live login.
      latest = {
        ...fields,
        plan: fields.plan ?? latest.plan,
        windows: fields.windows.length ? fields.windows : latest.windows,
      }
      res.end()
      if (latest.plan && latest.windows.length) ready.resolve()
    } catch {
      res.writeHead(400).end()
    }
  })
  let terminal: Awaited<ReturnType<NonNullable<SubprocessSeam['spawnTerminal']>>> | undefined
  const finished = () => ready.resolve()
  try {
    signal.throwIfAborted()
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(socket, resolve)
    })
    // mkdtemp under the literal /tmp prefix produces a shell-safe socket name.
    const command =
      '/usr/bin/curl -q --silent --max-time 2 --noproxy "*" --unix-socket ' +
      socket +
      ' --data-binary @- http://localhost/'
    const executable = await seam.resolveExecutable(profile.command, profile.env, signal)
    terminal = await seam.spawnTerminal({
      argv: [
        '/usr/bin/sandbox-exec',
        '-p',
        MACOS_ACCOUNT_SANDBOX,
        executable,
        '--settings',
        JSON.stringify({ statusLine: { type: 'command', command } }),
      ],
      env: { ...profile.env, BROWSER: '/usr/bin/false' },
      cwd: root,
      cols: 100,
      rows: 32,
      terminalType: 'xterm-256color',
      graceMs: 300,
      signal,
    })
    terminal.output.on('error', finished).resume()
    signal.addEventListener('abort', finished, { once: true })
    if (signal.aborted) finished()
    await Promise.race([ready.promise, terminal.done])
    return latest
  } finally {
    signal.removeEventListener('abort', finished)
    try {
      if (terminal) await terminal.terminate()
    } finally {
      if (server.listening) {
        const closed = new Promise<void>((resolve) => server.close(() => resolve()))
        server.closeAllConnections()
        await closed
      }
      await rm(root, { recursive: true, force: true })
    }
  }
}
