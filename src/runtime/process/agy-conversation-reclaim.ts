/// <reference types="node" />

import os from 'node:os'
import path from 'node:path'
import { stopSubprocess } from './cleanup.ts'
import type { SubprocessSeam } from './subprocess.ts'
import { waitWithin } from './timeout.ts'

const STRICT_UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const RECLAIM_TIMEOUT_MS = 10_000
const RECLAIM_GRACE_MS = 500

export interface AgyReclaimCommandConfig {
  readonly command?: string
  readonly env?: Readonly<Record<string, string>>
  readonly executableOverrideEnv?: string
}

export function resolveAgyCliCommand(config?: AgyReclaimCommandConfig): string {
  const overrideKey = config?.executableOverrideEnv
  if (overrideKey) {
    const fromProfile = config?.env?.[overrideKey]?.trim()
    if (fromProfile) return fromProfile
    const fromProc = process.env[overrideKey]?.trim()
    if (fromProc) return fromProc
  }
  const configured = config?.command?.trim()
  if (configured) {
    const base = path.basename(configured).replace(/\.(?:exe|cmd|bat)$/i, '').toLowerCase()
    if (base === 'agy') return configured
  }
  return 'agy'
}

/**
 * Safely reclaim Antigravity native conversations on disk via `agy conversations clean --yes <uuid>`
 * using the host SubprocessSeam (zero shell interpolation, strict UUID validation).
 */
export async function reclaimAntigravityConversations(options: {
  readonly seam: SubprocessSeam
  readonly uuids: readonly string[]
  readonly config?: AgyReclaimCommandConfig
  readonly isProtected?: (uuid: string) => boolean
  readonly onWarn?: (message: string) => void
}): Promise<string[]> {
  const unique: string[] = []
  const seen = new Set<string>()
  for (const raw of options.uuids) {
    const id = typeof raw === 'string' ? raw.trim() : ''
    if (!id || seen.has(id) || !STRICT_UUID_RE.test(id)) continue
    if (options.isProtected?.(id) === true) continue
    seen.add(id)
    unique.push(id)
  }
  if (unique.length === 0) return []

  const rawCommand = resolveAgyCliCommand(options.config)
  const baseEnv = options.config?.env ?? {}
  let executable = rawCommand
  try {
    executable = await options.seam.resolveExecutable(rawCommand, { ...baseEnv })
  } catch (error) {
    options.onWarn?.(
      `dsh-acp: skipped agy conversations clean because executable "${rawCommand}" could not be resolved (${error instanceof Error ? error.message : String(error)})`,
    )
    return []
  }

  const reclaimed: string[] = []
  for (const uuid of unique) {
    if (options.isProtected?.(uuid) === true) continue
    try {
      const handle = options.seam.spawn({
        argv: [executable, 'conversations', 'clean', '--yes', uuid],
        env: { ...baseEnv, BROWSER: '/usr/bin/false' },
        cwd: os.tmpdir(),
        graceMs: RECLAIM_GRACE_MS,
      })
      handle.stdin?.on('error', () => {})
      handle.stdout?.on('error', () => {}).resume()
      handle.stderr?.on('error', () => {}).resume()
      try {
        handle.stdin?.end()
      } catch {
        /* ignore early close */
      }
      const done = handle.done.catch(() => null)
      const exit = await waitWithin(done, RECLAIM_TIMEOUT_MS)
      await stopSubprocess(handle, { eofGraceMs: 50, exitWaitMs: RECLAIM_GRACE_MS * 2 })
      if (exit !== undefined && exit !== null && exit.exitCode === 0) {
        reclaimed.push(uuid)
      } else {
        options.onWarn?.(
          `dsh-acp: agy conversations clean --yes ${uuid} exited with ${exit?.exitCode ?? 'timeout/signal'}`,
        )
      }
    } catch (error) {
      options.onWarn?.(
        `dsh-acp: agy conversations clean --yes ${uuid} failed (${error instanceof Error ? error.message : String(error)})`,
      )
    }
  }
  return reclaimed
}
