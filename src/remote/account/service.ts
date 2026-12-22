import {
  accountUsageProvider,
  type AcpAccountProvider,
  type AcpAccountUsageView,
} from '../../contract/account-usage.ts'
import { acpProbeConfigKey, acpRouteId, type AcpAgentConfig } from '../../contract/agent-config.ts'
import type { SubprocessSeamResolution } from '../../runtime/process/subprocess.ts'
import { readAccountCli } from './cli.ts'
import { readAntigravityAccount } from './antigravity.ts'
import { hasAccountFields } from './fields.ts'

const EMPTY = { checkedAt: null, plan: null, credits: null, windows: [] } as const
const UNSUPPORTED: AcpAccountUsageView = { ...EMPTY, provider: null, status: 'unsupported' }
const AGY_CLI_FRESH_MS = 45_000
const AGY_CLI_STALE_MS = 10 * 60_000

interface AccountEntry {
  key: string
  value?: AcpAccountUsageView
  pending?: Promise<AcpAccountUsageView>
  stop: AbortController
}

/** One Host owner; account evidence stays in memory and is invalidated with its profile. */
export class AccountUsageService {
  private readonly entries = new Map<string, AccountEntry>()
  private closed = false
  private readonly inFlight = new Set<Promise<AcpAccountUsageView>>()
  private warmupTimer: ReturnType<typeof setTimeout> | undefined
  constructor(
    private readonly subprocess: SubprocessSeamResolution,
    private readonly profiles: () => ReadonlyMap<string, AcpAgentConfig>,
    private readonly platform: string = process.platform,
    private readonly generations?: () => Readonly<Record<string, string>>,
  ) {
    if (this.platform !== 'darwin') {
      this.warmupTimer = setTimeout(() => {
        this.warmupTimer = undefined
        if (this.closed) return
        for (const [id, profile] of this.profiles()) {
          if (accountUsageProvider(id, profile, this.platform, process.env) === 'antigravity') {
            void this.read(id, false).catch(() => {})
          }
        }
      }, 2_000)
      this.warmupTimer.unref?.()
    }
  }

  private startQuery(
    id: string,
    profile: AcpAgentConfig,
    provider: AcpAccountProvider,
    settled: AccountEntry,
    key: (agent: string, profile: AcpAgentConfig, versions?: Readonly<Record<string, string>>) => string,
  ): Promise<AcpAccountUsageView> {
    const operation = this.query(profile, provider, settled.stop.signal)
      .then((value) => {
        const current = this.profiles().get(id)
        if (settled.stop.signal.aborted || !current || key(id, current, this.generations?.()) !== settled.key)
          return UNSUPPORTED
        // Keep last good quota snapshot if a background refresh transiently fails.
        if (value.status === 'ready' || !settled.value || settled.value.status !== 'ready') settled.value = value
        return settled.value ?? value
      })
      .finally(() => {
        this.inFlight.delete(operation)
        delete settled.pending
      })
    this.inFlight.add(operation)
    settled.pending = operation
    return operation
  }

  async read(id: string, refresh: boolean): Promise<AcpAccountUsageView> {
    const profiles = this.profiles()
    const generations = this.generations?.()
    const key = (agent: string, profile: AcpAgentConfig, versions = generations) =>
      versions?.[acpRouteId(agent)] ?? acpProbeConfigKey(profile)
    for (const [other, entry] of this.entries) {
      const config = profiles.get(other)
      if (!config || key(other, config) !== entry.key) {
        entry.stop.abort()
        this.entries.delete(other)
      }
    }
    const profile = profiles.get(id)
    if (!profile || this.closed) return UNSUPPORTED
    const provider = accountUsageProvider(id, profile, this.platform, process.env)
    if (!provider) return UNSUPPORTED
    if (!this.subprocess.ok || this.subprocess.seam.localExecution !== true) return { ...UNSUPPORTED, provider }
    const seam = this.subprocess.seam
    if (provider === 'antigravity' && this.platform === 'darwin' && !seam.spawnTerminal && !seam.spawn)
      return { ...UNSUPPORTED, provider }
    let entry = this.entries.get(id)
    if (!entry) {
      entry = { key: key(id, profile), stop: new AbortController() }
      this.entries.set(id, entry)
    }
    // Non-darwin Antigravity uses `agy usage --json` (~7-8s cold CLI boot):
    // serve cached ready snapshots immediately with stale-while-revalidate so opening the panel never blocks.
    if (provider === 'antigravity' && this.platform !== 'darwin' && entry.value?.status === 'ready') {
      const age = Date.now() - (entry.value.checkedAt ?? 0)
      if (age < AGY_CLI_FRESH_MS) return entry.value
      if (age < AGY_CLI_STALE_MS) {
        if (!entry.pending) void this.startQuery(id, profile, provider, entry, key).catch(() => {})
        return entry.value
      }
    }
    if (entry.pending) return await entry.pending
    if (!refresh) {
      if (entry.value && Date.now() - (entry.value.checkedAt ?? 0) < 60_000) return entry.value
      if (provider === 'antigravity' && this.platform === 'darwin')
        return entry.value ?? { ...EMPTY, status: 'available', provider }
    }
    return await this.startQuery(id, profile, provider, entry, key)
  }

  async close(): Promise<void> {
    this.closed = true
    if (this.warmupTimer) {
      clearTimeout(this.warmupTimer)
      this.warmupTimer = undefined
    }
    const entries = [...this.entries.values()]
    this.entries.clear()
    for (const entry of entries) entry.stop.abort()
    await Promise.allSettled(this.inFlight)
  }

  private async query(
    profile: AcpAgentConfig,
    provider: AcpAccountProvider,
    lifetime: AbortSignal,
  ): Promise<AcpAccountUsageView> {
    if (!this.subprocess.ok) return UNSUPPORTED
    const signal = AbortSignal.any([lifetime, AbortSignal.timeout(provider === 'antigravity' ? 25_000 : 10_000)])
    try {
      const fields =
        provider === 'antigravity'
          ? await readAntigravityAccount(this.subprocess.seam, profile, signal, this.platform)
          : await readAccountCli(this.subprocess.seam, profile, provider, signal)
      lifetime.throwIfAborted()
      if (fields.signInRequired) return { ...EMPTY, provider, status: 'signin-required', checkedAt: Date.now() }
      if (hasAccountFields(fields)) return { ...fields, provider, status: 'ready', checkedAt: Date.now() }
    } catch {
      // CLI diagnostics may include account identities or credentials. Return only the stable state.
    }
    return { ...EMPTY, provider, status: 'unavailable', checkedAt: Date.now() }
  }
}
