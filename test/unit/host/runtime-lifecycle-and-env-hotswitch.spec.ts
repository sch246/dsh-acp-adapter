/**
 * Contract tests for two non-degradable ACP runtime lifecycle guarantees:
 * 1. Three-tier actual-value configuration comparison & seamless hot-switch:
 *    - Tier 1 metadata/lifecycle edits and false Tier 2 env edits (matching scrubbed parent env,
 *      key reordering, or A -> B -> A reverts) never restart warm runtimes or block saved sessions.
 *    - Real Tier 2 env edits (e.g. changing AGY_CLI_AUTO_COMPACT_OVERRIDE) never trigger
 *      ACP_PROFILE_CHANGED; they gracefully recycle idle runtimes on next use and resume the
 *      exact saved binding.
 *    - Tier 3 hard-identity edits (command / native state dir) still fail closed with profile-changed.
 * 2. Idle subprocess sleep & optional live cap:
 *    - Idle bound runtimes are cleanly evicted after `idleTimeoutMinutes` without writing recovery
 *      errors, and resume seamlessly on the next turn.
 *    - Busy, subagent-waiting, or host-call-pending runtimes are never evicted.
 *    - Default `maxLiveRuntimes = 0` keeps multiple idle runtimes warm until timeout; positive caps
 *      evict LRU idle runtimes first.
 *
 * Worth keeping permanently because both contracts guard user-visible stability (zero false
 * restarts, zero lost sessions, bounded idle memory) at the public adapter/sidecar boundary without
 * locking internal implementation details.
 */

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { createUserMessage, markAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import type { GenerateOptions, UserMessage } from '@deepseek-ai/dsh-llm'
import type { AcpStubAgentConfig } from '../../../src/domain/session/agent-config.ts'
import { AcpProfileAdapter } from '../../../src/host/composition/profile-adapter.ts'
import type { AcpProfileRuntime } from '../../../src/host/composition/profile-adapter.ts'
import { createAcpSidecar } from '../../../src/persistence/sidecar.ts'
import type { AcpSidecar } from '../../../src/persistence/sidecar.ts'
import type { DispatchLedgerStore } from '../../../src/runtime/session/dispatch-ledger.ts'
import type { SubprocessSeamResolution } from '../../../src/runtime/process/subprocess.ts'
import { withSessionFacts } from '../../support/session-facts.ts'

const CWD = os.tmpdir()

function seam(): SubprocessSeamResolution {
  return {
    ok: true,
    seam: {
      spawn: () => {
        throw new Error('unit test uses fake runtimeFactory')
      },
      resolveExecutable: async () => '/usr/bin/fake-agy',
    },
  }
}

function user(text: string): UserMessage {
  return createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text }] })
}

function sessionOf(id: string, message: UserMessage) {
  const events = [
    { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
    { type: 'user/message', seq: 2, data: message },
  ]
  return withSessionFacts({
    id,
    workingDirectory: CWD,
    header: { cwd: CWD },
    inheritedEventCount: 0,
    events,
    snapshotEvents: () => [...events],
  })
}

function request(sessionId: string, message: UserMessage): GenerateOptions {
  return markAgentLoopRequest({
    provider: 'acp-antigravity',
    model: 'acp-agent-managed',
    sessionId: sessionId as never,
    messages: [message],
  })
}

function ledgerFor(sidecar: AcpSidecar): DispatchLedgerStore {
  return {
    begin: (record, interrupted) => sidecar.beginDispatch(record as never, interrupted),
    settle: (sessionId, key) => sidecar.settleDispatch(sessionId as never, key),
    read: (sessionId, key) => sidecar.readDispatch(sessionId as never, key),
  }
}

async function drain(stream: AsyncIterable<unknown>): Promise<void> {
  for await (const _chunk of stream) {
    // consume stream
  }
}

interface FakeRuntimeInstance {
  readonly id: number
  readonly spawnedEnv: Record<string, string>
  runtime: AcpProfileRuntime
  closed: boolean
  isBusy: boolean
  agyExecutionPhase: 'idle' | 'active' | 'waiting_subagents'
  pendingHostCalls: boolean
  starts: number
  restores: string[]
  prompts: number
}

function createHarness(initialConfig: AcpStubAgentConfig) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-acp-lifecycle-'))
  const sidecar = createAcpSidecar({ root })
  let currentConfig: AcpStubAgentConfig = structuredClone(initialConfig)
  const sessions = new Map<string, ReturnType<typeof sessionOf>>()
  const instances: FakeRuntimeInstance[] = []
  let nextId = 0

  const factory = (options: { readonly config: { readonly env?: Record<string, string> } }): AcpProfileRuntime => {
    const id = ++nextId
    const entry: FakeRuntimeInstance = {
      id,
      spawnedEnv: { ...(options.config.env ?? {}) },
      closed: false,
      isBusy: false,
      agyExecutionPhase: 'idle',
      pendingHostCalls: false,
      starts: 0,
      restores: [],
      prompts: 0,
      runtime: undefined as unknown as AcpProfileRuntime,
    }
    let acpSessionId: string | undefined
    const runtime: AcpProfileRuntime = {
      get acpSessionId() {
        return acpSessionId
      },
      get isBusy() {
        return entry.isBusy
      },
      get agyExecutionPhase() {
        return entry.agyExecutionPhase
      },
      hasPendingHostCalls: () => entry.pendingHostCalls,
      agentInfo: { name: 'antigravity', version: '1.0.0' },
      agentCapabilities: { sessionCapabilities: { resume: {} }, loadSession: true },
      protocolVersion: 1,
      initialize: async () => undefined,
      start: async () => {
        entry.starts += 1
        acpSessionId = `remote-session-${id}`
      },
      restore: async (binding) => {
        entry.restores.push(binding.agentSessionId)
        acpSessionId = binding.agentSessionId
        return 'resumed'
      },
      prompt: async (_content, onUpdate) => {
        entry.prompts += 1
        onUpdate({
          sessionId: acpSessionId!,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: `reply-from-${id}` },
          },
        } as never)
        return { stopReason: 'end_turn' } as never
      },
      close: async () => {
        entry.closed = true
      },
    }
    entry.runtime = runtime
    instances.push(entry)
    return runtime
  }

  const adapter = new AcpProfileAdapter(
    'antigravity',
    () => currentConfig,
    seam(),
    (id) => sessions.get(id),
    ledgerFor(sidecar),
    () => ({ listModels: async () => [] }),
    factory,
    sidecar,
  )

  return {
    adapter,
    sidecar,
    instances,
    setConfig(next: AcpStubAgentConfig) {
      currentConfig = structuredClone(next)
    },
    async sendTurn(sessionId: string, text: string) {
      const msg = user(text)
      sessions.set(sessionId, sessionOf(sessionId, msg))
      await drain(adapter.stream(request(sessionId, msg)))
    },
    async cleanup() {
      await adapter.close()
      await sidecar.dispose()
      fs.rmSync(root, { recursive: true, force: true })
    },
  }
}

const baseProfile = (env: Record<string, string> = {}): AcpStubAgentConfig => ({
  name: 'Antigravity',
  command: 'agy',
  args: ['acp'],
  runtime: 'antigravity',
  env,
})

afterEach(() => {
  vi.unstubAllEnvs()
})

describe('three-tier env comparison & seamless hot-switch', () => {
  it('keeps the warm runtime across Tier 1 edits, parent-matching env values, key reorder, and A->B->A reverts', async () => {
    vi.stubEnv('AGY_CLI_AUTO_COMPACT_OVERRIDE', '250K')
    const h = createHarness(baseProfile({}))
    try {
      await h.sendTurn('sess-1', 'turn 1')
      expect(h.instances).toHaveLength(1)

      // Tier 1 edit: display name + lifecycle config.
      h.setConfig({ ...baseProfile({}), name: 'Antigravity Renamed', loginHint: 'agy login' })
      h.adapter.configureRuntimeLifecycle({ idleTimeoutMinutes: 120, maxLiveRuntimes: 0 })
      await h.sendTurn('sess-1', 'turn 2')
      expect(h.instances).toHaveLength(1)
      expect(h.instances[0]!.closed).toBe(false)

      // False Tier 2 edit: explicitly writing the exact value already inherited from parent env.
      h.setConfig(baseProfile({ AGY_CLI_AUTO_COMPACT_OVERRIDE: '250K' }))
      await h.sendTurn('sess-1', 'turn 3')
      expect(h.instances).toHaveLength(1)
      expect(h.instances[0]!.closed).toBe(false)

      // A -> B -> A revert before any turn runs: zero restart.
      h.setConfig(baseProfile({ AGY_CLI_AUTO_COMPACT_OVERRIDE: '350K' }))
      h.setConfig(baseProfile({ AGY_CLI_AUTO_COMPACT_OVERRIDE: '250K' }))
      await h.sendTurn('sess-1', 'turn 4')
      expect(h.instances).toHaveLength(1)
      expect(h.instances[0]!.prompts).toBe(4)

      // Key reordering on identical effective env: zero restart after adopting both keys.
      h.setConfig(baseProfile({ FOO: '1', BAR: '2' }))
      await h.sendTurn('sess-1', 'turn 5')
      expect(h.instances).toHaveLength(2)
      h.setConfig(baseProfile({ BAR: '2', FOO: '1' }))
      await h.sendTurn('sess-1', 'turn 6')
      expect(h.instances).toHaveLength(2)
      expect(h.instances[1]!.prompts).toBe(2)
    } finally {
      await h.cleanup()
    }
  })

  it('gracefully recycles an idle runtime and resumes the saved binding when actual env changes', async () => {
    vi.stubEnv('AGY_CLI_AUTO_COMPACT_OVERRIDE', '250K')
    const h = createHarness(baseProfile({}))
    try {
      await h.sendTurn('sess-hot', 'turn 1')
      expect(h.instances).toHaveLength(1)
      expect(h.instances[0]!.starts).toBe(1)

      // Real Tier 2 env change: 250K -> 350K.
      h.setConfig(baseProfile({ AGY_CLI_AUTO_COMPACT_OVERRIDE: '350K' }))
      await h.sendTurn('sess-hot', 'turn 2 with 350K')

      expect(h.instances).toHaveLength(2)
      expect(h.instances[0]!.closed).toBe(true)
      expect(h.instances[1]!.closed).toBe(false)
      expect(h.instances[1]!.spawnedEnv).toEqual({ AGY_CLI_AUTO_COMPACT_OVERRIDE: '350K' })
      expect(h.instances[1]!.starts).toBe(0)
      expect(h.instances[1]!.restores).toEqual(['remote-session-1'])
      expect(await h.sidecar.readRecoveryState('sess-hot' as never)).toMatchObject({ kind: 'healthy' })
    } finally {
      await h.cleanup()
    }
  })

  it('still blocks Tier 3 hard-identity changes (command or native state dir) with profile-changed reconciliation', async () => {
    const h = createHarness(baseProfile({}))
    try {
      await h.sendTurn('sess-hard', 'turn 1')
      h.setConfig({ ...baseProfile({}), command: 'other-agy-binary' })
      await expect(h.sendTurn('sess-hard', 'turn 2')).rejects.toMatchObject({ code: 'ACP_RECONCILIATION_REQUIRED' })
      expect(await h.sidecar.readRecoveryState('sess-hard' as never)).toMatchObject({
        kind: 'reconciliation-required',
        cause: 'profile-changed',
      })
    } finally {
      await h.cleanup()
    }
  })
})

describe('idle runtime sleep eviction & optional live cap', () => {
  it('closes idle bound runtimes after idleTimeoutMinutes without error and resumes seamlessly next turn', async () => {
    const h = createHarness(baseProfile({}))
    try {
      h.adapter.configureRuntimeLifecycle({ idleTimeoutMinutes: 60, maxLiveRuntimes: 0 })
      await h.sendTurn('sess-idle', 'turn 1')
      expect(h.instances).toHaveLength(1)

      // 30 minutes later: still warm.
      expect(await h.adapter.sweepIdleRuntimes(Date.now() + 30 * 60_000)).toBe(0)
      expect(h.instances[0]!.closed).toBe(false)

      // 61 minutes later: cleanly closed without setting any recovery failure.
      expect(await h.adapter.sweepIdleRuntimes(Date.now() + 61 * 60_000)).toBe(1)
      expect(h.instances[0]!.closed).toBe(true)
      expect(await h.sidecar.readRecoveryState('sess-idle' as never)).toMatchObject({ kind: 'healthy' })

      // Next turn spawns fresh process and resumes the original remote session.
      await h.sendTurn('sess-idle', 'wake up')
      expect(h.instances).toHaveLength(2)
      expect(h.instances[1]!.restores).toEqual(['remote-session-1'])
    } finally {
      await h.cleanup()
    }
  })

  it('never evicts busy, subagent-waiting, or pending-host-call runtimes', async () => {
    const h = createHarness(baseProfile({}))
    try {
      h.adapter.configureRuntimeLifecycle({ idleTimeoutMinutes: 60, maxLiveRuntimes: 0 })
      await h.sendTurn('s-busy', 't1')
      await h.sendTurn('s-sub', 't1')
      await h.sendTurn('s-host', 't1')
      await h.sendTurn('s-idle', 't1')

      h.instances[0]!.isBusy = true
      h.instances[1]!.agyExecutionPhase = 'waiting_subagents'
      h.instances[2]!.pendingHostCalls = true

      expect(await h.adapter.sweepIdleRuntimes(Date.now() + 120 * 60_000)).toBe(1)
      expect(h.instances[0]!.closed).toBe(false)
      expect(h.instances[1]!.closed).toBe(false)
      expect(h.instances[2]!.closed).toBe(false)
      expect(h.instances[3]!.closed).toBe(true)

      // Settle simulated active flags before teardown.
      h.instances[0]!.isBusy = false
      h.instances[1]!.agyExecutionPhase = 'idle'
      h.instances[2]!.pendingHostCalls = false
    } finally {
      await h.cleanup()
    }
  })

  it('keeps multiple idle sessions warm when maxLiveRuntimes=0 and evicts LRU idle when positive cap is set', async () => {
    const h = createHarness(baseProfile({}))
    try {
      h.adapter.configureRuntimeLifecycle({ idleTimeoutMinutes: 0, maxLiveRuntimes: 0 })
      await h.sendTurn('s-1', 't1')
      await h.sendTurn('s-2', 't1')
      await h.sendTurn('s-3', 't1')
      expect(h.instances.every((item) => !item.closed)).toBe(true)
      // idleTimeoutMinutes=0 disables timeout eviction even far in the future.
      expect(await h.adapter.sweepIdleRuntimes(Date.now() + 24 * 60 * 60_000)).toBe(0)

      // Enabling a cap of 2 evicts the oldest idle runtime (s-1) while keeping s-2 and s-3 warm.
      h.adapter.configureRuntimeLifecycle({ idleTimeoutMinutes: 0, maxLiveRuntimes: 2 })
      await vi.waitFor(() => expect(h.instances[0]!.closed).toBe(true))
      expect(h.instances[1]!.closed).toBe(false)
      expect(h.instances[2]!.closed).toBe(false)

      // Adding s-4 evicts s-2 (next oldest idle) before creating s-4.
      await h.sendTurn('s-4', 't1')
      expect(h.instances[1]!.closed).toBe(true)
      expect(h.instances[2]!.closed).toBe(false)
      expect(h.instances[3]!.closed).toBe(false)
    } finally {
      await h.cleanup()
    }
  })
})
