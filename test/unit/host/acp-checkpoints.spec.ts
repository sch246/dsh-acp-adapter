/**
 * Core contract guard for ACP turn checkpoints, immutable fork branching,
 * intra-session branch tip switching, and safe Antigravity cascade reclamation.
 *
 * Guarded invariants (ADR-0001):
 * 1. Policy persistence & window pruning: `every-turn-persistent` (default, zero auto-eviction),
 *    `windowed` (near-dense/far-sparse + TTL pruning with automatic unreferenced UUID reclamation),
 *    and `disabled` (no new turn-end snapshots while preserving existing checkpoints & blank origin).
 * 2. Warm turn-end snapshot & anchoring: `AcpCheckpointStore` records turn-end snapshots and
 *    `anchorTurnPlacement` advances a working `acpSessionId`'s tip binding forward so interior
 *    nodes never retain a mutated working session.
 * 3. Immutability Iron Law: `prepareCheckpointBranch` always forks a brand-new working
 *    `acpSessionId` from `checkpoint.checkpointAcpSessionId`, leaving the checkpoint itself
 *    untouched for repeated edits/branches at the same user message; `anchorPlacementId: null`
 *    stages a clean `rebind-blank` (`session/new`) without wiping sibling branch bindings.
 * 4. Cascade Reclamation Iron Law: `deleteCheckpoint` and `prepareCheckpointBranch(mode: 'replaceSubtree')`
 *    remove truncated checkpoints and branch tips (including nested sub-branches), protect the parent
 *    anchor checkpoint and any still-referenced UUIDs, and invoke `agy conversations clean --yes <uuid>`
 *    with strict UUID validation and `REFINED_AGY_ACP_BIN` override support.
 */

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { PassThrough } from 'node:stream'
import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import type * as acp from '@agentclientprotocol/sdk'
import { createAcpSidecar, type AcpBindingData, type AcpSidecar } from '../../../src/persistence/sidecar.ts'
import { AcpProfileAdapter, type AcpProfileRuntime } from '../../../src/host/composition/profile-adapter.ts'
import { reclaimAntigravityConversations, resolveAgyCliCommand } from '../../../src/runtime/process/agy-conversation-reclaim.ts'
import type { AcpSubprocessHandle, SubprocessSeam } from '../../../src/runtime/process/subprocess.ts'
import { initialSessionFacts } from '../../../src/domain/session/session-facts.ts'
import { AcpRemoteService } from '../../../src/remote/service.ts'

const UUID_LIVE_1 = '11111111-1111-4111-8111-111111111111'
const UUID_CKPT_1 = '22222222-2222-4222-8222-222222222222'
const UUID_CKPT_2 = '33333333-3333-4333-8333-333333333333'
const UUID_CKPT_3 = '44444444-4444-4444-8444-444444444444'
const UUID_CKPT_4 = '55555555-5555-4555-8555-555555555555'
const UUID_WORK_A = '66666666-6666-4666-8666-666666666666'
const UUID_WORK_B = '77777777-7777-4777-8777-777777777777'
const UUID_WORK_C = '88888888-8888-4888-8888-888888888888'
const UUID_SUB_TIP = '99999999-9999-4999-8999-999999999999'
const UUID_SUB_CKPT = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'

function makeBinding(agentSessionId: string, ordinal = 1, cwd = '/tmp'): AcpBindingData {
  return {
    provider: 'acp-antigravity',
    agentSessionId,
    profileId: 'antigravity',
    canonicalCwd: cwd,
    launchFingerprint: {
      command: 'agy',
      args: ['acp'],
      envKeys: [],
      explicitEnv: [],
      profileId: 'antigravity',
      descriptorId: null,
      adapterVersion: null,
      wrappedCliVersion: null,
      envRefs: null,
      executableOverride: { name: 'REFINED_AGY_ACP_BIN', present: false },
      nativeStateEnv: [],
      mcpFingerprint: null,
    },
    agent: { name: 'Antigravity ACP Server', version: '1.0.0' },
    protocolVersion: 1,
    capabilityHash: '0123456789abcdef',
    configHash: 'fedcba9876543210',
    generation: 1,
    bindingEpoch: 1,
    committedPromptOrdinal: ordinal,
    historyBaseSeq: 0,
    establishedAt: 1_700_000_000_000,
    dshCommittedSeq: ordinal * 2,
  }
}

function createMockSeam(): {
  seam: SubprocessSeam
  spawnedArgvs: string[][]
  resolvedCommands: string[]
} {
  const spawnedArgvs: string[][] = []
  const resolvedCommands: string[] = []
  const seam: SubprocessSeam = {
    localExecution: true,
    resolveExecutable: async (cmd) => {
      resolvedCommands.push(cmd)
      return `/usr/local/bin/${path.basename(cmd)}`
    },
    spawn: ({ argv }): AcpSubprocessHandle => {
      spawnedArgvs.push([...argv])
      const stdin = new PassThrough()
      const stdout = new PassThrough()
      const stderr = new PassThrough()
      stdout.end()
      stderr.end()
      return {
        stdin,
        stdout,
        stderr,
        done: Promise.resolve({ exitCode: 0, signal: null }),
        waitForExit: async () => true,
        terminate: async () => ({ exitCode: 0, signal: null }),
      }
    },
  }
  return { seam, spawnedArgvs, resolvedCommands }
}

describe('ACP turn checkpoints, immutable fork contract, and cascade reclamation', () => {
  const tempDirs: string[] = []
  const sidecars: AcpSidecar[] = []

  function openSidecar(now?: () => number): AcpSidecar {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-acp-ckpt-test-'))
    tempDirs.push(dir)
    const sidecar = createAcpSidecar({ root: dir, ...(now ? { now } : {}) })
    sidecars.push(sidecar)
    return sidecar
  }

  afterEach(async () => {
    while (sidecars.length > 0) {
      await sidecars.pop()!.dispose()
    }
    while (tempDirs.length > 0) {
      fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
    }
  })

  it('persists checkpoint policies and applies near-dense/far-sparse + TTL pruning only in windowed mode', async () => {
    let clock = 1_000_000
    const sidecar = openSidecar(() => clock)
    const store = sidecar.checkpoints!

    // Default is every-turn-persistent and never auto-evicts.
    expect(store.readPolicy()).toEqual({
      strategy: 'every-turn-persistent',
      maxPerSession: 16,
      recentDenseCount: 6,
      ttlMs: null,
    })

    const b1 = makeBinding(UUID_LIVE_1, 1)
    for (let i = 1; i <= 5; i += 1) {
      clock += 1_000
      const res = store.recordSettledTurnAndCheckpoint({
        dshSessionId: 's-persist',
        liveAcpSessionId: UUID_LIVE_1,
        bindingPayload: JSON.stringify(b1),
        turnOrdinal: i,
        provider: 'acp-antigravity',
        profileId: 'antigravity',
        checkpointAcpSessionId: `00000000-0000-4000-8000-00000000000${String(i)}`,
      })
      expect(res.reclaimableSessionIds).toEqual([])
    }
    expect(store.listCheckpoints('s-persist')).toHaveLength(5)

    // Switch to windowed mode (maxPerSession=3, recentDenseCount=1, ttlMs=null).
    const updated = store.writePolicy({
      strategy: 'windowed',
      maxPerSession: 3,
      recentDenseCount: 1,
      ttlMs: null,
    })
    expect(updated).toEqual({
      strategy: 'windowed',
      maxPerSession: 3,
      recentDenseCount: 1,
      ttlMs: null,
    })

    const uuids = [UUID_CKPT_1, UUID_CKPT_2, UUID_CKPT_3, UUID_CKPT_4]
    let lastReclaimed: readonly string[] = []
    for (let i = 0; i < uuids.length; i += 1) {
      clock += 1_000
      const res = store.recordSettledTurnAndCheckpoint({
        dshSessionId: 's-window',
        liveAcpSessionId: UUID_LIVE_1,
        bindingPayload: JSON.stringify(b1),
        turnOrdinal: i + 1,
        provider: 'acp-antigravity',
        profileId: 'antigravity',
        checkpointAcpSessionId: uuids[i]!,
      })
      lastReclaimed = res.reclaimableSessionIds
    }
    const kept = store.listCheckpoints('s-window')
    expect(kept).toHaveLength(3)
    // Earliest anchor (turn 1) and most recent turns (turn 3, 4) are kept; interior turn 2 is evicted & reclaimable.
    expect(kept.map((c) => c.turnOrdinal)).toEqual([1, 3, 4])
    expect(lastReclaimed).toEqual([UUID_CKPT_2])
  })

  it('advances a working session tip forward across linear turns so interior placements never keep a mutated tip', async () => {
    const sidecar = openSidecar()
    const store = sidecar.checkpoints!
    const b1 = makeBinding(UUID_LIVE_1, 1)
    const b2 = makeBinding(UUID_LIVE_1, 2)

    store.recordSettledTurnAndCheckpoint({
      dshSessionId: 's-linear',
      liveAcpSessionId: UUID_LIVE_1,
      bindingPayload: JSON.stringify(b1),
      turnOrdinal: 1,
      provider: 'acp-antigravity',
      profileId: 'antigravity',
      checkpointAcpSessionId: UUID_CKPT_1,
    })
    const a1 = store.anchorTurnPlacement({
      sessionId: 's-linear',
      placementId: 'p-turn-1',
      assistantMessageId: 'msg-a1',
      turnOrdinal: 1,
    })
    expect(a1.boundTip).toBe(true)
    expect(a1.checkpoint?.anchorPlacementId).toBe('p-turn-1')
    expect(store.listBranchBindings('s-linear').map((b) => b.tipPlacementId)).toEqual(['p-turn-1'])

    // Turn 2 continues on the SAME working session UUID_LIVE_1.
    store.recordSettledTurnAndCheckpoint({
      dshSessionId: 's-linear',
      liveAcpSessionId: UUID_LIVE_1,
      bindingPayload: JSON.stringify(b2),
      turnOrdinal: 2,
      provider: 'acp-antigravity',
      profileId: 'antigravity',
      checkpointAcpSessionId: UUID_CKPT_2,
    })
    const a2 = store.anchorTurnPlacement({
      sessionId: 's-linear',
      placementId: 'p-turn-2',
      assistantMessageId: 'msg-a2',
      turnOrdinal: 2,
      previousTipPlacementId: 'p-turn-1',
    })
    expect(a2.boundTip).toBe(true)
    // p-turn-1 retains its immutable checkpoint UUID_CKPT_1, while live working tip UUID_LIVE_1 moved exclusively to p-turn-2!
    expect(store.getCheckpointByAnchor('s-linear', 'p-turn-1')?.checkpointAcpSessionId).toBe(UUID_CKPT_1)
    expect(store.getCheckpointByAnchor('s-linear', 'p-turn-2')?.checkpointAcpSessionId).toBe(UUID_CKPT_2)
    expect(store.getBranchBinding('s-linear', 'p-turn-1')).toBeUndefined()
    expect(store.getBranchBinding('s-linear', 'p-turn-2')?.acpSessionId).toBe(UUID_LIVE_1)
  })

  it('enforces checkpoint immutability across repeated forks and safely cascade-reclaims subtrees via agy CLI', async () => {
    const cwd = fs.realpathSync.native(os.tmpdir())
    const sidecar = openSidecar()
    const store = sidecar.checkpoints!
    const { seam, spawnedArgvs, resolvedCommands } = createMockSeam()

    const forkQueue = [UUID_WORK_A, UUID_WORK_B, UUID_WORK_C]
    const forkedParents: string[] = []
    const sessionIdentities = new Map<string, object>()
    const identityOf = (id: string): object => {
      let obj = sessionIdentities.get(id)
      if (!obj) {
        obj = {}
        sessionIdentities.set(id, obj)
      }
      return obj
    }

    const adapter = new AcpProfileAdapter(
      'antigravity',
      () => ({
        name: 'Antigravity',
        command: 'refined-agy-acp',
        args: ['acp'],
        env: { REFINED_AGY_ACP_BIN: '/opt/agy/bin/agy' },
        runtime: 'antigravity',
      }),
      { ok: true, seam },
      (sessionId) => ({
        id: sessionId,
        identity: identityOf(sessionId),
        workingDirectory: cwd,
        seq: 10,
        facts: initialSessionFacts(0),
      }),
      {
        begin: async () => {},
        settle: async () => {},
        read: async () => undefined,
      },
      undefined,
      () => {
        let currentId: string | undefined
        const rt: AcpProfileRuntime = {
          get acpSessionId() {
            return currentId
          },
          agentInfo: { name: 'Antigravity ACP Server', version: '1.0.0' },
          agentCapabilities: { sessionCapabilities: { fork: {} } } as acp.AgentCapabilities,
          protocolVersion: 1,
          configOptions: [],
          start: async () => {
            currentId = UUID_LIVE_1
          },
          fork: async (parentSessionId) => {
            forkedParents.push(parentSessionId)
            const child = forkQueue.shift()!
            currentId = child
            return { sessionId: child } as acp.ForkSessionResponse
          },
          forkOntoSelf: async (sourceSessionId) => {
            forkedParents.push(sourceSessionId)
            const child = forkQueue.shift()!
            currentId = child
            return { sessionId: child } as acp.ForkSessionResponse
          },
          restore: async (b) => {
            currentId = b.agentSessionId
            return 'reused'
          },
          prompt: async () => ({ stopReason: 'end_turn' }),
          close: async () => {},
        }
        return rt
      },
      sidecar,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      new Context(),
    )

    try {
      // Seed Turn 1 (p-turn-1 -> checkpoint UUID_CKPT_1) and downstream Turn 2 + nested sub-branch.
      const baseBinding = makeBinding(UUID_LIVE_1, 1, cwd)
      await sidecar.append('s-fork' as never, { kind: 'binding', data: baseBinding })
      store.recordSettledTurnAndCheckpoint({
        dshSessionId: 's-fork',
        liveAcpSessionId: UUID_LIVE_1,
        bindingPayload: JSON.stringify(baseBinding),
        turnOrdinal: 1,
        provider: 'acp-antigravity',
        profileId: 'antigravity',
        checkpointAcpSessionId: UUID_CKPT_1,
      })
      store.anchorTurnPlacement({ sessionId: 's-fork', placementId: 'p-turn-1', turnOrdinal: 1 })

      // Downstream Turn 2 on main branch + a nested sub-branch under Turn 2
      store.recordSettledTurnAndCheckpoint({
        dshSessionId: 's-fork',
        liveAcpSessionId: UUID_LIVE_1,
        bindingPayload: JSON.stringify(makeBinding(UUID_LIVE_1, 2, cwd)),
        turnOrdinal: 2,
        provider: 'acp-antigravity',
        profileId: 'antigravity',
        checkpointAcpSessionId: UUID_CKPT_2,
      })
      store.anchorTurnPlacement({
        sessionId: 's-fork',
        placementId: 'p-turn-2',
        turnOrdinal: 2,
        previousTipPlacementId: 'p-turn-1',
      })
      store.recordSettledTurnAndCheckpoint({
        dshSessionId: 's-fork',
        liveAcpSessionId: UUID_SUB_TIP,
        bindingPayload: JSON.stringify(makeBinding(UUID_SUB_TIP, 2, cwd)),
        turnOrdinal: 2,
        provider: 'acp-antigravity',
        profileId: 'antigravity',
        checkpointAcpSessionId: UUID_SUB_CKPT,
      })
      store.anchorTurnPlacement({ sessionId: 's-fork', placementId: 'p-sub-2', turnOrdinal: 2 })

      const parentCkpt = store.getCheckpointByAnchor('s-fork', 'p-turn-1')!
      expect(parentCkpt.checkpointAcpSessionId).toBe(UUID_CKPT_1)

      // Fork #1 (branch): derives UUID_WORK_A from UUID_CKPT_1 without touching UUID_CKPT_1.
      const branchA = await adapter.forkWorkingSessionFromCheckpoint('s-fork', parentCkpt)
      expect(branchA.agentSessionId).toBe(UUID_WORK_A)
      expect(store.getCheckpointByAnchor('s-fork', 'p-turn-1')?.checkpointAcpSessionId).toBe(UUID_CKPT_1)

      // Fork #2 (replaceSubtree at user-2 under p-turn-1): derives UUID_WORK_B from the SAME immutable UUID_CKPT_1,
      // and cascade-reclaims p-turn-2 + nested p-sub-2 (both checkpoints and branch-tip sessions),
      // while NEVER reclaiming parent UUID_CKPT_1 or active UUID_WORK_B!
      const branchB = await adapter.forkWorkingSessionFromCheckpoint('s-fork', parentCkpt)
      expect(branchB.agentSessionId).toBe(UUID_WORK_B)
      expect(forkedParents).toEqual([UUID_CKPT_1, UUID_CKPT_1])

      const plan = store.reclaimPlacements({
        dshSessionId: 's-fork',
        reclaimPlacementIds: ['p-turn-1', 'p-user-2', 'p-turn-2', 'p-sub-user-2', 'p-sub-2'],
        protectedAnchorPlacementId: 'p-turn-1',
      })
      // Parent p-turn-1 was explicitly protected even if accidentally included in reclaimPlacementIds!
      expect(store.getCheckpointByAnchor('s-fork', 'p-turn-1')?.checkpointAcpSessionId).toBe(UUID_CKPT_1)
      expect([...plan.reclaimableSessionIds].sort()).toEqual(
        [UUID_CKPT_2, UUID_LIVE_1, UUID_SUB_CKPT, UUID_SUB_TIP].sort(),
      )

      const reclaimed = await adapter.reclaimAntigravityUuids(plan.reclaimableSessionIds)
      expect(reclaimed.sort()).toEqual([UUID_CKPT_2, UUID_LIVE_1, UUID_SUB_CKPT, UUID_SUB_TIP].sort())
      // Respected REFINED_AGY_ACP_BIN (`executableOverrideEnvFor('antigravity')`)!
      expect(resolvedCommands).toContain('/opt/agy/bin/agy')
      expect(spawnedArgvs).toEqual(
        expect.arrayContaining([
          ['/usr/local/bin/agy', 'conversations', 'clean', '--yes', UUID_CKPT_2],
          ['/usr/local/bin/agy', 'conversations', 'clean', '--yes', UUID_LIVE_1],
          ['/usr/local/bin/agy', 'conversations', 'clean', '--yes', UUID_SUB_CKPT],
          ['/usr/local/bin/agy', 'conversations', 'clean', '--yes', UUID_SUB_TIP],
        ]),
      )
      // Parent checkpoint UUID_CKPT_1 can STILL be forked a 3rd time!
      const branchC = await adapter.forkWorkingSessionFromCheckpoint(
        's-fork',
        store.getCheckpointByAnchor('s-fork', 'p-turn-1')!,
      )
      expect(branchC.agentSessionId).toBe(UUID_WORK_C)

      // 1st user message blank edit (`rebindBlank`) preserves surviving checkpoints & sibling branch tips,
      // while allowing `replaceSubtree` at blank origin to reclaim the abandoned active binding UUID_WORK_C!
      store.upsertBranchBinding({
        dshSessionId: 's-fork',
        tipPlacementId: 'p-sibling-tip',
        acpSessionId: UUID_WORK_A,
        bindingPayload: JSON.stringify(branchA),
      })
      store.upsertBranchBinding({
        dshSessionId: 's-fork',
        tipPlacementId: 'p-abandoned-tip',
        acpSessionId: UUID_WORK_C,
        bindingPayload: JSON.stringify(branchC),
      })
      await adapter.rebindBlank('s-fork')
      const blankReclaim = store.reclaimPlacements({
        dshSessionId: 's-fork',
        reclaimPlacementIds: ['p-abandoned-tip'],
        protectedAnchorPlacementId: null,
      })
      expect(blankReclaim.reclaimableSessionIds).toEqual([UUID_WORK_C])
      // Sibling branch tip UUID_WORK_A remains untouched!
      expect(store.getBranchBinding('s-fork', 'p-sibling-tip')?.acpSessionId).toBe(UUID_WORK_A)
    } finally {
      await adapter.close()
    }
  })

  it('rejects non-UUID strings and protected IDs in reclaimAntigravityConversations', async () => {
    const { seam, spawnedArgvs } = createMockSeam()
    expect(
      resolveAgyCliCommand({
        command: 'refined-agy-acp',
        env: { REFINED_AGY_ACP_BIN: '/custom/agy' },
        executableOverrideEnv: 'REFINED_AGY_ACP_BIN',
      }),
    ).toBe('/custom/agy')

    const cleaned = await reclaimAntigravityConversations({
      seam,
      uuids: ['not-a-uuid; rm -rf /', UUID_CKPT_1, UUID_CKPT_2, UUID_CKPT_1],
      isProtected: (id) => id === UUID_CKPT_2,
    })
    expect(cleaned).toEqual([UUID_CKPT_1])
    expect(spawnedArgvs).toEqual([['/usr/local/bin/agy', 'conversations', 'clean', '--yes', UUID_CKPT_1]])
  })

  it('exposes the complete 8-method dshAcp checkpoint contract on AcpRemoteService including switchBranchTip fallback', async () => {
    const cwd = fs.realpathSync.native(os.tmpdir())
    const sidecar = openSidecar()
    const store = sidecar.checkpoints!
    const { seam, spawnedArgvs } = createMockSeam()
    const forkQueue = [UUID_WORK_A, UUID_WORK_B]
    const sessionIdentity = {}

    const adapter = new AcpProfileAdapter(
      'antigravity',
      () => ({
        name: 'Antigravity',
        command: 'agy',
        args: ['acp'],
        env: {},
        runtime: 'antigravity',
      }),
      { ok: true, seam },
      (sessionId) => ({
        id: sessionId,
        identity: sessionIdentity,
        workingDirectory: cwd,
        seq: 8,
        facts: initialSessionFacts(0),
      }),
      {
        begin: async () => {},
        settle: async () => {},
        read: async () => undefined,
      },
      undefined,
      () => {
        let currentId: string | undefined
        return {
          get acpSessionId() {
            return currentId
          },
          agentInfo: { name: 'Antigravity ACP Server', version: '1.0.0' },
          agentCapabilities: { sessionCapabilities: { fork: {} } } as acp.AgentCapabilities,
          protocolVersion: 1,
          configOptions: [],
          start: async () => {
            currentId = UUID_LIVE_1
          },
          fork: async () => {
            const child = forkQueue.shift()!
            currentId = child
            return { sessionId: child } as acp.ForkSessionResponse
          },
          restore: async (b) => {
            currentId = b.agentSessionId
            return 'reused'
          },
          prompt: async () => ({ stopReason: 'end_turn' }),
          close: async () => {},
        }
      },
      sidecar,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      new Context(),
    )

    const ctx = new Context()
    const remote = new AcpRemoteService(ctx, {
      registry: {
        agents: () =>
          new Map([
            [
              'antigravity',
              { name: 'Antigravity', command: 'agy', args: ['acp'], env: {}, runtime: 'antigravity' },
            ],
            ['codex', { name: 'Codex', command: 'codex', args: ['acp'], env: {}, runtime: 'codex' }],
          ]),
        probeCacheFor: () => undefined,
      },
      checkpoints: {
        checkpointCapableProviderRoutes: async () => ['acp-antigravity'],
        getPolicy: async () => store.readPolicy(),
        setPolicy: async (patch) => store.writePolicy(patch),
        getSessionState: async (sessionId, providerHint) => ({
          supported: providerHint === 'acp-antigravity' || store.listCheckpoints(sessionId).length > 0,
          policy: store.readPolicy(),
          checkpoints: store.listCheckpoints(sessionId).map((r) => ({
            checkpointId: r.checkpointId,
            dshSessionId: r.dshSessionId,
            anchorPlacementId: r.anchorPlacementId,
            turnOrdinal: r.turnOrdinal,
            assistantMessageId: r.assistantMessageId,
            provider: r.provider,
            profileId: r.profileId,
            createdAt: r.createdAt,
          })),
          boundTipPlacementIds: store.listBranchBindings(sessionId).map((t) => t.tipPlacementId),
        }),
        anchorTurnPlacement: async (input) => {
          const res = store.anchorTurnPlacement(input)
          return {
            ...(res.checkpoint === undefined
              ? {}
              : {
                  checkpoint: {
                    checkpointId: res.checkpoint.checkpointId,
                    dshSessionId: res.checkpoint.dshSessionId,
                    anchorPlacementId: res.checkpoint.anchorPlacementId,
                    turnOrdinal: res.checkpoint.turnOrdinal,
                    assistantMessageId: res.checkpoint.assistantMessageId,
                    provider: res.checkpoint.provider,
                    profileId: res.checkpoint.profileId,
                    createdAt: res.checkpoint.createdAt,
                  },
                }),
            boundTip: res.boundTip,
          }
        },
        deleteCheckpoint: async ({ sessionId, checkpointId }) => {
          const res = store.deleteCheckpoint(sessionId, checkpointId)
          if (!res.deleted) return { deleted: false }
          const reclaimed = res.reclaimableSessionId
            ? await adapter.reclaimAntigravityUuids([res.reclaimableSessionId])
            : []
          return {
            deleted: true,
            ...(reclaimed[0] ? { reclaimedSessionId: reclaimed[0] } : {}),
          }
        },
        prepareCheckpointBranch: async (input) => {
          if (input.anchorPlacementId === null) {
            await adapter.rebindBlank(input.sessionId)
            return { ok: true, origin: 'blank', reclaimedCount: 0 }
          }
          const ckpt = store.getCheckpointByAnchor(input.sessionId, input.anchorPlacementId)!
          await adapter.forkWorkingSessionFromCheckpoint(input.sessionId, ckpt)
          return { ok: true, origin: 'checkpoint', reclaimedCount: 0 }
        },
        switchBranchTip: async ({ sessionId, tipPlacementId }) => {
          if (tipPlacementId === null) {
            await adapter.rebindBlank(sessionId)
            return { ok: true, switched: true }
          }
          const tip = store.getBranchBinding(sessionId, tipPlacementId)
          if (tip !== undefined) {
            const switched = await adapter.activateBranchTipBinding(sessionId, tip)
            return { ok: true, switched }
          }
          const ckpt = store.getCheckpointByAnchor(sessionId, tipPlacementId)
          if (ckpt !== undefined) {
            const forked = await adapter.forkWorkingSessionFromCheckpoint(sessionId, ckpt)
            store.upsertBranchBinding({
              dshSessionId: sessionId,
              tipPlacementId,
              acpSessionId: forked.agentSessionId,
              bindingPayload: JSON.stringify(forked),
            })
            return { ok: true, switched: true }
          }
          return { ok: false, switched: false }
        },
      },
    })

    try {
      expect(await remote.checkpointCapableProviderRoutes()).toEqual({ providers: ['acp-antigravity'] })
      // Blank Turn-1 session reports supported=true immediately from providerHint!
      const blankState = await remote.getSessionCheckpointState('s-remote', 'acp-antigravity')
      expect(blankState.supported).toBe(true)
      expect(blankState.policy.strategy).toBe('every-turn-persistent')

      const updatedPolicy = await remote.setCheckpointPolicy({ strategy: 'windowed', maxPerSession: 8 })
      expect(updatedPolicy.strategy).toBe('windowed')
      expect(updatedPolicy.maxPerSession).toBe(8)

      // Seed 2 turns so p-1 is interior (checkpoint only) and p-2 is leaf tip.
      const b1 = makeBinding(UUID_LIVE_1, 1, cwd)
      await sidecar.append('s-remote' as never, { kind: 'binding', data: b1 })
      store.recordSettledTurnAndCheckpoint({
        dshSessionId: 's-remote',
        liveAcpSessionId: UUID_LIVE_1,
        bindingPayload: JSON.stringify(b1),
        turnOrdinal: 1,
        provider: 'acp-antigravity',
        profileId: 'antigravity',
        checkpointAcpSessionId: UUID_CKPT_1,
      })
      const anchored1 = await remote.anchorTurnPlacement({ sessionId: 's-remote', placementId: 'p-1', turnOrdinal: 1 })
      expect(anchored1.checkpoint?.anchorPlacementId).toBe('p-1')

      store.recordSettledTurnAndCheckpoint({
        dshSessionId: 's-remote',
        liveAcpSessionId: UUID_LIVE_1,
        bindingPayload: JSON.stringify(makeBinding(UUID_LIVE_1, 2, cwd)),
        turnOrdinal: 2,
        provider: 'acp-antigravity',
        profileId: 'antigravity',
        checkpointAcpSessionId: UUID_CKPT_2,
      })
      await remote.anchorTurnPlacement({
        sessionId: 's-remote',
        placementId: 'p-2',
        turnOrdinal: 2,
        previousTipPlacementId: 'p-1',
      })

      // switchBranchTip to interior placement p-1 falls back to forking a new working session UUID_WORK_A from UUID_CKPT_1!
      const sw1 = await remote.switchBranchTip({ sessionId: 's-remote', tipPlacementId: 'p-1' })
      expect(sw1).toEqual({ ok: true, switched: true })
      expect((await sidecar.readLatestBinding('s-remote' as never))?.status === 'ok').toBe(true)
      const latestAfterFallback = await sidecar.readLatestBinding('s-remote' as never)
      expect(latestAfterFallback?.status === 'ok' && latestAfterFallback.binding.agentSessionId).toBe(UUID_WORK_A)

      // switchBranchTip back to p-2 switches back to existing tip UUID_LIVE_1!
      const sw2 = await remote.switchBranchTip({ sessionId: 's-remote', tipPlacementId: 'p-2' })
      expect(sw2).toEqual({ ok: true, switched: true })
      const latestAfterSwitchBack = await sidecar.readLatestBinding('s-remote' as never)
      expect(latestAfterSwitchBack?.status === 'ok' && latestAfterSwitchBack.binding.agentSessionId).toBe(UUID_LIVE_1)

      // deleteCheckpoint deletes p-2's checkpoint UUID_CKPT_2 and reclaims it on disk!
      const p2Ckpt = store.getCheckpointByAnchor('s-remote', 'p-2')!
      const delRes = await remote.deleteCheckpoint({ sessionId: 's-remote', checkpointId: p2Ckpt.checkpointId })
      expect(delRes).toEqual({ deleted: true, reclaimedSessionId: UUID_CKPT_2 })
      expect(spawnedArgvs).toContainEqual(['/usr/local/bin/agy', 'conversations', 'clean', '--yes', UUID_CKPT_2])
    } finally {
      await adapter.close()
    }
  })

  it('preserves named-model continuation receipts across cold activateBranchTipBinding and sets ordinal=0 on cold forkWorkingSessionFromCheckpoint', async () => {
    const feedbackMod = (await import('../../../src/host/composition/managed-model-feedback.ts')) as {
      lastConfirmedBindingModel: (
        store: AcpSidecar,
        sessionId: string,
        binding: AcpBindingData,
        target: string,
      ) => Promise<boolean>
      classifyNamedBindingModelContinuation?: (
        store: AcpSidecar,
        sessionId: string,
        binding: AcpBindingData,
        target: string,
      ) => Promise<string>
    }
    const { acpCanonicalHash16, modeIntentBindingKey } = await import('../../../src/persistence/sidecar.ts')
    const cwd = fs.realpathSync.native(os.tmpdir())
    const sidecar = openSidecar()
    const store = sidecar.checkpoints!
    const { seam } = createMockSeam()
    const sessionIdentity = {}

    const adapter = new AcpProfileAdapter(
      'antigravity',
      () => ({
        name: 'Antigravity',
        command: 'agy',
        args: ['acp'],
        env: {},
        runtime: 'antigravity',
      }),
      { ok: true, seam },
      (sessionId) => ({
        id: sessionId,
        identity: sessionIdentity,
        workingDirectory: cwd,
        seq: 12,
        facts: initialSessionFacts(0),
      }),
      {
        begin: async () => {},
        settle: async () => {},
        read: async () => undefined,
      },
      undefined,
      () => {
        let currentId: string | undefined
        return {
          get acpSessionId() {
            return currentId
          },
          agentInfo: { name: 'Antigravity ACP Server', version: '1.0.0' },
          agentCapabilities: { loadSession: true, sessionCapabilities: { fork: {}, resume: {} } } as acp.AgentCapabilities,
          protocolVersion: 1,
          // Simulate cold-started `agy acp` defaulting to `gemini-4-neon` before convergeConfig runs!
          configOptions: [
            {
              type: 'select',
              id: 'model',
              name: 'Model',
              category: 'model',
              currentValue: 'gemini-4-neon',
              options: [
                { value: 'gemini-4-neon', name: 'Gemini 4 Neon' },
                { value: 'gemini-helium', name: 'Gemini Helium' },
              ],
            },
          ],
          start: async () => {
            currentId = UUID_LIVE_1
          },
          fork: async () => {
            currentId = UUID_WORK_A
            return { sessionId: UUID_WORK_A } as acp.ForkSessionResponse
          },
          restore: async (b) => {
            currentId = b.agentSessionId
            return 'resumed'
          },
          prompt: async () => ({ stopReason: 'end_turn' }),
          close: async () => {},
        }
      },
      sidecar,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      new Context(),
    )

    try {
      // Branch 1 completes 3 turns on `gemini-helium` at epoch 1.
      const branch1Epoch1 = makeBinding(UUID_LIVE_1, 3, cwd)
      await sidecar.append('s-cold-switch' as never, { kind: 'binding', data: branch1Epoch1 })
      await sidecar.recordManagedModelTurn(
        's-cold-switch' as never,
        acpCanonicalHash16(modeIntentBindingKey(branch1Epoch1)),
        {
          model: 'gemini-helium',
          ordinal: 3,
          used: 12_000,
          size: 1_048_576,
        },
      )
      await sidecar.writeModeIntent('s-cold-switch' as never, {
        bindingKey: modeIntentBindingKey(branch1Epoch1),
        modeId: 'code',
      })
      store.recordSettledTurnAndCheckpoint({
        dshSessionId: 's-cold-switch',
        liveAcpSessionId: UUID_LIVE_1,
        bindingPayload: JSON.stringify(makeBinding(UUID_LIVE_1, 1, cwd)),
        turnOrdinal: 1,
        provider: 'acp-antigravity',
        profileId: 'antigravity',
        checkpointAcpSessionId: UUID_CKPT_1,
      })
      store.anchorTurnPlacement({ sessionId: 's-cold-switch', placementId: 'p-1', turnOrdinal: 1 })
      store.upsertBranchBinding({
        dshSessionId: 's-cold-switch',
        tipPlacementId: 'p-3',
        acpSessionId: UUID_LIVE_1,
        bindingPayload: JSON.stringify(branch1Epoch1),
      })

      // Step 4 cold fork from p-1 checkpoint -> produces epoch 2 with committedPromptOrdinal === 0!
      const forkedBranch2 = await adapter.forkWorkingSessionFromCheckpoint(
        's-cold-switch',
        store.getCheckpointByAnchor('s-cold-switch', 'p-1')!,
      )
      expect(forkedBranch2.agentSessionId).toBe(UUID_WORK_A)
      expect(forkedBranch2.committedPromptOrdinal).toBe(0)
      expect((await sidecar.readModeIntent('s-cold-switch' as never))?.bindingKey).toBe(
        modeIntentBindingKey(forkedBranch2),
      )

      // Step 5 switchBranchTip back to Branch 1 (`p-3` -> UUID_LIVE_1, advancing to epoch 3 with ordinal 3)!
      const tipP3 = store.getBranchBinding('s-cold-switch', 'p-3')!
      const switched = await adapter.activateBranchTipBinding('s-cold-switch', tipP3)
      expect(switched).toBe(true)

      const activeLookup = await sidecar.readLatestBinding('s-cold-switch' as never)
      expect(activeLookup?.status).toBe('ok')
      const reboundBranch1 = (activeLookup as { status: 'ok'; binding: AcpBindingData }).binding
      expect(reboundBranch1.agentSessionId).toBe(UUID_LIVE_1)
      expect(reboundBranch1.bindingEpoch).toBeGreaterThan(branch1Epoch1.bindingEpoch)
      expect(reboundBranch1.committedPromptOrdinal).toBe(3)

      // Cold continuation check for `gemini-helium` MUST confirm the receipt (never ACP_MODEL_SWITCH_UNAVAILABLE)!
      expect(
        await feedbackMod.lastConfirmedBindingModel(sidecar, 's-cold-switch', reboundBranch1, 'gemini-helium'),
      ).toBe(true)
      if (feedbackMod.classifyNamedBindingModelContinuation) {
        expect(
          await feedbackMod.classifyNamedBindingModelContinuation(
            sidecar,
            's-cold-switch',
            reboundBranch1,
            'gemini-helium',
          ),
        ).toBe('receipt')
      }
      expect((await sidecar.readModeIntent('s-cold-switch' as never))?.bindingKey).toBe(
        modeIntentBindingKey(reboundBranch1),
      )

      // Bouncing to Branch 2 and back to Branch 1 a second time without prompting STILL preserves the receipt!
      store.upsertBranchBinding({
        dshSessionId: 's-cold-switch',
        tipPlacementId: 'p-branch-2',
        acpSessionId: UUID_WORK_A,
        bindingPayload: JSON.stringify(forkedBranch2),
      })
      await adapter.activateBranchTipBinding('s-cold-switch', store.getBranchBinding('s-cold-switch', 'p-branch-2')!)
      await adapter.activateBranchTipBinding('s-cold-switch', store.getBranchBinding('s-cold-switch', 'p-3')!)
      const activeLookup2 = await sidecar.readLatestBinding('s-cold-switch' as never)
      const reboundAgain = (activeLookup2 as { status: 'ok'; binding: AcpBindingData }).binding
      expect(
        await feedbackMod.lastConfirmedBindingModel(sidecar, 's-cold-switch', reboundAgain, 'gemini-helium'),
      ).toBe(true)
      if (feedbackMod.classifyNamedBindingModelContinuation) {
        expect(
          await feedbackMod.classifyNamedBindingModelContinuation(
            sidecar,
            's-cold-switch',
            reboundAgain,
            'gemini-helium',
          ),
        ).toBe('receipt')
      }
    } finally {
      await adapter.close()
    }
  })

  it('supersedes unconsumed non-human wakeup checkpoints without inflating turnOrdinal or evicting human checkpoints', () => {
    let clock = 1_700_000_000_000
    const sidecar = openSidecar(() => {
      clock += 1_000
      return clock
    })
    const store = sidecar.checkpoints!
    store.writePolicy({
      strategy: 'windowed',
      maxPerSession: 3,
      recentDenseCount: 2,
      ttlMs: null,
    })

    // Human Turn 1 -> checkpoint UUID_CKPT_1 (#1)
    const r1 = store.recordSettledTurnAndCheckpoint({
      dshSessionId: 's-wakeup',
      liveAcpSessionId: UUID_LIVE_1,
      bindingPayload: JSON.stringify(makeBinding(UUID_LIVE_1, 1)),
      turnOrdinal: 1,
      provider: 'acp-antigravity',
      profileId: 'antigravity',
      checkpointAcpSessionId: UUID_CKPT_1,
      supersedePreviousUnconsumed: false,
    })
    store.anchorTurnPlacement({ sessionId: 's-wakeup', placementId: 'p-human-1' })
    expect(r1.reclaimableSessionIds).toEqual([])

    // Human Turn 2 -> checkpoint UUID_CKPT_2 (#2), preserving UUID_CKPT_1 (#1)
    const r2 = store.recordSettledTurnAndCheckpoint({
      dshSessionId: 's-wakeup',
      liveAcpSessionId: UUID_LIVE_1,
      bindingPayload: JSON.stringify(makeBinding(UUID_LIVE_1, 2)),
      turnOrdinal: 2,
      provider: 'acp-antigravity',
      profileId: 'antigravity',
      checkpointAcpSessionId: UUID_CKPT_2,
      supersedePreviousUnconsumed: false,
    })
    store.anchorTurnPlacement({
      sessionId: 's-wakeup',
      placementId: 'p-human-2',
      previousTipPlacementId: 'p-human-1',
    })
    expect(r2.reclaimableSessionIds).toEqual([])

    // Non-human Subagent Wakeup #1 (no human user input between p-human-2 and p-wake-1):
    // supersedes UUID_CKPT_2 in place, reclaims UUID_CKPT_2, reuses turnOrdinal #2, and keeps UUID_CKPT_1!
    const rWake1 = store.recordSettledTurnAndCheckpoint({
      dshSessionId: 's-wakeup',
      liveAcpSessionId: UUID_LIVE_1,
      bindingPayload: JSON.stringify(makeBinding(UUID_LIVE_1, 3)),
      turnOrdinal: 3,
      provider: 'acp-antigravity',
      profileId: 'antigravity',
      checkpointAcpSessionId: UUID_CKPT_3,
      supersedePreviousUnconsumed: true,
    })
    store.anchorTurnPlacement({
      sessionId: 's-wakeup',
      placementId: 'p-wake-1',
      previousTipPlacementId: 'p-human-2',
    })
    expect(rWake1.reclaimableSessionIds).toEqual([UUID_CKPT_2])
    expect(rWake1.checkpoint?.turnOrdinal).toBe(2)

    // Non-human Subagent Wakeup #2: supersedes UUID_CKPT_3 -> UUID_CKPT_4, still #2, still only 2 rows in window!
    const rWake2 = store.recordSettledTurnAndCheckpoint({
      dshSessionId: 's-wakeup',
      liveAcpSessionId: UUID_LIVE_1,
      bindingPayload: JSON.stringify(makeBinding(UUID_LIVE_1, 4)),
      turnOrdinal: 3,
      provider: 'acp-antigravity',
      profileId: 'antigravity',
      checkpointAcpSessionId: UUID_CKPT_4,
      supersedePreviousUnconsumed: true,
    })
    store.anchorTurnPlacement({
      sessionId: 's-wakeup',
      placementId: 'p-wake-2',
      previousTipPlacementId: 'p-wake-1',
    })
    expect(rWake2.reclaimableSessionIds).toEqual([UUID_CKPT_3])
    expect(rWake2.checkpoint?.turnOrdinal).toBe(2)
    expect(
      store.listCheckpoints('s-wakeup').map((c) => ({
        uuid: c.checkpointAcpSessionId,
        anchor: c.anchorPlacementId,
        ordinal: c.turnOrdinal,
      })),
    ).toEqual([
      { uuid: UUID_CKPT_1, anchor: 'p-human-1', ordinal: 1 },
      { uuid: UUID_CKPT_4, anchor: 'p-wake-2', ordinal: 2 },
    ])

    // Human Turn 3 after wakeup chain: preserves UUID_CKPT_4 (backing Human Turn 3's user edit!) and records #3
    const r3 = store.recordSettledTurnAndCheckpoint({
      dshSessionId: 's-wakeup',
      liveAcpSessionId: UUID_LIVE_1,
      bindingPayload: JSON.stringify(makeBinding(UUID_LIVE_1, 5)),
      turnOrdinal: 3,
      provider: 'acp-antigravity',
      profileId: 'antigravity',
      checkpointAcpSessionId: UUID_SUB_CKPT,
      supersedePreviousUnconsumed: false,
    })
    store.anchorTurnPlacement({
      sessionId: 's-wakeup',
      placementId: 'p-human-3',
      previousTipPlacementId: 'p-wake-2',
    })
    expect(r3.reclaimableSessionIds).toEqual([])
    expect(store.listCheckpoints('s-wakeup').map((c) => c.turnOrdinal)).toEqual([1, 2, 3])

    // Guard: if bindingEpoch changed (e.g. user forked & switched back), supersedePreviousUnconsumed NEVER deletes across epochs!
    const bumpedEpochBinding = { ...makeBinding(UUID_LIVE_1, 6), generation: 3, bindingEpoch: 3 }
    const rEpochGuard = store.recordSettledTurnAndCheckpoint({
      dshSessionId: 's-wakeup',
      liveAcpSessionId: UUID_LIVE_1,
      bindingPayload: JSON.stringify(bumpedEpochBinding),
      turnOrdinal: 4,
      provider: 'acp-antigravity',
      profileId: 'antigravity',
      checkpointAcpSessionId: UUID_WORK_A,
      supersedePreviousUnconsumed: true,
    })
    expect(rEpochGuard.reclaimableSessionIds).not.toContain(UUID_SUB_CKPT)
    expect(store.getCheckpointByAnchor('s-wakeup', 'p-human-3')?.checkpointAcpSessionId).toBe(UUID_SUB_CKPT)
  })
})
