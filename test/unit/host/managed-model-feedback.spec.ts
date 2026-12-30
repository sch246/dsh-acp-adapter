import { realpathSync } from 'node:fs'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { RequestError } from '@agentclientprotocol/sdk'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { acpLaunchFingerprint, profileLaunchIdentityHash } from '../../../src/domain/session/launch-fingerprint.ts'
import { AcpClientError } from '../../../src/protocol/v1/errors.ts'
import { AcpPromptNotDispatchedError } from '../../../src/runtime/session/session-runtime.ts'
import {
  acpCanonicalHash16,
  createAcpSidecar,
  modeIntentBindingKey,
  type AcpBindingData,
  type AcpSidecar,
} from '../../../src/persistence/sidecar.ts'
import { acpOptionsSnapshotOf } from '../../../src/persistence/options-snapshot.ts'
import { AcpProfileAdapter } from '../../../src/host/composition/profile-adapter.ts'
import { SessionId } from '@deepseek-ai/dsh-session'
import { createUserMessage, markAgentLoopRequest, type GenerateOptions } from '@deepseek-ai/dsh-llm'
import { NamedModelSteps } from '../../../src/host/composition/named-model-compaction.ts'
import type { AcpProfileRuntime } from '../../../src/host/composition/profile-adapter.ts'
import { DispatchLedger } from '../../../src/runtime/session/dispatch-ledger.ts'
import { withSessionFacts } from '../../support/session-facts.ts'
import {
  assertManagedModelImageInput,
  canContinueNamedBindingModel,
  clearManagedModelDeliveryFailure,
  ManagedModelTurnObservation,
  lastConfirmedBindingModel,
  matchedManagedContextUsage,
  readManagedModelFeedback,
} from '../../../src/host/composition/managed-model-feedback.ts'

const a = 'local/a'
const b = 'local/b'
const models = new Set([a, b])
const config = {
  name: 'Local',
  command: 'opencode',
  args: ['acp'],
  env: {
    OPENCODE_CONFIG_CONTENT: JSON.stringify({
      provider: {
        local: {
          models: {
            a: { limit: { context: 32000 } },
            b: { limit: { context: 12000 }, modalities: { input: ['text'] } },
          },
        },
      },
    }),
  },
}
const binding: AcpBindingData = {
  provider: 'acp-local',
  profileId: 'local',
  agentSessionId: 'remote-id',
  canonicalCwd: realpathSync.native(process.cwd()),
  agent: { name: 'OpenCode' },
  protocolVersion: 1,
  generation: 1,
  bindingEpoch: 1,
  committedPromptOrdinal: 1,
  establishedAt: 1,
  dshCommittedSeq: 2,
  historyBaseSeq: 0,
  capabilityHash: 'hash',
  configHash: 'hash',
  launchFingerprint: acpLaunchFingerprint({ profileId: 'local', config }),
}
let root: string
let store: AcpSidecar
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'managed-model-feedback-'))
  store = createAcpSidecar({ root })
})
afterEach(async () => {
  await store.dispose()
  await rm(root, { recursive: true, force: true })
})
function usage(model: string, used: number, size: number, sessionId = binding.agentSessionId) {
  const turn = new ManagedModelTurnObservation(model, binding.agentSessionId)
  turn.observe({ sessionId, update: { sessionUpdate: 'usage_update', used, size } }, model)
  return turn
}

it('restores only the last successful model at the exact binding head with settled delivery', async () => {
  await usage(a, 100, 32000).commit(store, 's', binding, a)
  expect(await lastConfirmedBindingModel(store, 's', binding, a)).toBe(true)
  expect(await lastConfirmedBindingModel(store, 's', binding, b)).toBe(false)
  expect(await lastConfirmedBindingModel(store, 's', { ...binding, committedPromptOrdinal: 2 }, a)).toBe(false)
  expect(await lastConfirmedBindingModel(store, 's', { ...binding, bindingEpoch: 2 }, a)).toBe(false)
  await store.beginDispatch({
    dshSessionId: 's',
    key: 'pending',
    provider: binding.provider,
    model: b,
    state: 'dispatch-uncertain',
    createdAt: 1,
  })
  expect(await lastConfirmedBindingModel(store, 's', binding, a)).toBe(false)
  await store.clearDispatch(SessionId('s'), 'pending')
  await new ManagedModelTurnObservation(b, binding.agentSessionId).recordFailure(store, 's', {
    ...binding,
    committedPromptOrdinal: 2,
  })
  expect(await lastConfirmedBindingModel(store, 's', binding, a)).toBe(false)
})

it('can reselect the cancelled CodeBuddy model on its original binding without reporting a successful answer or usage', async () => {
  const cancelled = { ...binding, agent: {}, profileId: 'codebuddy', provider: 'acp-codebuddy' }
  const observe = usage(a, 100, 32000)
  await observe.commit(store, 's', cancelled, a, 'cancelled')
  expect(await lastConfirmedBindingModel(store, 's', cancelled, a)).toBe(true)
  expect(await readManagedModelFeedback(store, 's', cancelled)).toEqual({})
  expect(await lastConfirmedBindingModel(store, 's', cancelled, b)).toBe(false)
  expect(await lastConfirmedBindingModel(store, 's', { ...cancelled, bindingEpoch: 2 }, a)).toBe(false)

  const later = { ...cancelled, committedPromptOrdinal: 2 }
  await observe.commit(store, 's', later, b, 'cancelled')
  expect(await lastConfirmedBindingModel(store, 's', later, a)).toBe(false)
  await observe.commit(store, 's', later, a, 'cancelled')
  expect(await lastConfirmedBindingModel(store, 's', cancelled, a)).toBe(false)
  await store.beginDispatch({
    dshSessionId: 's',
    key: 'uncertain',
    provider: cancelled.provider,
    model: a,
    state: 'dispatch-uncertain',
    createdAt: 1,
  })
  expect(await lastConfirmedBindingModel(store, 's', later, a)).toBe(false)
})

it.each(['completed', 'cancelled'] as const)(
  'rejects a %s receipt and another model’s cancellation at the same ordinal',
  async (outcome) => {
    await usage(a, 100, 32000).commit(store, 's', binding, a, outcome)
    await usage(b, 80, 12000).commit(store, 's', binding, b, 'cancelled')
    expect(await lastConfirmedBindingModel(store, 's', binding, a)).toBe(false)
    expect(await lastConfirmedBindingModel(store, 's', binding, b)).toBe(false)
  },
)

it('recovers a legacy picker label from the bound receipt and suppresses it for an uncertain dispatch or delivery', async () => {
  const id = SessionId('old-session')
  await store.append(id, { kind: 'binding', data: binding })
  await store.changeManagedModelIntent(id, {
    bindingKey: modeIntentBindingKey(binding),
    optionId: 'models',
    target: b,
    confirmed: true,
  })
  await store.writeOptionSnapshot(
    id,
    acpOptionsSnapshotOf(
      [
        {
          type: 'select',
          id: 'models',
          category: 'model',
          name: 'Model',
          currentValue: b,
          options: [{ value: b, name: 'B' }],
        },
      ],
      undefined,
      'hash',
      1,
    ),
  )
  let workingDirectory = process.cwd()
  const adapter = new AcpProfileAdapter(
    'local',
    () => config,
    { ok: false, message: 'no process in this test' },
    () => ({ workingDirectory }) as never,
    {} as never,
    undefined,
    undefined,
    store,
  )
  try {
    expect(await adapter.confirmedLegacyModel(id, 'acp-local')).toBe(b)
    workingDirectory = root
    expect(await adapter.confirmedLegacyModel(id, 'acp-local')).toBeUndefined()
    workingDirectory = process.cwd()
    await store.beginDispatch({
      key: 'sending',
      provider: 'acp-local',
      model: b,
      dshSessionId: id,
      state: 'dispatch-uncertain',
      createdAt: 1,
    })
    expect(await adapter.confirmedLegacyModel(id, 'acp-local')).toBeUndefined()
    await store.clearDispatch(id, 'sending')
    await new ManagedModelTurnObservation(b, binding.agentSessionId).recordFailure(store, id, {
      ...binding,
      committedPromptOrdinal: 2,
    })
    expect(await adapter.confirmedLegacyModel(id, 'acp-local')).toBeUndefined()
  } finally {
    await adapter.close()
  }
})

it('warns on a first switch using a corroborated inline model limit, without exposing the previous usage on B', async () => {
  await usage(a, 16280, 32000).commit(store, 's', binding, a)
  const feedback = await readManagedModelFeedback(store, 's', binding, config, models)
  expect(feedback).toMatchObject({
    lastSuccessfulModel: a,
    capacityRisks: [{ model: b, lastUsed: 16280, targetSize: 12000 }],
  })
  const reading = { used: 16280, size: 32000, percent: 50.9, cost: null }
  expect(matchedManagedContextUsage(reading, b, feedback)).toBeNull()
  expect(matchedManagedContextUsage(reading, a, feedback)).toEqual(reading)
  expect(
    matchedManagedContextUsage({ ...reading, cost: { amount: 42, currency: 'USD' } }, a, feedback)?.cost,
  ).toBeNull()
  expect(matchedManagedContextUsage({ ...reading, size: 9000 }, a, feedback)).toBeNull()
  expect((await readManagedModelFeedback(store, 's', binding, config, new Set([a]))).capacityRisks).toBeUndefined()
  const changedConfig = { ...config, env: { OPENCODE_CONFIG_CONTENT: config.env.OPENCODE_CONFIG_CONTENT + ' ' } }
  expect((await readManagedModelFeedback(store, 's', binding, changedConfig, models)).capacityRisks).toBeUndefined()
  expect(
    (await readManagedModelFeedback(store, 's', binding, { ...config, command: 'other-server' }, models)).capacityRisks,
  ).toBeUndefined()
  await usage(a, 16280, 25600).commit(store, 's', { ...binding, committedPromptOrdinal: 2 }, a)
  expect((await readManagedModelFeedback(store, 's', binding, config, models)).capacityRisks).toBeUndefined()
})

it('retains the last successful model after reopening and trusts previously observed windows only inside the same binding', async () => {
  await usage(b, 200, 12000).commit(store, 's', binding, b)
  await usage(a, 14000, 32000).commit(store, 's', { ...binding, committedPromptOrdinal: 2 }, a)
  await store.dispose()
  store = createAcpSidecar({ root })
  expect(await readManagedModelFeedback(store, 's', binding)).toMatchObject({
    lastSuccessfulModel: a,
    capacityRisks: [{ model: b, lastUsed: 14000, targetSize: 12000 }],
  })
  expect(await readManagedModelFeedback(store, 's', { ...binding, bindingEpoch: 2 })).toEqual({})
  // No occupancy update was observed in this new B prompt.
  await new ManagedModelTurnObservation(b, binding.agentSessionId).commit(
    store,
    's',
    { ...binding, committedPromptOrdinal: 3 },
    b,
  )
  expect(await readManagedModelFeedback(store, 's', binding)).toEqual({ lastSuccessfulModel: b })
  await usage(a, 16000, 32000).commit(store, 's', { ...binding, committedPromptOrdinal: 4 }, a)
  expect((await readManagedModelFeedback(store, 's', binding)).capacityRisks).toEqual([
    { model: b, lastUsed: 16000, targetSize: 12000 },
  ])
})

it('keeps an already dispatched failure separate from the previous successful model through reload and explicit recovery', async () => {
  const failed = new ManagedModelTurnObservation(b, binding.agentSessionId)
  await failed.recordFailure(store, 's', binding)
  expect(await readManagedModelFeedback(store, 's', binding)).toEqual({ possiblyDelivered: true })
  await usage(a, 100, 32000).commit(store, 's', { ...binding, committedPromptOrdinal: 2 }, a)
  await failed.recordFailure(store, 's', { ...binding, committedPromptOrdinal: 3 })
  await store.dispose()
  store = createAcpSidecar({ root })
  expect(await readManagedModelFeedback(store, 's', binding)).toMatchObject({
    lastSuccessfulModel: a,
    possiblyDelivered: true,
  })
  await clearManagedModelDeliveryFailure(store, 's', { ...binding, committedPromptOrdinal: 2 })
  expect((await readManagedModelFeedback(store, 's', binding)).possiblyDelivered).toBe(true)
  await clearManagedModelDeliveryFailure(store, 's', { ...binding, committedPromptOrdinal: 3 })
  await failed.recordFailure(store, 's', { ...binding, committedPromptOrdinal: 3 })
  await clearManagedModelDeliveryFailure(store, 's', { ...binding, committedPromptOrdinal: 1 })
  expect((await readManagedModelFeedback(store, 's', binding)).possiblyDelivered).toBeUndefined()
  expect((await readManagedModelFeedback(store, 's', binding)).lastSuccessfulModel).toBe(a)
})

it('ignores usage from child sessions and discards outcomes whose actual model changed in flight', async () => {
  await usage(a, 14000, 32000, 'child').commit(store, 's', binding, a)
  expect(await readManagedModelFeedback(store, 's', binding)).toEqual({ lastSuccessfulModel: a })
  const drift = usage(b, 13000, 32000)
  drift.observe(
    { sessionId: binding.agentSessionId, update: { sessionUpdate: 'config_option_update', configOptions: [] } },
    a,
  )
  await drift.commit(store, 's', { ...binding, committedPromptOrdinal: 2 }, b)
  await usage(b, 100, 12000).commit(store, 's', { ...binding, agentSessionId: 'other' }, b)
  expect(await readManagedModelFeedback(store, 's', binding)).toEqual({ lastSuccessfulModel: a })
})

it('validates image input on the actual connection and the bound OpenCode model before sending', () => {
  const image = [{ type: 'image' as const, data: 'AA==', mimeType: 'image/png' }]
  expect(() => assertManagedModelImageInput(binding, config, b, true, image)).toThrow(/attached image/)
  expect(() => assertManagedModelImageInput(binding, config, a, false, image)).toThrow(/attached image/)
  expect(() => assertManagedModelImageInput(binding, config, a, true, image)).not.toThrow()
  expect(() => assertManagedModelImageInput(binding, config, b, false, [{ type: 'text', text: 'hello' }])).not.toThrow()
})

it('corroborates named-model cold-resume continuations when managed_model_turns is missing or behind a cancelled turn, while failing closed on conflicts', async () => {
  const sid = SessionId('named-cont')
  const writeModelSnapshot = async (
    targetSid: SessionId,
    modelValue: string,
    updatedAt = 200,
    fingerprint = 'hash',
  ) => {
    await store.writeOptionSnapshot(
      targetSid,
      acpOptionsSnapshotOf(
        [
          {
            type: 'select',
            id: 'model',
            category: 'model',
            name: 'Model',
            currentValue: modelValue,
            options: [
              { value: a, name: 'A' },
              { value: b, name: 'B' },
            ],
          },
        ],
        undefined,
        fingerprint,
        updatedAt,
      ),
    )
  }

  // 1. Legacy binding with zero managed_model_turns: corroborated by option_snapshots + settled dispatch
  const legacyBinding: AcpBindingData = { ...binding, establishedAt: 100, committedPromptOrdinal: 5 }
  await writeModelSnapshot(sid, b, 200, 'hash')
  await store.beginDispatch({
    dshSessionId: sid,
    key: 'd-1',
    provider: legacyBinding.provider,
    model: b,
    state: 'dispatch-uncertain',
    createdAt: 150,
  })
  // Uncertain dispatch MUST fail closed
  expect(await canContinueNamedBindingModel(store, sid, legacyBinding, b, 'hash')).toBe(false)
  await store.settleDispatch(sid, 'd-1', 200)
  // Settled dispatch + matching snapshot + matching fingerprint -> allowed for b, rejected for a
  expect(await canContinueNamedBindingModel(store, sid, legacyBinding, b, 'hash')).toBe(true)
  expect(await canContinueNamedBindingModel(store, sid, legacyBinding, a, 'hash')).toBe(false)
  // Fingerprint mismatch MUST fail closed
  expect(await canContinueNamedBindingModel(store, sid, legacyBinding, b, 'other-hash')).toBe(false)
  // Snapshot older than binding.establishedAt MUST fail closed
  await writeModelSnapshot(sid, b, 99, 'hash')
  expect(await canContinueNamedBindingModel(store, sid, legacyBinding, b, 'hash')).toBe(false)
  await writeModelSnapshot(sid, b, 200, 'hash')
  // Zero ordinal binding fails closed
  expect(await canContinueNamedBindingModel(store, sid, { ...legacyBinding, committedPromptOrdinal: 0 }, b, 'hash')).toBe(false)
  // Dispatch older than binding.establishedAt fails closed (stale dispatch from prior epoch)
  expect(await canContinueNamedBindingModel(store, sid, { ...legacyBinding, establishedAt: 300 }, b, 'hash')).toBe(false)
  // Provider mismatch fails closed
  expect(await canContinueNamedBindingModel(store, sid, { ...legacyBinding, provider: 'acp-other' }, b, 'hash')).toBe(false)

  // 2. Previous completed turn at ordinal 4, cancelled turn advanced head to 5 without a cancelled_ordinal row
  await usage(b, 100, 12000).commit(store, sid, { ...legacyBinding, committedPromptOrdinal: 4 }, b)
  expect(await lastConfirmedBindingModel(store, sid, legacyBinding, b)).toBe(false)
  expect(await canContinueNamedBindingModel(store, sid, legacyBinding, b, 'hash')).toBe(true)

  // 3. Conflicting model confirmed at head MUST fail closed even if snapshot/dispatch match target
  await usage(a, 100, 32000).commit(store, sid, legacyBinding, a)
  expect(await canContinueNamedBindingModel(store, sid, legacyBinding, b, 'hash')).toBe(false)
  // Exact match for a at head succeeds via fast path
  expect(await canContinueNamedBindingModel(store, sid, legacyBinding, a, 'hash')).toBe(true)

  // 4. Delivery failure at or after head MUST fail closed (even after UI failure acknowledgement!)
  const laterBinding: AcpBindingData = { ...legacyBinding, committedPromptOrdinal: 6 }
  await store.beginDispatch({
    dshSessionId: sid,
    key: 'd-2',
    provider: laterBinding.provider,
    model: b,
    state: 'dispatch-uncertain',
    createdAt: 250,
    provenance: {
      turn: 1,
      step: 0,
      startSeq: 1,
      endSeq: null,
      anchorMessageId: 'm1',
      acceptedMessageIds: ['m1'],
      confirmedAgentModel: b,
    },
  })
  await store.settleDispatch(sid, 'd-2', 260)
  await writeModelSnapshot(sid, b, 260, 'hash')
  await new ManagedModelTurnObservation(b, laterBinding.agentSessionId).recordFailure(store, sid, laterBinding)
  expect(await canContinueNamedBindingModel(store, sid, laterBinding, b, 'hash')).toBe(false)
  // Acknowledging the failure for UI feedback MUST NOT reopen legacy fallback at head=6
  await clearManagedModelDeliveryFailure(store, sid, laterBinding)
  expect(await canContinueNamedBindingModel(store, sid, laterBinding, b, 'hash')).toBe(false)

  // 5. Mid-turn model drift (B -> A -> B) MUST record ambiguous_ordinal and block legacy fallback
  const sidDrift = SessionId('named-cont-drift')
  const driftBinding: AcpBindingData = { ...legacyBinding, committedPromptOrdinal: 7 }
  await writeModelSnapshot(sidDrift, b, 300, 'hash')
  await store.beginDispatch({
    dshSessionId: sidDrift,
    key: 'd-drift',
    provider: driftBinding.provider,
    model: b,
    state: 'dispatch-uncertain',
    createdAt: 290,
  })
  await store.settleDispatch(sidDrift, 'd-drift', 300)
  const driftObs = new ManagedModelTurnObservation(b, driftBinding.agentSessionId)
  driftObs.observe(
    { sessionId: driftBinding.agentSessionId, update: { sessionUpdate: 'config_option_update', configOptions: [] } },
    a,
  )
  driftObs.observe(
    { sessionId: driftBinding.agentSessionId, update: { sessionUpdate: 'config_option_update', configOptions: [] } },
    b,
  )
  await driftObs.commit(store, sidDrift, driftBinding, b, 'completed')
  expect(await readManagedModelFeedback(store, sidDrift, driftBinding)).toEqual({})
  expect(await lastConfirmedBindingModel(store, sidDrift, driftBinding, b)).toBe(false)
  expect(await canContinueNamedBindingModel(store, sidDrift, driftBinding, b, 'hash')).toBe(false)

  // 5b. Failure after mid-turn drift STILL persists failure_ordinal and fails closed
  const sidDriftFail = SessionId('named-cont-drift-fail')
  await writeModelSnapshot(sidDriftFail, b, 300, 'hash')
  await store.beginDispatch({
    dshSessionId: sidDriftFail,
    key: 'd-drift-fail',
    provider: driftBinding.provider,
    model: b,
    state: 'dispatch-uncertain',
    createdAt: 290,
  })
  await store.settleDispatch(sidDriftFail, 'd-drift-fail', 300)
  const driftFailObs = new ManagedModelTurnObservation(b, driftBinding.agentSessionId)
  driftFailObs.observe(
    { sessionId: driftBinding.agentSessionId, update: { sessionUpdate: 'config_option_update', configOptions: [] } },
    a,
  )
  await driftFailObs.recordFailure(store, sidDriftFail, driftBinding)
  expect(await readManagedModelFeedback(store, sidDriftFail, driftBinding)).toEqual({ possiblyDelivered: true })
  expect(await canContinueNamedBindingModel(store, sidDriftFail, driftBinding, b, 'hash')).toBe(false)

  // 6. Conflicting confirmedAgentModel in provenance fails closed
  const sid2 = SessionId('named-cont-prov')
  await writeModelSnapshot(sid2, b, 200, 'hash')
  await store.beginDispatch({
    dshSessionId: sid2,
    key: 'd-prov',
    provider: legacyBinding.provider,
    model: b,
    state: 'dispatch-uncertain',
    createdAt: 150,
    provenance: {
      turn: 1,
      step: 0,
      startSeq: 1,
      endSeq: null,
      anchorMessageId: 'm1',
      acceptedMessageIds: ['m1'],
      confirmedAgentModel: a,
    },
  })
  await store.settleDispatch(sid2, 'd-prov', 160)
  expect(await canContinueNamedBindingModel(store, sid2, legacyBinding, b, 'hash')).toBe(false)

  // 6b. Corrupt provenance JSON fails closed (distinguished from NULL provenance)
  const sidCorrupt = SessionId('named-cont-corrupt-prov')
  await writeModelSnapshot(sidCorrupt, b, 200, 'hash')
  await store.beginDispatch({
    dshSessionId: sidCorrupt,
    key: 'd-corrupt',
    provider: legacyBinding.provider,
    model: b,
    state: 'dispatch-uncertain',
    createdAt: 150,
  })
  await store.settleDispatch(sidCorrupt, 'd-corrupt', 160)
  const rawDb = new DatabaseSync(join(root, 'sidecar.sqlite'))
  try {
    rawDb.prepare('UPDATE dispatch_ledger SET provenance = ? WHERE dsh_session_id = ?').run('{not-valid-json', sidCorrupt)
  } finally {
    rawDb.close()
  }
  const corruptDispatch = await store.readLatestDispatch(sidCorrupt)
  expect(corruptDispatch?.provenanceCorrupt).toBe(true)
  expect(await canContinueNamedBindingModel(store, sidCorrupt, legacyBinding, b, 'hash')).toBe(false)

  // 7. Conflicting managed_model_intents on the same binding fails closed
  const sid3 = SessionId('named-cont-intent')
  await writeModelSnapshot(sid3, b, 200, 'hash')
  await store.beginDispatch({
    dshSessionId: sid3,
    key: 'd-intent',
    provider: legacyBinding.provider,
    model: b,
    state: 'dispatch-uncertain',
    createdAt: 150,
  })
  await store.settleDispatch(sid3, 'd-intent', 160)
  await store.changeManagedModelIntent(sid3, {
    bindingKey: modeIntentBindingKey(legacyBinding),
    optionId: 'model',
    target: a,
    confirmed: true,
  })
  expect(await canContinueNamedBindingModel(store, sid3, legacyBinding, b, 'hash')).toBe(false)
})

it('commits cancelled_ordinal on non-CodeBuddy cancelled turns and resumes named non-default models cleanly after cold restart', async () => {
  const sid = SessionId('cancelled-then-cold-resume')
  const msg1 = createUserMessage({ content: [{ type: 'text', text: 'turn 1' }], source: { kind: 'user' } })
  const msg2 = createUserMessage({ content: [{ type: 'text', text: 'turn 2' }], source: { kind: 'user' } })
  const events: Array<{ type: string; seq: number; data: unknown }> = [
    { type: 'turn/start', seq: 0, data: { turn: 1 } },
    { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
    { type: 'user/message', seq: 2, data: msg1 },
  ]
  const identity = { requestHeader: () => ({ config: { provider: 'acp-local', model: b } }) }
  const liveSession = withSessionFacts({
    id: sid,
    identity,
    workingDirectory: process.cwd(),
    header: { cwd: process.cwd() },
    inheritedEventCount: 0,
    committedNamedModel: (provider: string) => provider === 'acp-local',
    requestHeader: () => ({ config: { provider: 'acp-local', model: b } }),
    snapshotEvents: () => events as never,
  })
  const namedSteps = new NamedModelSteps()
  const setCalls: Array<[string, string | boolean]> = []
  let runtimeCount = 0
  const ledger = new DispatchLedger({
    begin: (record, interrupted) => store.beginDispatch(record, interrupted),
    settle: (sessionId, key) => store.settleDispatch(SessionId(sessionId), key),
    read: (sessionId, key) => store.readDispatch(SessionId(sessionId), key),
  })
  const makeRuntime = (): AcpProfileRuntime => {
    const idx = ++runtimeCount
    let currentModel = a // Fresh cold connection always reports default model `a`
    return {
      acpSessionId: 'remote-cancel-session',
      agentInfo: { name: 'OpenCode', version: '1.0' },
      agentCapabilities: { loadSession: true },
      protocolVersion: 1,
      get configOptions() {
        return [
          {
            id: 'model',
            name: 'Model',
            type: 'select' as const,
            category: 'model',
            currentValue: currentModel,
            options: [
              { value: a, name: 'A' },
              { value: b, name: 'B' },
            ],
          },
        ]
      },
      get cancelledSessionRefreshPending() {
        return false
      },
      initialize: async () => undefined,
      start: async () => undefined,
      restore: async () => 'loaded',
      setConfigOption: async (id, value) => {
        setCalls.push([id, value])
        if (id === 'model') currentModel = String(value)
      },
      prompt: async (_content, onUpdate) => {
        if (idx === 1) {
          return { stopReason: 'cancelled' } as never
        }
        onUpdate({
          sessionId: 'remote-cancel-session',
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'resumed ok' } },
        } as never)
        return { stopReason: 'end_turn' } as never
      },
      close: async () => undefined,
    }
  }
  const makeAdapter = () =>
    new AcpProfileAdapter(
      'local',
      () => config,
      { ok: true, seam: undefined as never },
      (id) => (id === sid ? (liveSession as never) : undefined),
      ledger,
      () =>
        ({
          listModels: async () => [
            { id: a, name: 'A', provider: 'acp-local' },
            { id: b, name: 'B', provider: 'acp-local' },
          ],
          probeSnapshot: () => ({
            result: {
              kind: 'ok',
              agentInfo: { name: 'OpenCode', version: '1.0' },
              agentCapabilities: { loadSession: true },
              configOptions: [
                {
                  id: 'model',
                  name: 'Model',
                  type: 'select',
                  category: 'model',
                  currentValue: a,
                  options: [
                    { value: a, name: 'A' },
                    { value: b, name: 'B' },
                  ],
                },
              ],
            },
          }),
          lastProbeCapabilities: () => ({ loadSession: true }),
        }) as never,
      makeRuntime,
      store,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      namedSteps,
    )
  const adapter1 = makeAdapter()
  expect(adapter1.supportsNamedModelSwitch('acp-local')).toBe(true)
  try {
    // Turn 1: non-default named model `b` ends with `stopReason: 'cancelled'` (e.g. user Stop on Antigravity/OpenCode)
    const ac1 = new AbortController()
    const req1: GenerateOptions = markAgentLoopRequest({
      provider: 'acp-local',
      model: b,
      sessionId: sid,
      messages: [msg1],
      signal: ac1.signal,
    })
    const prepared1 = await adapter1.prepareCall('acp-local', b, ac1.signal)
    for await (const _ of prepared1.stream(req1)) {
      /* drain */
    }
    const afterTurn1 = await store.readLatestBinding(sid)
    expect(afterTurn1?.status).toBe('ok')
    if (afterTurn1?.status !== 'ok') throw new Error('expected binding')
    expect(afterTurn1.binding.committedPromptOrdinal).toBe(1)
    // cancelled_ordinal MUST match committedPromptOrdinal even when cancelledSessionRefreshPending === false
    expect(await lastConfirmedBindingModel(store, sid, afterTurn1.binding, b)).toBe(true)
  } finally {
    await adapter1.close()
  }

  // Simulate true cold DSH restart with a fresh adapter instance and fresh runtime reporting default model `a`
  const adapter2 = makeAdapter()
  try {
    events.push(
      { type: 'turn/end', seq: 3, data: { reason: { kind: 'aborted' } } },
      { type: 'turn/start', seq: 4, data: { turn: 2 } },
      { type: 'step/start', seq: 5, data: { turn: 2, step: 0 } },
      { type: 'user/message', seq: 6, data: msg2 },
    )
    const ac2 = new AbortController()
    namedSteps.begin(ac2.signal, { session: identity } as never, 2, 0, { provider: 'acp-local', model: b }, 'continuation')
    const req2: GenerateOptions = markAgentLoopRequest({
      provider: 'acp-local',
      model: b,
      sessionId: sid,
      messages: [msg2],
      signal: ac2.signal,
    })
    const prepared2 = await adapter2.prepareCall('acp-local', b, ac2.signal)
    const chunks2: unknown[] = []
    for await (const chunk of prepared2.stream(req2)) chunks2.push(chunk)
    expect(chunks2.at(-1)).toMatchObject({ type: 'finish', reason: { kind: 'stop' } })
    expect(runtimeCount).toBe(2)
    expect(setCalls).toEqual([
      ['model', b],
      ['model', b],
    ])
  } finally {
    await adapter2.close()
  }
})

it('preserves legacy binding recovery evidence when a first cold resume aborts before dispatch (AcpPromptNotDispatchedError)', async () => {
  const sid = SessionId('legacy-pre-dispatch-abort')
  const msg1 = createUserMessage({ content: [{ type: 'text', text: 'turn 1' }], source: { kind: 'user' } })
  const msg2 = createUserMessage({ content: [{ type: 'text', text: 'turn 2' }], source: { kind: 'user' } })
  const events: Array<{ type: string; seq: number; data: unknown }> = [
    { type: 'turn/start', seq: 0, data: { turn: 1 } },
    { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
    { type: 'user/message', seq: 2, data: msg1 },
    { type: 'turn/end', seq: 3, data: { reason: { kind: 'stop' } } },
    { type: 'turn/start', seq: 4, data: { turn: 2 } },
    { type: 'step/start', seq: 5, data: { turn: 2, step: 0 } },
    { type: 'user/message', seq: 6, data: msg2 },
  ]
  const identity = { requestHeader: () => ({ config: { provider: 'acp-local', model: b } }) }
  const liveSession = withSessionFacts({
    id: sid,
    identity,
    workingDirectory: process.cwd(),
    header: { cwd: process.cwd() },
    inheritedEventCount: 0,
    committedNamedModel: (provider: string) => provider === 'acp-local',
    requestHeader: () => ({ config: { provider: 'acp-local', model: b } }),
    snapshotEvents: () => events as never,
  })
  const legacyBinding: AcpBindingData = {
    ...binding,
    agentSessionId: 'legacy-remote-id',
    establishedAt: 100,
    committedPromptOrdinal: 1,
    dshCommittedSeq: 3,
  }
  await store.append(sid, { kind: 'binding', data: legacyBinding, time: 100 })
  await store.writeOptionSnapshot(
    sid,
    acpOptionsSnapshotOf(
      [
        {
          type: 'select',
          id: 'model',
          category: 'model',
          name: 'Model',
          currentValue: b,
          options: [
            { value: a, name: 'A' },
            { value: b, name: 'B' },
          ],
        },
      ],
      undefined,
      profileLaunchIdentityHash('local', config),
      150,
    ),
  )
  await store.beginDispatch({
    dshSessionId: sid,
    key: 'legacy-d1',
    provider: 'acp-local',
    model: b,
    state: 'dispatch-uncertain',
    createdAt: 120,
  })
  await store.settleDispatch(sid, 'legacy-d1', 150)

  const namedSteps = new NamedModelSteps()
  const ledger = new DispatchLedger({
    begin: (record, interrupted) => store.beginDispatch(record, interrupted),
    settle: (sessionId, key) => store.settleDispatch(SessionId(sessionId), key),
    read: (sessionId, key) => store.readDispatch(SessionId(sessionId), key),
  })
  let runtimeCount = 0
  const makeRuntime = (): AcpProfileRuntime => {
    const idx = ++runtimeCount
    let currentModel = a
    return {
      acpSessionId: 'legacy-remote-id',
      agentInfo: { name: 'OpenCode', version: '1.0' },
      agentCapabilities: { loadSession: true },
      protocolVersion: 1,
      get configOptions() {
        return [
          {
            id: 'model',
            name: 'Model',
            type: 'select' as const,
            category: 'model',
            currentValue: currentModel,
            options: [
              { value: a, name: 'A' },
              { value: b, name: 'B' },
            ],
          },
        ]
      },
      initialize: async () => undefined,
      start: async () => undefined,
      restore: async () => 'loaded',
      setConfigOption: async (id, value) => {
        if (id === 'model') currentModel = String(value)
      },
      prompt: async (_content, onUpdate) => {
        if (idx === 1) {
          // Simulate Stop / connection abort occurring AFTER beginDispatch wiped old dispatch_ledger
          // and BEFORE the prompt actually crossed the RPC boundary.
          throw new AcpPromptNotDispatchedError(true)
        }
        onUpdate({
          sessionId: 'legacy-remote-id',
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'second cold resume ok' } },
        } as never)
        return { stopReason: 'end_turn' } as never
      },
      close: async () => undefined,
    }
  }
  const makeAdapter = () =>
    new AcpProfileAdapter(
      'local',
      () => config,
      { ok: true, seam: undefined as never },
      (id) => (id === sid ? (liveSession as never) : undefined),
      ledger,
      () =>
        ({
          listModels: async () => [
            { id: a, name: 'A', provider: 'acp-local' },
            { id: b, name: 'B', provider: 'acp-local' },
          ],
          probeSnapshot: () => ({
            result: {
              kind: 'ok',
              agentInfo: { name: 'OpenCode', version: '1.0' },
              agentCapabilities: { loadSession: true },
              configOptions: [
                {
                  id: 'model',
                  name: 'Model',
                  type: 'select',
                  category: 'model',
                  currentValue: a,
                  options: [
                    { value: a, name: 'A' },
                    { value: b, name: 'B' },
                  ],
                },
              ],
            },
          }),
          lastProbeCapabilities: () => ({ loadSession: true }),
        }) as never,
      makeRuntime,
      store,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      namedSteps,
    )

  // First cold resume: aborts pre-dispatch (dispatch_ledger wiped and new guard cleared)
  const adapter1 = makeAdapter()
  try {
    const ac1 = new AbortController()
    namedSteps.begin(ac1.signal, { session: identity } as never, 2, 0, { provider: 'acp-local', model: b }, 'continuation')
    const req1: GenerateOptions = markAgentLoopRequest({
      provider: 'acp-local',
      model: b,
      sessionId: sid,
      messages: [msg2],
      signal: ac1.signal,
    })
    const prepared1 = await adapter1.prepareCall('acp-local', b, ac1.signal)
    const chunks1: unknown[] = []
    for await (const chunk of prepared1.stream(req1)) chunks1.push(chunk)
    expect(chunks1.at(-1)).toMatchObject({ type: 'finish', reason: { kind: 'aborted' } })
    // Verify dispatch_ledger is now completely empty, yet promoted receipt survives!
    expect(await store.readLatestDispatch(sid)).toBeUndefined()
    expect(await lastConfirmedBindingModel(store, sid, legacyBinding, b)).toBe(true)
    expect(await readManagedModelFeedback(store, sid, legacyBinding)).toEqual({})
  } finally {
    await adapter1.close()
  }

  // Second cold resume: MUST still succeed cleanly on default-A fresh runtime!
  const adapter2 = makeAdapter()
  try {
    const ac2 = new AbortController()
    namedSteps.begin(ac2.signal, { session: identity } as never, 2, 0, { provider: 'acp-local', model: b }, 'continuation')
    const req2: GenerateOptions = markAgentLoopRequest({
      provider: 'acp-local',
      model: b,
      sessionId: sid,
      messages: [msg2],
      signal: ac2.signal,
    })
    const prepared2 = await adapter2.prepareCall('acp-local', b, ac2.signal)
    const chunks2: unknown[] = []
    for await (const chunk of prepared2.stream(req2)) chunks2.push(chunk)
    expect(chunks2.at(-1)).toMatchObject({ type: 'finish', reason: { kind: 'stop' } })
    expect(runtimeCount).toBe(2)
  } finally {
    await adapter2.close()
  }
})

it.each(['max_tokens', 'refusal', 'max_turn_requests'] as const)(
  'records interruption receipt for %s stopReason and allows cold resume without fabricating usage',
  async (stopReason) => {
    const sid = SessionId(`stop-reason-${stopReason}`)
    const msg1 = createUserMessage({ content: [{ type: 'text', text: 't1' }], source: { kind: 'user' } })
    const events: Array<{ type: string; seq: number; data: unknown }> = [
      { type: 'turn/start', seq: 0, data: { turn: 1 } },
      { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
      { type: 'user/message', seq: 2, data: msg1 },
    ]
    const identity = { requestHeader: () => ({ config: { provider: 'acp-local', model: b } }) }
    const liveSession = withSessionFacts({
      id: sid,
      identity,
      workingDirectory: process.cwd(),
      header: { cwd: process.cwd() },
      inheritedEventCount: 0,
      committedNamedModel: (provider: string) => provider === 'acp-local',
      requestHeader: () => ({ config: { provider: 'acp-local', model: b } }),
      snapshotEvents: () => events as never,
    })
    const ledger = new DispatchLedger({
      begin: (record, interrupted) => store.beginDispatch(record, interrupted),
      settle: (sessionId, key) => store.settleDispatch(SessionId(sessionId), key),
      read: (sessionId, key) => store.readDispatch(SessionId(sessionId), key),
    })
    const makeRuntime = (): AcpProfileRuntime => {
      let currentModel = a
      return {
        acpSessionId: `remote-${stopReason}`,
        agentInfo: { name: 'OpenCode', version: '1.0' },
        agentCapabilities: { loadSession: true },
        protocolVersion: 1,
        get configOptions() {
          return [
            {
              id: 'model',
              name: 'Model',
              type: 'select' as const,
              category: 'model',
              currentValue: currentModel,
              options: [
                { value: a, name: 'A' },
                { value: b, name: 'B' },
              ],
            },
          ]
        },
        initialize: async () => undefined,
        start: async () => undefined,
        restore: async () => 'loaded',
        setConfigOption: async (id, value) => {
          if (id === 'model') currentModel = String(value)
        },
        prompt: async (_content, onUpdate) => {
          onUpdate({
            sessionId: `remote-${stopReason}`,
            update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'partial' } },
          } as never)
          return { stopReason } as never
        },
        close: async () => undefined,
      }
    }
    const adapter = new AcpProfileAdapter(
      'local',
      () => config,
      { ok: true, seam: undefined as never },
      (id) => (id === sid ? (liveSession as never) : undefined),
      ledger,
      () =>
        ({
          listModels: async () => [
            { id: a, name: 'A', provider: 'acp-local' },
            { id: b, name: 'B', provider: 'acp-local' },
          ],
          probeSnapshot: () => ({
            result: {
              kind: 'ok',
              agentInfo: { name: 'OpenCode', version: '1.0' },
              agentCapabilities: { loadSession: true },
              configOptions: [
                {
                  id: 'model',
                  name: 'Model',
                  type: 'select',
                  category: 'model',
                  currentValue: a,
                  options: [
                    { value: a, name: 'A' },
                    { value: b, name: 'B' },
                  ],
                },
              ],
            },
          }),
          lastProbeCapabilities: () => ({ loadSession: true }),
        }) as never,
      makeRuntime,
      store,
    )
    try {
      const ac = new AbortController()
      const req: GenerateOptions = markAgentLoopRequest({
        provider: 'acp-local',
        model: b,
        sessionId: sid,
        messages: [msg1],
        signal: ac.signal,
      })
      const prepared = await adapter.prepareCall('acp-local', b, ac.signal)
      for await (const _ of prepared.stream(req)) {
        /* drain */
      }
      const after = await store.readLatestBinding(sid)
      expect(after?.status).toBe('ok')
      if (after?.status !== 'ok') throw new Error('expected binding')
      expect(await lastConfirmedBindingModel(store, sid, after.binding, b)).toBe(true)
      expect(await readManagedModelFeedback(store, sid, after.binding)).toEqual({})
    } finally {
      await adapter.close()
    }
  },
)

it('settles known JSON-RPC failure atomically with a failure receipt so cold resume fails closed', async () => {
  const sid = SessionId('known-rpc-failure-closed')
  const msg1 = createUserMessage({ content: [{ type: 'text', text: 't1' }], source: { kind: 'user' } })
  const events: Array<{ type: string; seq: number; data: unknown }> = [
    { type: 'turn/start', seq: 0, data: { turn: 1 } },
    { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
    { type: 'user/message', seq: 2, data: msg1 },
  ]
  const identity = { requestHeader: () => ({ config: { provider: 'acp-local', model: b } }) }
  const liveSession = withSessionFacts({
    id: sid,
    identity,
    workingDirectory: process.cwd(),
    header: { cwd: process.cwd() },
    inheritedEventCount: 0,
    committedNamedModel: (provider: string) => provider === 'acp-local',
    requestHeader: () => ({ config: { provider: 'acp-local', model: b } }),
    snapshotEvents: () => events as never,
  })
  const ledger = new DispatchLedger({
    begin: (record, interrupted) => store.beginDispatch(record, interrupted),
    settle: (sessionId, key) => store.settleDispatch(SessionId(sessionId), key),
    read: (sessionId, key) => store.readDispatch(SessionId(sessionId), key),
  })
  const makeRuntime = (): AcpProfileRuntime => {
    let currentModel = a
    return {
      acpSessionId: 'remote-rpc-fail',
      agentInfo: { name: 'OpenCode', version: '1.0' },
      agentCapabilities: { loadSession: true },
      protocolVersion: 1,
      get configOptions() {
        return [
          {
            id: 'model',
            name: 'Model',
            type: 'select' as const,
            category: 'model',
            currentValue: currentModel,
            options: [
              { value: a, name: 'A' },
              { value: b, name: 'B' },
            ],
          },
        ]
      },
      initialize: async () => undefined,
      start: async () => undefined,
      restore: async () => 'loaded',
      setConfigOption: async (id, value) => {
        if (id === 'model') currentModel = String(value)
      },
      prompt: async () => {
        throw new AcpClientError('resource-exhausted', 'quota exceeded', {
          cause: new RequestError(-32001, 'quota exceeded'),
        })
      },
      close: async () => undefined,
    }
  }
  const adapter = new AcpProfileAdapter(
    'local',
    () => config,
    { ok: true, seam: undefined as never },
    (id) => (id === sid ? (liveSession as never) : undefined),
    ledger,
    () =>
      ({
        listModels: async () => [
          { id: a, name: 'A', provider: 'acp-local' },
          { id: b, name: 'B', provider: 'acp-local' },
        ],
        probeSnapshot: () => ({
          result: {
            kind: 'ok',
            agentInfo: { name: 'OpenCode', version: '1.0' },
            agentCapabilities: { loadSession: true },
            configOptions: [
              {
                id: 'model',
                name: 'Model',
                type: 'select',
                category: 'model',
                currentValue: a,
                options: [
                  { value: a, name: 'A' },
                  { value: b, name: 'B' },
                ],
              },
            ],
          },
        }),
        lastProbeCapabilities: () => ({ loadSession: true }),
      }) as never,
    makeRuntime,
    store,
  )
  try {
    const ac = new AbortController()
    const req: GenerateOptions = markAgentLoopRequest({
      provider: 'acp-local',
      model: b,
      sessionId: sid,
      messages: [msg1],
      signal: ac.signal,
    })
    const prepared = await adapter.prepareCall('acp-local', b, ac.signal)
    await expect(async () => {
      for await (const _ of prepared.stream(req)) {
        /* drain */
      }
    }).rejects.toThrow(/quota|limit|耗尽/)
    const after = await store.readLatestBinding(sid)
    expect(after?.status).toBe('ok')
    if (after?.status !== 'ok') throw new Error('expected binding')
    // Must fail closed on cold resume — legacy fallback MUST NOT treat a failed turn as a legacy pre-receipt binding!
    expect(await canContinueNamedBindingModel(store, sid, after.binding, b, profileLaunchIdentityHash('local', config))).toBe(false)
    expect(await readManagedModelFeedback(store, sid, after.binding)).toEqual({ possiblyDelivered: true })
  } finally {
    await adapter.close()
  }
})

it('commits an atomic ambiguous guard with binding head so a crash before final receipt never masquerades as legacy', async () => {
  const sid = SessionId('atomic-head-crash-window')
  const msg1 = createUserMessage({ content: [{ type: 'text', text: 't1' }], source: { kind: 'user' } })
  const events: Array<{ type: string; seq: number; data: unknown }> = [
    { type: 'turn/start', seq: 0, data: { turn: 1 } },
    { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
    { type: 'user/message', seq: 2, data: msg1 },
  ]
  const identity = { requestHeader: () => ({ config: { provider: 'acp-local', model: b } }) }
  const liveSession = withSessionFacts({
    id: sid,
    identity,
    workingDirectory: process.cwd(),
    header: { cwd: process.cwd() },
    inheritedEventCount: 0,
    committedNamedModel: (provider: string) => provider === 'acp-local',
    requestHeader: () => ({ config: { provider: 'acp-local', model: b } }),
    snapshotEvents: () => events as never,
  })
  const ledger = new DispatchLedger({
    begin: (record, interrupted) => store.beginDispatch(record, interrupted),
    settle: (sessionId, key) => store.settleDispatch(SessionId(sessionId), key),
    read: (sessionId, key) => store.readDispatch(SessionId(sessionId), key),
  })
  // Simulate crash/failure right when the post-head final receipt write runs.
  const turnSpy = vi.spyOn(store, 'recordManagedModelTurn').mockRejectedValue(new Error('simulated crash before final receipt'))
  const makeRuntime = (): AcpProfileRuntime => {
    let currentModel = a
    return {
      acpSessionId: 'remote-crash-window',
      agentInfo: { name: 'OpenCode', version: '1.0' },
      agentCapabilities: { loadSession: true },
      protocolVersion: 1,
      get configOptions() {
        return [
          {
            id: 'model',
            name: 'Model',
            type: 'select' as const,
            category: 'model',
            currentValue: currentModel,
            options: [
              { value: a, name: 'A' },
              { value: b, name: 'B' },
            ],
          },
        ]
      },
      initialize: async () => undefined,
      start: async () => undefined,
      restore: async () => 'loaded',
      setConfigOption: async (id, value) => {
        if (id === 'model') currentModel = String(value)
      },
      prompt: async (_content, onUpdate) => {
        onUpdate({
          sessionId: 'remote-crash-window',
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'reply before crash' } },
        } as never)
        return { stopReason: 'end_turn' as const }
      },
      close: async () => undefined,
    }
  }
  const adapter = new AcpProfileAdapter(
    'local',
    () => config,
    { ok: true, seam: undefined as never },
    (id) => (id === sid ? (liveSession as never) : undefined),
    ledger,
    () =>
      ({
        listModels: async () => [
          { id: a, name: 'A', provider: 'acp-local' },
          { id: b, name: 'B', provider: 'acp-local' },
        ],
        probeSnapshot: () => ({
          result: {
            kind: 'ok',
            agentInfo: { name: 'OpenCode', version: '1.0' },
            agentCapabilities: { loadSession: true },
            configOptions: [
              {
                id: 'model',
                name: 'Model',
                type: 'select',
                category: 'model',
                currentValue: a,
                options: [
                  { value: a, name: 'A' },
                  { value: b, name: 'B' },
                ],
              },
            ],
          },
        }),
        lastProbeCapabilities: () => ({ loadSession: true }),
      }) as never,
    makeRuntime,
    store,
  )
  try {
    const ac = new AbortController()
    const req: GenerateOptions = markAgentLoopRequest({
      provider: 'acp-local',
      model: b,
      sessionId: sid,
      messages: [msg1],
      signal: ac.signal,
    })
    const prepared = await adapter.prepareCall('acp-local', b, ac.signal)
    for await (const _ of prepared.stream(req)) {
      /* drain */
    }
    const after = await store.readLatestBinding(sid)
    expect(after?.status).toBe('ok')
    if (after?.status !== 'ok') throw new Error('expected binding')
    // Head advanced, final receipt failed -> atomic ambiguous guard MUST already be persisted
    // so legacy fallback cannot treat this unsettled new-version turn as a pre-receipt binding.
    const turns = await store.readManagedModelTurns(sid, acpCanonicalHash16(modeIntentBindingKey(after.binding)))
    expect(turns.some((t) => t.ambiguousOrdinal === after.binding.committedPromptOrdinal)).toBe(true)
    expect(await canContinueNamedBindingModel(store, sid, after.binding, b, profileLaunchIdentityHash('local', config))).toBe(false)
    // Once a definitive receipt commits at this ordinal, the provisional ambiguous guard is cleared.
    turnSpy.mockRestore()
    await store.recordManagedModelTurn(sid, acpCanonicalHash16(modeIntentBindingKey(after.binding)), {
      model: b,
      ordinal: after.binding.committedPromptOrdinal,
      used: 100,
      size: 1000,
      costAmount: null,
      costCurrency: null,
    })
    expect(await lastConfirmedBindingModel(store, sid, after.binding, b)).toBe(true)
  } finally {
    turnSpy.mockRestore()
    await adapter.close()
  }
})

it('commits atomic failure guard when Stop interrupts a retrying background settlement before binding head lands', async () => {
  const sid = SessionId('stop-during-retrying-settlement')
  const msg1 = createUserMessage({ content: [{ type: 'text', text: 't1' }], source: { kind: 'user' } })
  const events: Array<{ type: string; seq: number; data: unknown }> = [
    { type: 'turn/start', seq: 0, data: { turn: 1 } },
    { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
    { type: 'user/message', seq: 2, data: msg1 },
  ]
  const identity = { requestHeader: () => ({ config: { provider: 'acp-local', model: b } }) }
  const liveSession = withSessionFacts({
    id: sid,
    identity,
    workingDirectory: process.cwd(),
    header: { cwd: process.cwd() },
    inheritedEventCount: 0,
    committedNamedModel: (provider: string) => provider === 'acp-local',
    requestHeader: () => ({ config: { provider: 'acp-local', model: b } }),
    snapshotEvents: () => events as never,
  })
  const ledger = new DispatchLedger({
    begin: (record, interrupted) => store.beginDispatch(record, interrupted),
    settle: (sessionId, key) => store.settleDispatch(SessionId(sessionId), key),
    read: (sessionId, key) => store.readDispatch(SessionId(sessionId), key),
  })
  const ac = new AbortController()
  let promptReturned = false
  let terminalSnapshotFailures = 0
  const origWriteSnap = store.writeOptionSnapshot.bind(store)
  const snapSpy = vi.spyOn(store, 'writeOptionSnapshot').mockImplementation(async (sessionIdArg, snap) => {
    // Fail all 3 foreground attempts of the terminal snapshot write so local
    // settlement transitions to retained background retry, and trigger Stop as
    // foreground attempts exhaust (before refreshBindingHead has produced binding).
    if (promptReturned && terminalSnapshotFailures < 3) {
      terminalSnapshotFailures += 1
      if (terminalSnapshotFailures === 3) {
        setTimeout(() => ac.abort(new Error('user stopped during retrying settlement')), 20)
      }
      throw new Error('transient sqlite busy')
    }
    return origWriteSnap(sessionIdArg, snap)
  })
  const makeRuntime = (): AcpProfileRuntime => {
    let currentModel = a
    return {
      acpSessionId: 'remote-stop-retry',
      agentInfo: { name: 'OpenCode', version: '1.0' },
      agentCapabilities: { loadSession: true },
      protocolVersion: 1,
      get configOptions() {
        return [
          {
            id: 'model',
            name: 'Model',
            type: 'select' as const,
            category: 'model',
            currentValue: currentModel,
            options: [
              { value: a, name: 'A' },
              { value: b, name: 'B' },
            ],
          },
        ]
      },
      initialize: async () => undefined,
      start: async () => undefined,
      restore: async () => 'loaded',
      setConfigOption: async (id, value) => {
        if (id === 'model') currentModel = String(value)
      },
      prompt: async () => {
        promptReturned = true
        return { stopReason: 'end_turn' as const }
      },
      close: async () => undefined,
    }
  }
  const adapter = new AcpProfileAdapter(
    'local',
    () => config,
    { ok: true, seam: undefined as never },
    (id) => (id === sid ? (liveSession as never) : undefined),
    ledger,
    () =>
      ({
        listModels: async () => [
          { id: a, name: 'A', provider: 'acp-local' },
          { id: b, name: 'B', provider: 'acp-local' },
        ],
        probeSnapshot: () => ({
          result: {
            kind: 'ok',
            agentInfo: { name: 'OpenCode', version: '1.0' },
            agentCapabilities: { loadSession: true },
            configOptions: [
              {
                id: 'model',
                name: 'Model',
                type: 'select',
                category: 'model',
                currentValue: a,
                options: [
                  { value: a, name: 'A' },
                  { value: b, name: 'B' },
                ],
              },
            ],
          },
        }),
        lastProbeCapabilities: () => ({ loadSession: true }),
      }) as never,
    makeRuntime,
    store,
  )
  try {
    const req: GenerateOptions = markAgentLoopRequest({
      provider: 'acp-local',
      model: b,
      sessionId: sid,
      messages: [msg1],
      signal: ac.signal,
    })
    const prepared = await adapter.prepareCall('acp-local', b, ac.signal)
    await expect(async () => {
      for await (const _ of prepared.stream(req)) {
        /* drain */
      }
    }).rejects.toThrow()
    // Let the background settlement retry run to completion.
    await vi.waitFor(
      async () => {
        const latest = await store.readLatestBinding(sid)
        expect(latest?.status === 'ok' && latest.binding.committedPromptOrdinal === 1).toBe(true)
      },
      { timeout: 5000 },
    )
    const after = await store.readLatestBinding(sid)
    expect(after?.status).toBe('ok')
    if (after?.status !== 'ok') throw new Error('expected binding')
    // Background retry must have committed a durable failure/ambiguous guard with head
    // so cold resume fails closed and never falls back to legacy.
    expect(await canContinueNamedBindingModel(store, sid, after.binding, b, profileLaunchIdentityHash('local', config))).toBe(false)
  } finally {
    snapSpy.mockRestore()
    await adapter.close()
  }
})
