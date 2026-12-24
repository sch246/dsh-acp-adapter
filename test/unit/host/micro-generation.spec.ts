/**
 * Penetrating tests for ACP stable-shell + GenerationSlot micro-generation hot-updates.
 *
 * Exercises real `AcpMicroGenerationManager`, `ProfileAdapterSlotProxy`, `AcpProfileAdapter`,
 * `StreamHandoff`, `AcpHostContinuity`, `LocalSettlementOwner`, `AntigravityMainTranscriptSync`,
 * and `installInstalledProfileRegistry` under concurrent generation swaps and failure modes.
 */
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { createUserMessage, markAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import type { GenerateOptions, LlmModelInfo, StreamChunk } from '@deepseek-ai/dsh-llm'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { withSessionFacts } from '../../support/session-facts.ts'
import type { AcpAgentConfig } from '../../../src/domain/session/agent-config.ts'
import { AcpHostContinuity } from '../../../src/host/composition/host-continuity.ts'
import {
  ACP_LOCAL_SETTLEMENT_ERROR_SYMBOL,
  AcpLocalSettlementError,
  LocalSettlementOwner,
  isAcpLocalSettlementError,
} from '../../../src/host/composition/local-settlement.ts'
import {
  ACP_SWAPPABLE_ABI_VERSION,
  type AcpOperationRetainer,
  type AcpSwappableGeneration,
  type AcpSwappableHostDeps,
  type AcpSwappableModuleNamespace,
  type KernelGenerationSlot,
  type KernelGenerationSlotOptions,
  type KernelGenerationSlotRegistry,
} from '../../../src/host/composition/micro-gen-abi.ts'
import {
  AcpMicroGenerationManager,
  LocalGenerationSlot,
  ProfileAdapterSlotProxy,
} from '../../../src/host/composition/micro-generation.ts'
import { AcpProfileAdapter, type AcpProfileRuntime } from '../../../src/host/composition/profile-adapter.ts'
import { installInstalledProfileRegistry } from '../../../src/host/composition/installed-profile-registry.ts'
import { AntigravityMainTranscriptSync } from '../../../src/host/subagent/antigravity-main-sync.ts'
import type { AcpSidecar } from '../../../src/persistence/sidecar.ts'
import type { DispatchLedgerStore, DispatchRecord } from '../../../src/runtime/session/dispatch-ledger.ts'

const contexts: Context[] = []
const dirs: string[] = []

afterEach(async () => {
  await Promise.all(contexts.splice(0).map((ctx) => ctx.fiber.dispose()))
  vi.restoreAllMocks()
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true })
})

/** Spec-faithful `ctx.kernel.generations` registry mirroring vendor/cordis/src/generation-slot.ts. */
class TestKernelGenerationRegistry implements KernelGenerationSlotRegistry {
  readonly slots = new Map<string, KernelGenerationSlot<any>>()

  register<TImpl = unknown>(options: KernelGenerationSlotOptions<TImpl>): KernelGenerationSlot<TImpl> {
    if (this.slots.has(options.name)) throw new Error(`GenerationSlot "${options.name}" is already registered`)
    const slot = new LocalGenerationSlot<TImpl>(options)
    this.slots.set(options.name, slot)
    return slot
  }

  get<TImpl = unknown>(name: string): KernelGenerationSlot<TImpl> | undefined {
    return this.slots.get(name) as KernelGenerationSlot<TImpl> | undefined
  }

  async unregister(name: string): Promise<void> {
    const slot = this.slots.get(name)
    if (!slot) return
    this.slots.delete(name)
    await slot.dispose()
  }
}

class MemoryLedger implements DispatchLedgerStore {
  readonly records = new Map<string, DispatchRecord>()
  settleCalls = 0
  failSettle = false

  async begin(record: DispatchRecord): Promise<void> {
    this.records.set(`${record.dshSessionId}:${record.key}`, record)
  }

  async settle(sessionId: string, key: string): Promise<void> {
    this.settleCalls += 1
    if (this.failSettle) throw new Error('SQLITE_BUSY')
    const full = `${sessionId}:${key}`
    const existing = this.records.get(full)
    if (existing !== undefined) this.records.set(full, { ...existing, state: 'settled' })
  }

  async read(sessionId: string, key: string): Promise<DispatchRecord | undefined> {
    return this.records.get(`${sessionId}:${key}`)
  }
}

function makeFakeSidecar() {
  return {
    append: async () => undefined,
    readLatestBinding: async () => undefined,
    readModeIntent: async () => undefined,
    readRecoveryState: async () => undefined,
    writeRecoveryState: async () => undefined,
    writeOptionSnapshot: async () => undefined,
    clearDispatch: async () => undefined,
    commitDirectoryFork: async () => undefined,
  } as unknown as AcpSidecar
}

function makeProfile(name = 'Codex'): AcpAgentConfig {
  return { name, command: 'codex-acp', args: ['acp'], env: {} }
}

function makeSession(
  message: ReturnType<typeof createUserMessage>,
  extra?: {
    readonly onWatchInput?: (cb: () => void) => void
  },
) {
  return withSessionFacts({
    header: { cwd: '/workspace' },
    workingDirectory: '/workspace',
    inheritedEventCount: 0,
    snapshotEvents: () => [
      { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
      { type: 'user/message', seq: 2, data: message },
    ],
    ...(extra?.onWatchInput === undefined
      ? {}
      : {
          watchInput: (cb: () => void) => {
            extra.onWatchInput!(cb)
            return () => undefined
          },
        }),
  })
}

function makeRequest(sessionId: string, message: ReturnType<typeof createUserMessage>, signal?: AbortSignal): GenerateOptions {
  return markAgentLoopRequest({
    provider: 'acp-test',
    model: 'model-a',
    sessionId: sessionId as never,
    messages: [message],
    ...(signal === undefined ? {} : { signal }),
  })
}

function makeLoggedTurn(
  sessionId: string,
  text: string,
  extra?: { readonly onWatchInput?: (cb: () => void) => void; readonly signal?: AbortSignal },
) {
  const message = createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } })
  return {
    message,
    session: makeSession(message, extra?.onWatchInput === undefined ? undefined : { onWatchInput: extra.onWatchInput }),
    request: makeRequest(sessionId, message, extra?.signal),
  }
}

function makeSwappableNamespace(
  tag: string,
  runtimeFactory: (options: unknown, tag: string) => AcpProfileRuntime,
  hooks?: {
    readonly abiVersion?: string
    readonly ready?: () => void | Promise<void>
    readonly onDispose?: () => void
    readonly onCreateAdapter?: (adapter: AcpProfileAdapter) => void
  },
): AcpSwappableModuleNamespace {
  const abi = hooks?.abiVersion ?? ACP_SWAPPABLE_ABI_VERSION
  return {
    ACP_SWAPPABLE_ABI_VERSION: abi,
    createSwappableProfileRuntime(
      deps: AcpSwappableHostDeps,
      options?: { readonly retainOperation?: AcpOperationRetainer },
    ): AcpSwappableGeneration {
      const adapters = new Map<string, AcpProfileAdapter>()
      let disposed = false
      const ensureProfile = (profileId: string): AcpProfileAdapter => {
        if (disposed) throw new Error(`Generation ${tag} is disposed`)
        let adapter = adapters.get(profileId)
        if (adapter !== undefined) return adapter
        const watchers = deps.getAntigravityWatchers(profileId)
        adapter = new AcpProfileAdapter(
          profileId,
          () => deps.readActiveAgent(profileId),
          deps.subprocess,
          deps.sessionOf,
          deps.ledgerStore,
          () => ({
            listModels: async (): Promise<readonly LlmModelInfo[]> => [
              { provider: `acp-${profileId}`, id: 'model-a', name: `Model A (${tag})` },
            ],
            invalidate: () => undefined,
            snapshot: () => undefined,
            subscribeDiscoveryChanges: () => () => undefined,
          }),
          (rtOptions) => runtimeFactory(rtOptions, tag),
          deps.sidecar,
          undefined,
          undefined,
          undefined,
          deps.log,
          undefined,
          undefined,
          undefined,
          deps.controlsChanged,
          deps.hostRoot,
          undefined,
          deps.continuity,
          deps.namedSteps,
          deps.getAntigravityLiveWriter,
          deps.getSessions,
          {
            deferSettlementRegistration: true,
            antigravitySubagents: watchers.subagents,
            antigravityMainSync: watchers.mainSync,
            ...(options?.retainOperation === undefined ? {} : { retainOperation: options.retainOperation }),
          },
        )
        hooks?.onCreateAdapter?.(adapter)
        adapters.set(profileId, adapter)
        return adapter
      }

      return {
        abiVersion: abi,
        label: tag,
        ...(hooks?.ready === undefined ? {} : { ready: hooks.ready }),
        ensureProfile,
        peekProfile: (profileId) => adapters.get(profileId),
        listProfiles: () => [...adapters.values()],
        activateProfile: (profileId) => ensureProfile(profileId).activateSettlementOwner(),
        activateAll: (profileIds) => {
          for (const id of profileIds) ensureProfile(id).activateSettlementOwner()
        },
        retireProfile: async (profileId) => {
          const adapter = adapters.get(profileId)
          if (!adapter) return
          adapters.delete(profileId)
          await adapter.close()
        },
        configureApprovalReview: (enabled, devinModel) => {
          for (const adapter of adapters.values()) adapter.configureApprovalReview(enabled, devinModel)
        },
        dispose: async () => {
          if (disposed) return
          disposed = true
          hooks?.onDispose?.()
          const current = [...adapters.values()]
          adapters.clear()
          await Promise.allSettled(current.map((a) => a.close()))
        },
      }
    },
  }
}

function createManagerFixture(options?: {
  readonly withKernel?: boolean
  readonly ledger?: MemoryLedger
  readonly sidecar?: AcpSidecar
  readonly sessionOf?: (sessionId: string) => ReturnType<typeof makeSession>
}) {
  const ctx = new Context()
  contexts.push(ctx)
  const kernelRegistry = options?.withKernel === false ? undefined : new TestKernelGenerationRegistry()
  if (kernelRegistry !== undefined) {
    Object.assign(ctx, { kernel: { generations: kernelRegistry } })
  }
  const continuity = new AcpHostContinuity()
  const ledger = options?.ledger ?? new MemoryLedger()
  const sidecar = options?.sidecar ?? makeFakeSidecar()
  const profile = makeProfile('TestAgent')
  const defaultSession = makeLoggedTurn('default', 'hello').session
  const manager = new AcpMicroGenerationManager(ctx, {
    ctx,
    readActiveAgent: (id) => (id === 'test' ? profile : undefined),
    subprocess: { ok: true, seam: undefined as never },
    sessionOf: options?.sessionOf ?? (() => defaultSession),
    ledgerStore: ledger,
    sidecar,
    attachments: undefined,
    resolveQuestions: () => undefined,
    projectExternalDelegation: undefined,
    log: () => undefined,
    terminalJobs: () => undefined,
    readToolAdmission: () => undefined,
    controlsChanged: () => undefined,
    hostRoot: ctx.root,
    qwenTaskJobs: () => undefined,
    continuity,
    namedSteps: undefined as never,
    getAntigravityLiveWriter: () => undefined,
    getSessions: () => undefined,
    readReviewConfig: () => ({ enabled: false, devinModel: 'swe-2-high' }),
    listActiveProfileIds: () => ['test'],
  })
  return { ctx, kernelRegistry, continuity, ledger, sidecar, manager, profile }
}

describe('ACP stable shell + GenerationSlot micro-generation hot-update', () => {
  it('keeps installed-profile-registry statically decoupled from swappable business modules', () => {
    const registrySource = readFileSync(
      join(process.cwd(), 'src/host/composition/installed-profile-registry.ts'),
      'utf8',
    )
    const staticValueImports = [...registrySource.matchAll(/^import\s+(?!type\b)[^;]*?from\s+['"]([^'"]+)['"]/gm)].map(
      (m) => m[1],
    )
    expect(staticValueImports).not.toContain('./profile-adapter.ts')
    expect(staticValueImports).not.toContain('./profile-adapter-swappable.ts')
    expect(staticValueImports).not.toContain('../tools/bridge.ts')
    expect(staticValueImports.some((spec) => spec?.includes('/runtime/'))).toBe(false)
    expect(staticValueImports.some((spec) => spec?.includes('/protocol/'))).toBe(false)
    expect(staticValueImports.some((spec) => spec?.includes('/agents/'))).toBe(false)
  })

  it('holds operational lease across prepareCall -> stream window during swap so old turn finishes on G1 and new turn runs on G2', async () => {
    const turn1 = makeLoggedTurn('session-1', 'hi G1')
    const turn2 = makeLoggedTurn('session-2', 'hi G2')
    const sessionsById = new Map([
      ['session-1', turn1.session],
      ['session-2', turn2.session],
    ])
    const { manager, kernelRegistry, profile } = createManagerFixture({
      sessionOf: (id) => sessionsById.get(id) ?? turn1.session,
    })
    const g1PromptGate = Promise.withResolvers<void>()
    let g1Disposed = false
    let g2Disposed = false

    const makeRuntime = (_opts: unknown, tag: string): AcpProfileRuntime => ({
      acpSessionId: `acp-${tag}`,
      async start() {
        return undefined
      },
      async prompt(_content, onUpdate) {
        onUpdate({ sessionId: `acp-${tag}`, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `from-${tag}` } } })
        if (tag === 'G1') await g1PromptGate.promise
        return { stopReason: 'end_turn' }
      },
      async close() {
        return undefined
      },
    })

    const ns1 = makeSwappableNamespace('G1', makeRuntime, { onDispose: () => { g1Disposed = true } })
    const ns2 = makeSwappableNamespace('G2', makeRuntime, { onDispose: () => { g2Disposed = true } })

    await manager.initialize(ns1)
    expect(manager.usingKernelSlot).toBe(true)
    expect(kernelRegistry!.get(manager.slot.name)).toBe(manager.slot)

    manager.prepareProfile('test')
    const proxy = manager.getOrCreateProxy('test', () => profile)
    manager.activateProfile('test')

    // Start turn 1 via prepareCall — do NOT invoke stream() yet!
    const prepared1 = await proxy.prepareCall('acp-test', 'model-a')
    expect(prepared1.model.name).toBe('Model A (G1)')
    expect(manager.slot.snapshot().active?.activeLeases).toBe(1)

    // Swap G1 -> G2 WHILE turn 1 is still in the prepareCall -> stream() gap!
    const token2 = await manager.slot.stage(manager.buildCandidateFromNamespace(ns2, 'G2'))
    manager.slot.commit(token2)

    expect(manager.slot.snapshot().active?.label).toBe('G2')
    expect(manager.slot.snapshot().draining?.label).toBe('G1')
    expect(manager.slot.snapshot().draining?.activeLeases).toBe(1)
    expect(g1Disposed).toBe(false)

    // Brand-new turn 2 runs on G2 immediately and completes while G1 is still draining.
    const prepared2 = await proxy.prepareCall('acp-test', 'model-a')
    expect(prepared2.model.name).toBe('Model A (G2)')
    const chunks2: StreamChunk[] = []
    for await (const chunk of prepared2.stream(turn2.request)) chunks2.push(chunk)
    expect(chunks2.some((c) => c.type === 'text-delta' && c.text === 'from-G2')).toBe(true)
    expect(g1Disposed).toBe(false)

    // Now turn 1 consumes its stream on G1 without interruption.
    const iter1 = prepared1.stream(turn1.request)[Symbol.asyncIterator]()
    const firstChunk1 = await iter1.next()
    expect(firstChunk1.value).toMatchObject({ type: 'text-delta', text: 'from-G1' })
    expect(g1Disposed).toBe(false)

    // Finish G1 turn; G1 must now drain and retire cleanly.
    g1PromptGate.resolve()
    const rest1: StreamChunk[] = []
    for (;;) {
      const next = await iter1.next()
      if (next.done) break
      rest1.push(next.value)
    }
    expect(rest1.some((c) => c.type === 'finish')).toBe(true)
    await manager.slot.waitDrained()
    expect(g1Disposed).toBe(true)
    expect(g2Disposed).toBe(false)
    expect(manager.slot.snapshot().draining).toBeUndefined()

    // Abort-before-stream on G2 releases prepareCall lease promptly without leaking.
    const abortController = new AbortController()
    await proxy.prepareCall('acp-test', 'model-a', abortController.signal)
    expect(manager.slot.snapshot().active?.activeLeases).toBe(1)
    abortController.abort(new Error('cancelled before stream'))
    expect(manager.slot.snapshot().active?.activeLeases).toBe(0)

    await manager.dispose()
    expect(g2Disposed).toBe(true)
  })

  it('pins suspended StreamHandoff to draining G1 across swap and routes resume back to G1 while new sessions use G2', async () => {
    let triggerInputForS1: (() => void) | undefined
    const msgS1Initial = createUserMessage({ content: [{ type: 'text', text: 'initial' }], source: { kind: 'user' } })
    const msgS1Steer = createUserMessage({ content: [{ type: 'text', text: 'steer input' }], source: { kind: 'user' } })
    const msgS1Fresh = createUserMessage({ content: [{ type: 'text', text: 'fresh turn' }], source: { kind: 'user' } })
    let s1Events = [
      { type: 'step/start', seq: 1, data: { turn: 1, step: 0 } },
      { type: 'user/message', seq: 2, data: msgS1Initial },
    ]
    const s1Session = withSessionFacts({
      header: { cwd: '/workspace' },
      workingDirectory: '/workspace',
      inheritedEventCount: 0,
      snapshotEvents: () => s1Events,
      watchSteering: (cb: () => void) => {
        triggerInputForS1 = cb
        return () => undefined
      },
    })
    const otherTurn = makeLoggedTurn('session-other', 'hello G2')
    const { manager, profile } = createManagerFixture({
      sessionOf: (sessionId) => (sessionId === 'session-handoff' ? s1Session : otherTurn.session),
    })

    const continueAfterSteer = Promise.withResolvers<void>()
    let g1Disposed = false
    let steerCount = 0

    const makeRuntime = (_opts: unknown, tag: string): AcpProfileRuntime => ({
      acpSessionId: `acp-${tag}`,
      canSteer: true,
      async start() {
        return undefined
      },
      async steer(_content, onDispatch) {
        steerCount += 1
        onDispatch?.()
        continueAfterSteer.resolve()
        return 'injected'
      },
      async prompt(_content, onUpdate) {
        onUpdate({
          sessionId: `acp-${tag}`,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `${tag}-seg1` } },
        })
        if (tag === 'G1') {
          await continueAfterSteer.promise
          onUpdate({
            sessionId: `acp-${tag}`,
            update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `${tag}-seg2` } },
          })
        }
        return { stopReason: 'end_turn' }
      },
      async close() {
        return undefined
      },
    })

    await manager.initialize(makeSwappableNamespace('G1', makeRuntime, { onDispose: () => { g1Disposed = true } }))
    manager.prepareProfile('test')
    const proxy = manager.getOrCreateProxy('test', () => profile)
    manager.activateProfile('test')

    // Segment 1 on G1: read first text delta, then trigger mid-turn input handoff so StreamHandoff suspends.
    const seg1 = proxy.stream(makeRequest('session-handoff', msgS1Initial))[Symbol.asyncIterator]()
    const firstDelta = await seg1.next()
    expect(firstDelta.value).toMatchObject({ type: 'text-delta', text: 'G1-seg1' })
    expect(triggerInputForS1).toBeTypeOf('function')
    triggerInputForS1!()
    const seg1Finish = await seg1.next()
    expect(seg1Finish.value).toMatchObject({ type: 'finish', reason: { kind: 'stop' } })
    expect((await seg1.next()).done).toBe(true)

    // Segment 1's outer iterator is done, but StreamHandoff is suspended -> G1 MUST hold a lease!
    const token2 = await manager.slot.stage(manager.buildCandidateFromNamespace(makeSwappableNamespace('G2', makeRuntime), 'G2'))
    manager.slot.commit(token2)
    expect(manager.slot.snapshot().draining?.label).toBe('G1')
    expect(manager.slot.snapshot().draining?.activeLeases).toBeGreaterThanOrEqual(1)
    expect(g1Disposed).toBe(false)

    // Meanwhile a different session runs cleanly on G2.
    const s2Chunks: StreamChunk[] = []
    for await (const chunk of proxy.stream(otherTurn.request)) s2Chunks.push(chunk)
    expect(s2Chunks.some((c) => c.type === 'text-delta' && c.text === 'G2-seg1')).toBe(true)
    expect(g1Disposed).toBe(false)

    // Resume suspended handoff for session-handoff via prepareCall -> stream: must route back to G1!
    s1Events = [
      ...s1Events,
      { type: 'step/start', seq: 3, data: { turn: 1, step: 1 } },
      { type: 'user/message', seq: 4, data: msgS1Steer },
    ]
    const preparedResume = await proxy.prepareCall('acp-test', 'model-a')
    const seg2Chunks: StreamChunk[] = []
    for await (const chunk of preparedResume.stream(makeRequest('session-handoff', msgS1Steer))) {
      seg2Chunks.push(chunk)
    }
    expect(steerCount).toBe(1)
    expect(seg2Chunks.some((c) => c.type === 'text-delta' && c.text === 'G1-seg2')).toBe(true)

    // Once the resumed handoff finishes, G1 drains and retires cleanly.
    await manager.slot.waitDrained()
    expect(g1Disposed).toBe(true)

    // Next fresh turn on session-handoff now uses G2.
    s1Events = [
      ...s1Events,
      { type: 'step/start', seq: 5, data: { turn: 2, step: 0 } },
      { type: 'user/message', seq: 6, data: msgS1Fresh },
    ]
    const freshChunks: StreamChunk[] = []
    for await (const chunk of proxy.stream(makeRequest('session-handoff', msgS1Fresh))) freshChunks.push(chunk)
    expect(freshChunks.some((c) => c.type === 'text-delta' && c.text === 'G2-seg1')).toBe(true)

    await manager.dispose()
  })

  it('keeps draining G1 alive during host tool wait and cancelled runtime retirement until settled', async () => {
    const abort = new AbortController()
    const toolTurn = makeLoggedTurn('session-tool', 'run tool', { signal: abort.signal })
    const { manager, profile } = createManagerFixture({
      sessionOf: () => toolTurn.session,
    })
    const toolSettled = Promise.withResolvers<void>()
    const cancelRetireGate = Promise.withResolvers<void>()
    let pendingHostTools = true
    let g1Disposed = false

    const makeRuntime = (_opts: unknown, tag: string): AcpProfileRuntime => ({
      acpSessionId: `acp-${tag}`,
      async start() {
        return undefined
      },
      hasPendingHostCalls: () => tag === 'G1' && pendingHostTools,
      waitForHostCallsSettled: async () => {
        if (tag === 'G1') await toolSettled.promise
      },
      retireCancelledSession: async () => {
        if (tag === 'G1') await cancelRetireGate.promise
      },
      async prompt(_content, onUpdate, signal) {
        onUpdate({
          sessionId: `acp-${tag}`,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `${tag}-working` } },
        })
        if (tag === 'G1') {
          await new Promise<void>((resolve) => {
            if (signal?.aborted) resolve()
            else signal?.addEventListener('abort', () => resolve(), { once: true })
          })
          return { stopReason: 'cancelled' }
        }
        return { stopReason: 'end_turn' }
      },
      async close() {
        return undefined
      },
    })

    await manager.initialize(makeSwappableNamespace('G1', makeRuntime, { onDispose: () => { g1Disposed = true } }))
    manager.prepareProfile('test')
    const proxy = manager.getOrCreateProxy('test', () => profile)
    manager.activateProfile('test')

    const iter = proxy.stream(toolTurn.request)[Symbol.asyncIterator]()
    expect((await iter.next()).value).toMatchObject({ type: 'text-delta', text: 'G1-working' })

    // Swap G1 -> G2 while G1 has an active turn with pending host tool call!
    const token2 = await manager.slot.stage(manager.buildCandidateFromNamespace(makeSwappableNamespace('G2', makeRuntime), 'G2'))
    manager.slot.commit(token2)
    expect(g1Disposed).toBe(false)

    // Cancel turn 1; consumer return() waits for prompt cancel & cancelled runtime retirement.
    abort.abort(new DOMException('Stop', 'AbortError'))
    const drainConsumer = (async () => {
      for (;;) {
        const next = await iter.next()
        if (next.done) break
      }
    })()

    // While cancelledRuntimeRetirement is still pending, G1 must NOT retire.
    await new Promise((r) => setTimeout(r, 20))
    expect(g1Disposed).toBe(false)

    // Finish cancelled runtime retirement and host tools -> G1 retires cleanly without hang.
    cancelRetireGate.resolve()
    pendingHostTools = false
    toolSettled.resolve()
    await drainConsumer
    await manager.slot.waitDrained()
    expect(g1Disposed).toBe(true)

    await manager.dispose()
  })

  it('preserves cross-generation AcpLocalSettlementError discrimination, avoids duplicate settlement across swaps, and restores prior owner on rollback', async () => {
    // 1) Cross-generation error ABI works even when instanceof is false (reloaded module class).
    const foreignBrandError = Object.assign(new Error('reloaded settlement failure'), {
      [ACP_LOCAL_SETTLEMENT_ERROR_SYMBOL]: true,
    })
    const foreignCodeError = Object.assign(new Error('code-only settlement failure'), {
      code: 'ACP_LOCAL_SETTLEMENT_FAILED',
    })
    expect(foreignBrandError instanceof AcpLocalSettlementError).toBe(false)
    expect(isAcpLocalSettlementError(foreignBrandError)).toBe(true)
    expect(isAcpLocalSettlementError(foreignCodeError)).toBe(true)
    expect(isAcpLocalSettlementError(new Error('unrelated'))).toBe(false)

    // 2) LocalSettlementOwner stack restores previous live owner when a newer owner rolls back.
    const ownerRoot = new LocalSettlementOwner()
    const sink1 = { id: 'sink-1' }
    const sink2 = { id: 'sink-2' }
    const seenSinks: string[] = []
    let writable = false
    const retire1 = ownerRoot.registerSink('profile-x', {}, sink1)
    await expect(
      ownerRoot.settle(
        'sess-rollback',
        'task-1',
        async (sink: { id: string }) => {
          seenSinks.push(sink.id)
          if (!writable) throw new Error('disk locked')
        },
        {},
        () => undefined,
        sink1,
        'profile-x',
      ),
    ).rejects.toSatisfy(isAcpLocalSettlementError)

    // A candidate registers sink2 and then rolls back -> sink1 must be restored and complete the task!
    const retire2 = ownerRoot.registerSink('profile-x', {}, sink2)
    writable = true
    await retire2()
    await ownerRoot.wait('sess-rollback')
    expect(ownerRoot.status('sess-rollback')).toBeUndefined()
    expect(seenSinks.at(-1)).toMatch(/^sink-[12]$/)
    await retire1()
    await ownerRoot.close()

    // 3) Transient settlement failure on G1 hands off cleanly to G2 after swap with zero duplicate execution.
    const ledger = new MemoryLedger()
    ledger.failSettle = true
    const abort = new AbortController()
    const settleTurn = makeLoggedTurn('sess-settle', 'work', { signal: abort.signal })
    const { manager, continuity, profile } = createManagerFixture({
      ledger,
      sessionOf: () => settleTurn.session,
    })

    const makeRuntime = (_opts: unknown, tag: string): AcpProfileRuntime => ({
      acpSessionId: `acp-${tag}`,
      async start() {
        return undefined
      },
      async prompt(_content, onUpdate) {
        onUpdate({
          sessionId: `acp-${tag}`,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `ok-${tag}` } },
        })
        return { stopReason: 'end_turn' }
      },
      async close() {
        return undefined
      },
    })

    await manager.initialize(makeSwappableNamespace('G1', makeRuntime))
    manager.prepareProfile('test')
    const proxy = manager.getOrCreateProxy('test', () => profile)
    manager.activateProfile('test')

    // Foreground settlement fails (3 attempts) while turn 1 runs with an abort signal on settlement wait.
    const run1 = (async () => {
      for await (const _chunk of proxy.stream(settleTurn.request)) {
        // consume
      }
    })()
    // Wait until status transitions to storage-error, then abort only the UI wait so task stays queued in continuity.settlements.
    await vi.waitFor(() => {
      expect(continuity.settlements.status('sess-settle')).toBe('storage-error')
    })
    abort.abort(new DOMException('Stop waiting', 'AbortError'))
    await run1.catch(() => undefined)
    const callsBeforeSwap = ledger.settleCalls
    expect(callsBeforeSwap).toBe(3)

    // Storage recovers, then we swap G1 -> G2. G2's commit activates G2's sink which drains the queued task ONCE!
    ledger.failSettle = false
    const token2 = await manager.slot.stage(manager.buildCandidateFromNamespace(makeSwappableNamespace('G2', makeRuntime), 'G2'))
    manager.slot.commit(token2)

    await continuity.settlements.wait('sess-settle')
    expect(continuity.settlements.status('sess-settle')).toBeUndefined()
    // Exactly 1 successful settle after the 3 failed foreground attempts (zero duplicate settlement!).
    expect(ledger.settleCalls).toBe(callsBeforeSwap + 1)
    await manager.slot.waitDrained()
    await manager.dispose()
  })

  it('rolls back failed candidate stage (ABI mismatch or ready() throw) without disturbing active G1 or LocalSettlementOwner', async () => {
    const afterFailTurn = makeLoggedTurn('sess-after-fail', 'still G1')
    const { manager, continuity, profile } = createManagerFixture({
      sessionOf: () => afterFailTurn.session,
    })
    let g1Disposed = false
    let failedCandidateDisposed = false

    const makeRuntime = (_opts: unknown, tag: string): AcpProfileRuntime => ({
      acpSessionId: `acp-${tag}`,
      async start() {
        return undefined
      },
      async prompt(_content, onUpdate) {
        onUpdate({
          sessionId: `acp-${tag}`,
          update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `alive-${tag}` } },
        })
        return { stopReason: 'end_turn' }
      },
      async close() {
        return undefined
      },
    })

    await manager.initialize(makeSwappableNamespace('G1', makeRuntime, { onDispose: () => { g1Disposed = true } }))
    manager.prepareProfile('test')
    const proxy = manager.getOrCreateProxy('test', () => profile)
    manager.activateProfile('test')

    // 1) ABI mismatch rejected before touching G1.
    const badAbiNs = makeSwappableNamespace('bad-abi', makeRuntime, { abiVersion: 'acp-profile-runtime.v999' })
    await expect(manager.slot.stage(manager.buildCandidateFromNamespace(badAbiNs, 'bad-abi'))).rejects.toThrow(
      /ABI mismatch/,
    )

    // 2) Candidate ready() throws -> candidate disposed, G1 stays active and settlement owner untouched.
    const failingReadyNs = makeSwappableNamespace('failing-ready', makeRuntime, {
      ready: async () => {
        throw new Error('candidate warmup exploded')
      },
      onDispose: () => {
        failedCandidateDisposed = true
      },
    })
    await expect(manager.slot.stage(manager.buildCandidateFromNamespace(failingReadyNs, 'failing-ready'))).rejects.toThrow(
      'candidate warmup exploded',
    )
    expect(failedCandidateDisposed).toBe(true)
    expect(g1Disposed).toBe(false)
    expect(manager.slot.snapshot().active?.label).toBe('G1')

    // G1 continues serving turns and LocalSettlementOwner works normally.
    const chunks: StreamChunk[] = []
    for await (const chunk of proxy.stream(afterFailTurn.request)) chunks.push(chunk)
    expect(chunks.some((c) => c.type === 'text-delta' && c.text === 'alive-G1')).toBe(true)
    expect(continuity.settlements.status('sess-after-fail')).toBeUndefined()

    await manager.dispose()
  })

  it('resolves pending AntigravityMainTranscriptSync.finishDshTurn waiters cleanly on dispose() without hanging', async () => {
    const sync = new AntigravityMainTranscriptSync({
      profileId: 'antigravity',
      getSessions: () => undefined,
      isSessionBusy: () => false,
    })
    const acpSessionId = '11111111-2222-3333-4444-555555555555'
    const lease = sync.beginDshTurn('dsh-session-1', acpSessionId)
    expect(sync.hasActiveDshTurn('dsh-session-1')).toBe(true)

    const finishing = sync.finishDshTurn('dsh-session-1', acpSessionId, lease, { settleDelayMs: 60_000 })
    // Disposing while settle timer is pending MUST resolve the waiter immediately instead of hanging.
    sync.dispose()
    const result = await Promise.race([
      finishing,
      new Promise<'HUNG'>((resolve) => setTimeout(() => resolve('HUNG'), 250)),
    ])
    expect(result).not.toBe('HUNG')
    expect(result).toEqual({ checkpoints: 0, externalTurns: 0, watermark: -1 })
    expect(sync.hasActiveDshTurn('dsh-session-1')).toBe(false)
  })

  it('fails closed on initial LLM registration failure without preempting LocalSettlementOwner, and supports legacy hosts without ctx.kernel.generations', async () => {
    // Part A: Initial registration failure rejects installInstalledProfileRegistry and never preempts existing settlement sink.
    const ctxFail = new Context()
    contexts.push(ctxFail)
    const homeA = mkdtempSync(join(tmpdir(), 'acp-micro-gen-fail-'))
    dirs.push(homeA)
    ctxFail.provide('dshHomePath', (...parts: string[]) => join(homeA, ...parts))
    await ctxFail.plugin(SessionProjectionRegistry)
    vi.spyOn(ctxFail.logger, 'error').mockImplementation(() => undefined)
    ctxFail.provide('llm', {
      listProviders: () => [],
      registerAdapter: () => {
        throw new Error('route collision on startup')
      },
    } as never)

    // Pre-register an existing sink on host continuity to prove failed startup does not preempt it.
    const { ensureHostContinuity } = await import('../../../src/host/composition/host-continuity.ts')
    const continuity = ensureHostContinuity(ctxFail)
    const existingSink = { existing: true }
    const retireExisting = continuity.settlements.registerSink('devin', {}, existingSink)

    await expect(
      installInstalledProfileRegistry(ctxFail, {
        agents: { get: () => ({ devin: makeProfile('Devin') }) },
        aiApproval: { get: () => false },
        devinReviewModel: { get: () => 'swe-2-high' },
      }),
    ).rejects.toThrow('route collision on startup')

    // Existing settlement sink is still active and undisturbed.
    let usedSink: unknown
    await continuity.settlements.settle(
      'sess-existing',
      'k1',
      async (sink) => {
        usedSink = sink
      },
      {},
      () => undefined,
      existingSink,
      'devin',
    )
    expect(usedSink).toBe(existingSink)
    await retireExisting()

    // Part B: Legacy host without ctx.kernel.generations boots cleanly with LocalGenerationSlot.
    const ctxLegacy = new Context()
    contexts.push(ctxLegacy)
    const homeB = mkdtempSync(join(tmpdir(), 'acp-micro-gen-legacy-'))
    dirs.push(homeB)
    ctxLegacy.provide('dshHomePath', (...parts: string[]) => join(homeB, ...parts))
    await ctxLegacy.plugin(SessionProjectionRegistry)
    const registered: ProfileAdapterSlotProxy[] = []
    ctxLegacy.provide('llm', {
      listProviders: () => [],
      registerAdapter: (_routes: string[], adapter: ProfileAdapterSlotProxy) => {
        registered.push(adapter)
        return Object.assign(() => undefined, { replace: () => undefined })
      },
    } as never)

    const registry = await installInstalledProfileRegistry(ctxLegacy, {
      agents: { get: () => ({ codex: makeProfile('Codex') }) },
      aiApproval: { get: () => false },
      devinReviewModel: { get: () => 'swe-2-high' },
    })
    await expect(registry.ready).resolves.toBeUndefined()
    expect(registered).toHaveLength(1)
    expect(registered[0]).toBeInstanceOf(ProfileAdapterSlotProxy)
    expect(registry.generationSlot).toBeInstanceOf(LocalGenerationSlot)
    expect(registry.generationSlot?.snapshot().active?.state).toBe('active')
  })
})
