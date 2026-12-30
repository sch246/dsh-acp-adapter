/**
 * Stable-shell micro-generation controller and `ProfileAdapterSlotProxy`.
 *
 * Bridges `@zaimokuza/dsh-acp-adapter` to Cordis' thin `ctx.kernel.generations`
 * `GenerationSlot` primitive when running on a micro-gen-capable DSH host, and
 * falls back cleanly to a local in-process `LocalGenerationSlot` shim on older
 * DSH hosts without `ctx.kernel.generations`.
 */
/// <reference types="node" />

import type { Context } from '@deepseek-ai/cordis'
import { LlmAdapter, LlmError } from '@deepseek-ai/dsh-llm'
import type {
  GenerateOptions,
  LlmCallConfig,
  LlmModelInfo,
  LlmProviderInfo,
  LlmResolvedModelInfo,
  ResolvedRetryPolicy,
  StreamChunk,
} from '@deepseek-ai/dsh-llm'
import type { AcpAgentConfig } from '../../domain/session/agent-config.ts'
import type { AcpRuntimeLifecycleConfig } from './config.ts'
import type { AcpAgentSessionOptionWrite, AcpAgentSessionSnapshotView } from '../../contract/remote.ts'
import type { AcpBindingData, AcpRecoveryState } from '../../persistence/sidecar.ts'
import type { AcpProbeCacheEntry } from './llm-stub.ts'
import { getSelfPluginEntry } from '../kernel-seam.ts'
import { AntigravitySubagentTracker } from '../subagent/antigravity-watcher.ts'
import { AntigravityMainTranscriptSync } from '../subagent/antigravity-main-sync.ts'
import {
  ACP_SWAPPABLE_ABI_VERSION,
  type AcpLocalSettlementViewStatus,
  type AcpRetainedOperationHandle,
  type AcpShellAntigravityWatchers,
  type AcpSwappableGeneration,
  type AcpSwappableHostDeps,
  type AcpSwappableModuleNamespace,
  type AcpSwappableProfileAdapter,
  type KernelGenerationCandidate,
  type KernelGenerationSlot,
  type KernelGenerationSlotOptions,
  type KernelGenerationSlotRegistry,
  type KernelGenerationSlotSnapshot,
  type KernelMicroGenerationSnapshot,
  type KernelMicroGenerationState,
  type KernelOperationalLease,
  type KernelOperationalLeaseInfo,
  type KernelOperationalLeaseMetadata,
  type KernelStagedGenerationToken,
} from './micro-gen-abi.ts'

/** Resolve the canonical `file://` URL of the swappable entry beside this module (.ts in Vitest/tsx, .js in built lib/). */
export function resolveSwappableEntryUrl(): string {
  const suffix = import.meta.url.endsWith('.ts') ? '.ts' : '.js'
  return new URL(`./profile-adapter-swappable${suffix}`, import.meta.url).href
}

/** Validate a freshly imported swappable module namespace and check its ABI contract. */
export function validateSwappableModuleNamespace(moduleNamespace: unknown): AcpSwappableModuleNamespace {
  if (typeof moduleNamespace !== 'object' || moduleNamespace === null) {
    throw new Error('ACP swappable entry did not export a module namespace object')
  }
  const abiVersion = Reflect.get(moduleNamespace, 'ACP_SWAPPABLE_ABI_VERSION')
  const factory = Reflect.get(moduleNamespace, 'createSwappableProfileRuntime')
  if (typeof abiVersion !== 'string') {
    throw new Error('ACP swappable entry is missing string export ACP_SWAPPABLE_ABI_VERSION')
  }
  if (typeof factory !== 'function') {
    throw new Error('ACP swappable entry is missing function export createSwappableProfileRuntime')
  }
  return {
    ACP_SWAPPABLE_ABI_VERSION: abiVersion,
    createSwappableProfileRuntime: factory as AcpSwappableModuleNamespace['createSwappableProfileRuntime'],
  }
}

interface LocalInternalGeneration<TImpl> {
  readonly generationId: number
  state: KernelMicroGenerationState
  impl: TImpl | undefined
  disposeFn: ((impl: TImpl) => void | Promise<void>) | undefined
  readonly label: string | undefined
  readonly abiVersion: string | undefined
  readonly createdAt: number
  committedAt: number | undefined
  drainingAt: number | undefined
  stalledAt: number | undefined
  retiredAt: number | undefined
  disposeCount: number
  disposingPromise: Promise<void> | undefined
  readonly leases: Map<number, KernelOperationalLeaseInfo>
}

function toLocalSnapshot<TImpl>(gen: LocalInternalGeneration<TImpl>): KernelMicroGenerationSnapshot {
  return {
    generationId: gen.generationId,
    state: gen.state,
    label: gen.label,
    abiVersion: gen.abiVersion,
    activeLeases: gen.leases.size,
    heldLeases: [...gen.leases.values()],
    createdAt: gen.createdAt,
    committedAt: gen.committedAt,
    drainingAt: gen.drainingAt,
    stalledAt: gen.stalledAt,
    retiredAt: gen.retiredAt,
    disposeCount: gen.disposeCount,
  }
}

/**
 * Fallback in-process `GenerationSlot` used when running on an older DSH host
 * that does not yet expose `ctx.kernel.generations`.
 */
export class LocalGenerationSlot<TImpl = unknown> implements KernelGenerationSlot<TImpl> {
  readonly name: string
  readonly abiVersion: string | undefined
  readonly ownerEntryId: string | undefined
  readonly swappableEntryUrl: string | undefined
  private readonly maxRetiredHistory: number
  private nextGenId = 0
  private nextLeaseId = 0
  private active: LocalInternalGeneration<TImpl> | undefined
  private draining: LocalInternalGeneration<TImpl> | undefined
  private staged: LocalInternalGeneration<TImpl> | undefined
  private disposed = false
  private readonly recentRetired: KernelMicroGenerationSnapshot[] = []
  private readonly drainWaiters = new Set<() => void>()

  constructor(options: KernelGenerationSlotOptions<TImpl>) {
    this.name = options.name
    this.abiVersion = options.abiVersion
    this.ownerEntryId = options.ownerEntryId
    this.swappableEntryUrl = options.swappableEntryUrl
    this.maxRetiredHistory = Math.max(1, options.maxRetiredHistory ?? 16)
  }

  canStage(): boolean {
    return !this.disposed && this.draining === undefined && this.staged === undefined
  }

  get activeGenerationId(): number | undefined {
    return this.active?.generationId
  }

  get drainingGenerationId(): number | undefined {
    return this.draining?.generationId
  }

  async stage(candidate: KernelGenerationCandidate<TImpl>): Promise<KernelStagedGenerationToken> {
    if (this.disposed) throw new Error(`GenerationSlot "${this.name}" is disposed`)
    if (this.draining !== undefined) {
      throw new Error(`GenerationSlot "${this.name}" is busy (draining gen=${this.draining.generationId})`)
    }
    if (this.staged !== undefined) {
      throw new Error(`GenerationSlot "${this.name}" is busy (staged gen=${this.staged.generationId})`)
    }
    if (this.abiVersion !== undefined && candidate.abiVersion !== this.abiVersion) {
      await this.safeDispose(candidate.impl, candidate.dispose)
      throw new Error(
        `GenerationSlot "${this.name}" ABI mismatch: expected "${this.abiVersion}", got "${candidate.abiVersion ?? 'undefined'}"`,
      )
    }

    const gen: LocalInternalGeneration<TImpl> = {
      generationId: ++this.nextGenId,
      state: 'staged',
      impl: candidate.impl,
      disposeFn: candidate.dispose,
      label: candidate.label,
      abiVersion: candidate.abiVersion,
      createdAt: Date.now(),
      committedAt: undefined,
      drainingAt: undefined,
      stalledAt: undefined,
      retiredAt: undefined,
      disposeCount: 0,
      disposingPromise: undefined,
      leases: new Map(),
    }
    this.staged = gen
    const expectedActiveId = this.active?.generationId
    if (candidate.ready) {
      try {
        await candidate.ready()
      } catch (error) {
        if (this.staged === gen) this.staged = undefined
        await this.retire(gen, false)
        throw error
      }
    }
    if (this.disposed || this.staged !== gen) {
      if (this.staged === gen) this.staged = undefined
      await this.retire(gen, false)
      throw new Error(`GenerationSlot "${this.name}" is disposed`)
    }
    return {
      slotName: this.name,
      generationId: gen.generationId,
      expectedActiveId,
    }
  }

  commit(token: KernelStagedGenerationToken): KernelMicroGenerationSnapshot {
    if (this.disposed) throw new Error(`GenerationSlot "${this.name}" is disposed`)
    if (token.slotName !== this.name) throw new Error(`GenerationSlot commit token mismatch: "${token.slotName}"`)
    const staged = this.staged
    if (!staged || staged.generationId !== token.generationId) {
      throw new Error(`GenerationSlot "${this.name}" has no matching staged generation #${token.generationId}`)
    }
    if (this.active?.generationId !== token.expectedActiveId) {
      throw new Error(
        `GenerationSlot "${this.name}" CAS failed: expected active=${token.expectedActiveId}, actual=${this.active?.generationId}`,
      )
    }
    const previous = this.active
    const now = Date.now()
    staged.state = 'active'
    staged.committedAt = now
    this.staged = undefined
    this.active = staged
    if (previous) {
      previous.state = 'draining'
      previous.drainingAt = now
      this.draining = previous
      if (previous.leases.size === 0) void this.retire(previous, true)
    }
    return toLocalSnapshot(staged)
  }

  async abortStage(token?: KernelStagedGenerationToken): Promise<boolean> {
    const staged = this.staged
    if (!staged) return false
    if (token && staged.generationId !== token.generationId) return false
    this.staged = undefined
    await this.retire(staged, false)
    return true
  }

  async swap(candidate: KernelGenerationCandidate<TImpl>): Promise<KernelMicroGenerationSnapshot> {
    const token = await this.stage(candidate)
    try {
      return this.commit(token)
    } catch (error) {
      await this.abortStage(token)
      throw error
    }
  }

  acquire(meta?: KernelOperationalLeaseMetadata): KernelOperationalLease<TImpl> {
    if (this.disposed || !this.active || this.active.impl === undefined) {
      throw new Error(`GenerationSlot "${this.name}" has no active generation`)
    }
    const gen = this.active
    const impl = gen.impl as TImpl
    const leaseId = ++this.nextLeaseId
    gen.leases.set(leaseId, {
      leaseId,
      label: meta?.label,
      kind: meta?.kind,
      acquiredAt: Date.now(),
    })
    let released = false
    const release = (): void => {
      if (released) return
      released = true
      gen.leases.delete(leaseId)
      if ((gen.state === 'draining' || gen.state === 'stalled') && gen.leases.size === 0) {
        void this.retire(gen, true)
      }
    }
    return {
      leaseId,
      generationId: gen.generationId,
      impl,
      get released() {
        return released
      },
      release,
    }
  }

  async withLease<TResult>(
    operation: (impl: TImpl, lease: KernelOperationalLease<TImpl>) => TResult | Promise<TResult>,
    meta?: KernelOperationalLeaseMetadata,
  ): Promise<TResult> {
    const lease = this.acquire(meta)
    try {
      return await operation(lease.impl, lease)
    } finally {
      lease.release()
    }
  }

  async waitDrained(): Promise<void> {
    if (this.draining === undefined) return
    if (this.draining.disposingPromise) {
      await this.draining.disposingPromise
      return
    }
    await new Promise<void>((resolve) => {
      this.drainWaiters.add(resolve)
    })
  }

  snapshot(): KernelGenerationSlotSnapshot {
    return {
      name: this.name,
      abiVersion: this.abiVersion,
      ownerEntryId: this.ownerEntryId,
      swappableEntryUrl: this.swappableEntryUrl,
      active: this.active ? toLocalSnapshot(this.active) : undefined,
      draining: this.draining ? toLocalSnapshot(this.draining) : undefined,
      staged: this.staged ? toLocalSnapshot(this.staged) : undefined,
      recentRetired: [...this.recentRetired],
    }
  }

  async dispose(): Promise<void> {
    if (this.disposed) return
    this.disposed = true
    const targets = [this.staged, this.active, this.draining].filter(
      (g): g is LocalInternalGeneration<TImpl> => g !== undefined,
    )
    this.staged = undefined
    this.active = undefined
    this.draining = undefined
    await Promise.allSettled(targets.map((g) => this.retire(g, false)))
    this.notifyDrainWaiters()
  }

  private async retire(gen: LocalInternalGeneration<TImpl>, recordHistory: boolean): Promise<void> {
    if (gen.disposingPromise) return gen.disposingPromise
    const run = async () => {
      const impl = gen.impl
      const disposeFn = gen.disposeFn
      gen.impl = undefined
      gen.disposeFn = undefined
      if (impl !== undefined && disposeFn) {
        gen.disposeCount += 1
        await this.safeDispose(impl, disposeFn)
      }
      gen.state = 'retired'
      gen.retiredAt = Date.now()
      if (recordHistory) {
        this.recentRetired.push(toLocalSnapshot(gen))
        if (this.recentRetired.length > this.maxRetiredHistory) {
          this.recentRetired.splice(0, this.recentRetired.length - this.maxRetiredHistory)
        }
      }
      if (this.draining === gen) {
        this.draining = undefined
        this.notifyDrainWaiters()
      }
    }
    gen.disposingPromise = run()
    return gen.disposingPromise
  }

  private async safeDispose(impl: TImpl, disposeFn?: (impl: TImpl) => void | Promise<void>): Promise<void> {
    if (!disposeFn) return
    try {
      await disposeFn(impl)
    } catch {
      /* disposal errors are contained so retirement always completes */
    }
  }

  private notifyDrainWaiters(): void {
    const waiters = [...this.drainWaiters]
    this.drainWaiters.clear()
    for (const resolve of waiters) resolve()
  }
}

/**
 * Coordinates top-level `OperationalLease` tokens and nested sub-operations
 * (suspended handoffs, pending terminal responses, cancelled runtime retirement,
 * active host tool calls, and local settlement writes) for ONE generation.
 *
 * Guarantees that a draining generation keeps at least one real `OperationalLease`
 * held on the kernel `GenerationSlot` until ALL nested sub-operations complete,
 * without ever calling `slot.acquire()` against a newer generation.
 */
class GenerationLeaseCoordinator {
  private readonly topLeases = new Set<KernelOperationalLease<AcpSwappableGeneration>>()
  private readonly subOps = new Set<symbol>()
  private deferredAnchorLease: KernelOperationalLease<AcpSwappableGeneration> | undefined
  private disposed = false

  constructor(
    private readonly generation: AcpSwappableGeneration,
    private readonly acquireActiveLease: (
      meta: KernelOperationalLeaseMetadata,
    ) => KernelOperationalLease<AcpSwappableGeneration> | undefined,
  ) {}

  trackTopLease(lease: KernelOperationalLease<AcpSwappableGeneration>): () => void {
    this.topLeases.add(lease)
    let released = false
    return () => {
      if (released) return
      released = true
      this.topLeases.delete(lease)
      if (!this.disposed && this.topLeases.size === 0 && this.subOps.size > 0 && this.deferredAnchorLease === undefined) {
        this.deferredAnchorLease = lease
        return
      }
      lease.release()
    }
  }

  retainSubOperation(meta: { readonly kind: string; readonly label?: string }): AcpRetainedOperationHandle | undefined {
    if (this.disposed) return undefined
    if (this.topLeases.size === 0 && this.deferredAnchorLease === undefined) {
      const anchor = this.acquireActiveLease(meta)
      if (anchor !== undefined) {
        if (anchor.impl === this.generation) {
          this.deferredAnchorLease = anchor
        } else {
          // Another generation is already active; do not pin the newer generation for this draining one.
          anchor.release()
        }
      }
    }
    const token = Symbol(meta.label ?? meta.kind)
    this.subOps.add(token)
    let released = false
    return {
      release: () => {
        if (released) return
        released = true
        this.subOps.delete(token)
        if (this.subOps.size === 0 && this.topLeases.size === 0 && this.deferredAnchorLease !== undefined) {
          const anchor = this.deferredAnchorLease
          this.deferredAnchorLease = undefined
          anchor.release()
        }
      },
    }
  }

  markDisposed(): void {
    this.disposed = true
    const anchor = this.deferredAnchorLease
    this.deferredAnchorLease = undefined
    anchor?.release()
  }
}

interface GenerationRecord {
  readonly generation: AcpSwappableGeneration
  readonly coordinator: GenerationLeaseCoordinator
  generationId: number | undefined
  activated: boolean
  retired: boolean
  readonly discoveryUnsubs: Map<string, () => void>
}

interface KernelWithGenerations {
  readonly generations?: KernelGenerationSlotRegistry
}

function readKernelGenerations(ctx: Context): KernelGenerationSlotRegistry | undefined {
  const kernel = (ctx as Context & { readonly kernel?: KernelWithGenerations }).kernel
  const registry = kernel?.generations
  if (
    registry !== undefined &&
    typeof registry.register === 'function' &&
    typeof registry.get === 'function' &&
    typeof registry.unregister === 'function'
  ) {
    return registry
  }
  return undefined
}

const abandonedPrepareLeaseRegistry = new FinalizationRegistry<() => void>((release) => {
  release()
})

/**
 * Stable shell manager owning the single `GenerationSlot`, tracking active and
 * draining generations, managing shell-owned Antigravity watchers, and vending
 * stable `ProfileAdapterSlotProxy` instances registered once with `ctx.llm`.
 */
export class AcpMicroGenerationManager {
  readonly slot: KernelGenerationSlot<AcpSwappableGeneration>
  readonly usingKernelSlot: boolean
  readonly swappableEntryUrl: string
  private readonly kernelRegistry: KernelGenerationSlotRegistry | undefined
  private readonly recordsByImpl = new WeakMap<AcpSwappableGeneration, GenerationRecord>()
  private activeRecord: GenerationRecord | undefined
  private readonly drainingRecords = new Set<GenerationRecord>()
  private readonly discoveryListenersByProfile = new Map<string, Set<() => void>>()
  private readonly watchersByProfile = new Map<string, AcpShellAntigravityWatchers>()
  private readonly proxies = new Map<string, ProfileAdapterSlotProxy>()
  private disposed = false

  constructor(
    ctx: Context,
    private readonly deps: Omit<AcpSwappableHostDeps, 'getAntigravityWatchers'>,
    options?: {
      readonly slotName?: string
      readonly swappableEntryUrl?: string
    },
  ) {
    this.swappableEntryUrl = options?.swappableEntryUrl ?? resolveSwappableEntryUrl()
    const ownerEntryId = getSelfPluginEntry(ctx)?.id
    const baseName = options?.slotName ?? (ownerEntryId ? `dsh-acp-adapter:${ownerEntryId}` : 'dsh-acp-adapter')
    const registry = readKernelGenerations(ctx)
    this.kernelRegistry = registry
    this.usingKernelSlot = registry !== undefined

    const slotOptions: KernelGenerationSlotOptions<AcpSwappableGeneration> = {
      name: this.pickUniqueSlotName(registry, baseName),
      abiVersion: ACP_SWAPPABLE_ABI_VERSION,
      ...(ownerEntryId === undefined ? {} : { ownerEntryId }),
      swappableEntryUrl: this.swappableEntryUrl,
      buildCandidate: (moduleNamespace) => this.buildCandidateFromNamespace(moduleNamespace),
    }

    this.slot = registry !== undefined ? registry.register(slotOptions) : new LocalGenerationSlot(slotOptions)
    this.hookSlotCommit()
  }

  private pickUniqueSlotName(registry: KernelGenerationSlotRegistry | undefined, baseName: string): string {
    if (registry === undefined || registry.get(baseName) === undefined) return baseName
    let suffix = 2
    while (registry.get(`${baseName}#${suffix}`) !== undefined) suffix += 1
    return `${baseName}#${suffix}`
  }

  private hookSlotCommit(): void {
    const rawCommit = this.slot.commit.bind(this.slot)
    try {
      this.slot.commit = (token: KernelStagedGenerationToken): KernelMicroGenerationSnapshot => {
        const snapshot = rawCommit(token)
        this.syncCommittedGeneration(snapshot.generationId)
        return snapshot
      }
    } catch {
      // If a host freezes its slot instance, lazy activation on acquire() still reconciles state.
    }
  }

  private syncCommittedGeneration(expectedGenId?: number): void {
    if (this.disposed) return
    let lease: KernelOperationalLease<AcpSwappableGeneration> | undefined
    try {
      lease = this.slot.acquire({ kind: 'generation-commit-sync', label: this.slot.name })
    } catch {
      return
    }
    try {
      if (expectedGenId !== undefined && lease.generationId !== expectedGenId) return
      this.ensureGenerationActivated(lease.generationId, lease.impl)
    } finally {
      lease.release()
    }
  }

  private ensureGenerationActivated(generationId: number, impl: AcpSwappableGeneration): GenerationRecord {
    const record = this.recordsByImpl.get(impl)
    if (record === undefined) {
      throw new Error(`Unknown ACP swappable generation #${generationId}`)
    }
    record.generationId = generationId
    if (this.activeRecord !== record) {
      const previous = this.activeRecord
      this.activeRecord = record
      if (previous !== undefined && !previous.retired) {
        this.drainingRecords.add(previous)
        this.detachDiscoveryListeners(previous)
      }
    }
    if (!record.activated) {
      record.activated = true
      const activeProfileIds = this.deps.listActiveProfileIds()
      impl.activateAll(activeProfileIds)
      this.attachDiscoveryListeners(record)
    }
    return record
  }

  private attachDiscoveryListeners(record: GenerationRecord): void {
    for (const [profileId, listeners] of this.discoveryListenersByProfile) {
      if (listeners.size === 0) continue
      this.ensureProfileDiscoveryBridge(record, profileId)
    }
  }

  private ensureProfileDiscoveryBridge(record: GenerationRecord, profileId: string): void {
    if (record.discoveryUnsubs.has(profileId) || record.retired) return
    const adapter = record.generation.ensureProfile(profileId)
    const unsub = adapter.subscribeDiscoveryChanges(() => {
      const listeners = this.discoveryListenersByProfile.get(profileId)
      if (!listeners) return
      for (const listener of [...listeners]) {
        try {
          listener()
        } catch {
          /* subscriber error cannot block other discovery listeners */
        }
      }
    })
    record.discoveryUnsubs.set(profileId, unsub)
  }

  private detachDiscoveryListeners(record: GenerationRecord): void {
    for (const unsub of record.discoveryUnsubs.values()) {
      try {
        unsub()
      } catch {
        /* best effort */
      }
    }
    record.discoveryUnsubs.clear()
  }

  /** Build a `GenerationCandidate` from a freshly imported swappable module namespace. */
  buildCandidateFromNamespace(
    moduleNamespace: unknown,
    label?: string,
  ): KernelGenerationCandidate<AcpSwappableGeneration> {
    const ns = validateSwappableModuleNamespace(moduleNamespace)
    let coordinator: GenerationLeaseCoordinator | undefined
    const fullDeps: AcpSwappableHostDeps = {
      ...this.deps,
      getAntigravityWatchers: (profileId) => this.getOrCreateAntigravityWatchers(profileId),
    }
    const generation = ns.createSwappableProfileRuntime(fullDeps, {
      retainOperation: (meta) => coordinator?.retainSubOperation(meta),
    })
    coordinator = new GenerationLeaseCoordinator(generation, (meta) => {
      if (this.disposed) return undefined
      try {
        return this.slot.acquire(meta)
      } catch {
        return undefined
      }
    })
    const record: GenerationRecord = {
      generation,
      coordinator,
      generationId: undefined,
      activated: false,
      retired: false,
      discoveryUnsubs: new Map(),
    }
    this.recordsByImpl.set(generation, record)

    const resolvedLabel = generation.label ?? label
    return {
      impl: generation,
      abiVersion: ns.ACP_SWAPPABLE_ABI_VERSION,
      ...(resolvedLabel === undefined ? {} : { label: resolvedLabel }),
      ...(generation.ready === undefined ? {} : { ready: generation.ready }),
      dispose: async (impl) => {
        const rec = this.recordsByImpl.get(impl)
        if (rec !== undefined) {
          rec.retired = true
          rec.coordinator.markDisposed()
          this.detachDiscoveryListeners(rec)
          this.drainingRecords.delete(rec)
          if (this.activeRecord === rec) this.activeRecord = undefined
        }
        await impl.dispose()
      },
    }
  }

  /** Dynamically load and commit the initial swappable generation during plugin startup. */
  async initialize(initialNamespace?: unknown): Promise<void> {
    const ns = initialNamespace ?? (await import(this.swappableEntryUrl))
    const candidate = this.buildCandidateFromNamespace(ns, 'initial')
    const snapshot = await this.slot.swap(candidate)
    this.syncCommittedGeneration(snapshot.generationId)
  }

  /** Acquire a tracked top-level lease on the active generation. */
  acquireTopLease(meta: KernelOperationalLeaseMetadata): {
    readonly generation: AcpSwappableGeneration
    readonly record: GenerationRecord
    readonly generationId: number
    readonly release: () => void
  } {
    const lease = this.slot.acquire(meta)
    try {
      const record = this.ensureGenerationActivated(lease.generationId, lease.impl)
      const release = record.coordinator.trackTopLease(lease)
      return {
        generation: lease.impl,
        record,
        generationId: lease.generationId,
        release,
      }
    } catch (error) {
      lease.release()
      throw error
    }
  }

  /** Run a finite operation against the active generation under an operational lease. */
  async withActiveGeneration<TResult>(
    meta: KernelOperationalLeaseMetadata,
    fn: (generation: AcpSwappableGeneration, record: GenerationRecord) => TResult | Promise<TResult>,
  ): Promise<TResult> {
    const acquired = this.acquireTopLease(meta)
    try {
      return await fn(acquired.generation, acquired.record)
    } finally {
      acquired.release()
    }
  }

  /** Synchronously read active and draining generations for read-only status / busy checks. */
  liveGenerations(): readonly GenerationRecord[] {
    const result: GenerationRecord[] = []
    if (this.activeRecord !== undefined && !this.activeRecord.retired) result.push(this.activeRecord)
    for (const rec of this.drainingRecords) {
      if (!rec.retired) result.push(rec)
    }
    return result
  }

  /** Find a draining generation that currently owns a suspended `StreamHandoff` for `(profileId, sessionId)`. */
  findDrainingHandoffOwner(
    profileId: string,
    sessionId: string,
  ): { readonly record: GenerationRecord; readonly adapter: AcpSwappableProfileAdapter } | undefined {
    for (const rec of this.drainingRecords) {
      if (rec.retired) continue
      const adapter = rec.generation.peekProfile(profileId)
      if (adapter?.hasSuspendedHandoff(sessionId) === true) {
        return { record: rec, adapter }
      }
    }
    return undefined
  }

  /** Obtain (or create) shell-owned Antigravity watchers for a profile so micro-gen swaps preserve them. */
  getOrCreateAntigravityWatchers(profileId: string): AcpShellAntigravityWatchers {
    let watchers = this.watchersByProfile.get(profileId)
    if (watchers !== undefined) return watchers
    const subagents = new AntigravitySubagentTracker({
      ...(this.deps.sidecar === undefined ? {} : { sidecar: this.deps.sidecar }),
      profileId,
      getLiveWriter: this.deps.getAntigravityLiveWriter,
      onChildSettled: ({ parentDshSessionId }) => {
        if (typeof parentDshSessionId !== 'string') return
        for (const rec of this.liveGenerations()) {
          rec.generation.peekProfile(profileId)?.notifyAntigravityBackgroundActivity(parentDshSessionId)
        }
      },
      log: this.deps.log,
    })
    const mainSync = new AntigravityMainTranscriptSync({
      ...(this.deps.sidecar === undefined ? {} : { sidecar: this.deps.sidecar }),
      profileId,
      getSessions: this.deps.getSessions as never,
      isSessionBusy: (dshSessionId) =>
        this.liveGenerations().some((rec) => rec.generation.peekProfile(profileId)?.hasBusySession(dshSessionId) === true),
      log: this.deps.log,
    })
    watchers = { subagents, mainSync }
    this.watchersByProfile.set(profileId, watchers)
    return watchers
  }

  disposeProfileWatchers(profileId: string): void {
    const watchers = this.watchersByProfile.get(profileId)
    if (watchers === undefined) return
    this.watchersByProfile.delete(profileId)
    watchers.subagents.dispose()
    watchers.mainSync.dispose()
  }

  /** Obtain or create the stable `ProfileAdapterSlotProxy` for `profileId`. */
  getOrCreateProxy(profileId: string, readConfig: () => AcpAgentConfig | undefined): ProfileAdapterSlotProxy {
    let proxy = this.proxies.get(profileId)
    if (proxy !== undefined) return proxy
    proxy = new ProfileAdapterSlotProxy(profileId, readConfig, this)
    this.proxies.set(profileId, proxy)
    return proxy
  }

  getProxy(profileId: string): ProfileAdapterSlotProxy | undefined {
    return this.proxies.get(profileId)
  }

  listProxies(): readonly ProfileAdapterSlotProxy[] {
    return [...this.proxies.values()]
  }

  /** Prepare a profile in the active generation BEFORE LLM registration (does not touch LocalSettlementOwner). */
  prepareProfile(profileId: string): void {
    const acquired = this.acquireTopLease({ kind: 'prepare-profile', label: profileId })
    try {
      acquired.generation.ensureProfile(profileId)
    } finally {
      acquired.release()
    }
  }

  /** Activate a profile's settlement sink ONLY AFTER LLM registration succeeds. */
  activateProfile(profileId: string): void {
    const acquired = this.acquireTopLease({ kind: 'activate-profile', label: profileId })
    try {
      acquired.generation.activateProfile(profileId)
      if ((this.discoveryListenersByProfile.get(profileId)?.size ?? 0) > 0) {
        this.ensureProfileDiscoveryBridge(acquired.record, profileId)
      }
    } finally {
      acquired.release()
    }
  }

  /** Retire a profile from active and draining generations and clean up its stable proxy + watchers. */
  async retireProfile(profileId: string): Promise<void> {
    this.proxies.delete(profileId)
    this.discoveryListenersByProfile.delete(profileId)
    const tasks: Promise<void>[] = []
    for (const rec of this.liveGenerations()) {
      const unsub = rec.discoveryUnsubs.get(profileId)
      if (unsub !== undefined) {
        rec.discoveryUnsubs.delete(profileId)
        try {
          unsub()
        } catch {
          /* best effort */
        }
      }
      tasks.push(rec.generation.retireProfile(profileId))
    }
    this.disposeProfileWatchers(profileId)
    const results = await Promise.allSettled(tasks)
    const failures = results.flatMap((r) => (r.status === 'rejected' ? [r.reason] : []))
    if (failures.length > 0) throw new AggregateError(failures, `ACP profile "${profileId}" retirement failed`)
  }

  subscribeDiscovery(profileId: string, listener: () => void): () => void {
    let bucket = this.discoveryListenersByProfile.get(profileId)
    if (bucket === undefined) {
      bucket = new Set()
      this.discoveryListenersByProfile.set(profileId, bucket)
    }
    bucket.add(listener)
    if (this.activeRecord !== undefined && !this.activeRecord.retired) {
      this.ensureProfileDiscoveryBridge(this.activeRecord, profileId)
    }
    return () => {
      bucket?.delete(listener)
      if (bucket?.size === 0) {
        this.discoveryListenersByProfile.delete(profileId)
        if (this.activeRecord !== undefined) {
          const unsub = this.activeRecord.discoveryUnsubs.get(profileId)
          if (unsub !== undefined) {
            this.activeRecord.discoveryUnsubs.delete(profileId)
            try {
              unsub()
            } catch {
              /* best effort */
            }
          }
        }
      }
    }
  }

  configureApprovalReview(enabled: boolean, devinModel: string): void {
    for (const rec of this.liveGenerations()) {
      rec.generation.configureApprovalReview(enabled, devinModel)
    }
  }

  configureRuntimeLifecycle(config: AcpRuntimeLifecycleConfig): void {
    for (const rec of this.liveGenerations()) {
      rec.generation.configureRuntimeLifecycle?.(config)
    }
  }

  async dispose(): Promise<void> {
    if (this.disposed) return
    this.disposed = true
    this.proxies.clear()
    this.discoveryListenersByProfile.clear()
    for (const profileId of [...this.watchersByProfile.keys()]) {
      this.disposeProfileWatchers(profileId)
    }
    if (this.kernelRegistry !== undefined) {
      await this.kernelRegistry.unregister(this.slot.name)
    } else {
      await this.slot.dispose()
    }
  }
}

/**
 * Stable `LlmAdapter` shell registered ONCE per profile in `ctx.llm`.
 *
 * Delegates every call to the current active micro-generation under an explicit
 * `OperationalLease` (or to a draining generation that still owns a suspended
 * `StreamHandoff` for the same session), keeping LLM routes, `dshAcp` remote
 * references, and shell-owned Antigravity watchers completely stable across
 * in-process business hot-updates.
 */
export class ProfileAdapterSlotProxy extends LlmAdapter {
  constructor(
    readonly profileId: string,
    private readonly readConfig: () => AcpAgentConfig | undefined,
    private readonly manager: AcpMicroGenerationManager,
  ) {
    super()
  }

  get antigravitySubagents(): AntigravitySubagentTracker {
    return this.manager.getOrCreateAntigravityWatchers(this.profileId).subagents
  }

  get antigravityMainSync(): AntigravityMainTranscriptSync {
    return this.manager.getOrCreateAntigravityWatchers(this.profileId).mainSync
  }

  override providerInfo(provider: string): LlmProviderInfo {
    const active = this.manager.liveGenerations()[0]?.generation.peekProfile(this.profileId)
    if (active !== undefined) return active.providerInfo(provider)
    return { id: provider, name: `${this.readConfig()?.name ?? this.profileId} · ACP` }
  }

  override providerRetryPolicy(provider: string): ResolvedRetryPolicy {
    const acquired = this.manager.acquireTopLease({ kind: 'retry-policy', label: this.profileId })
    try {
      return acquired.generation.ensureProfile(this.profileId).providerRetryPolicy(provider)
    } finally {
      acquired.release()
    }
  }

  override listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    return this.manager.withActiveGeneration({ kind: 'list-models', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).listModels(provider),
    )
  }

  override resolveModel(provider: string, model: string, signal?: AbortSignal): Promise<LlmResolvedModelInfo> {
    return this.manager.withActiveGeneration({ kind: 'resolve-model', label: `${this.profileId}:${model}` }, (gen) =>
      gen.ensureProfile(this.profileId).resolveModel(provider, model, signal),
    )
  }

  override async prepareCall(provider: string, model: string, signal?: AbortSignal) {
    const acquired = this.manager.acquireTopLease({
      kind: 'prepare-call',
      label: `${this.profileId}:${model}`,
    })
    let prepared: {
      readonly model: LlmResolvedModelInfo
      readonly stream: (options: GenerateOptions) => AsyncIterable<StreamChunk>
    }
    try {
      prepared = await acquired.generation.ensureProfile(this.profileId).prepareCall(provider, model, signal)
    } catch (error) {
      acquired.release()
      throw error
    }

    let releasedOrTransferred = false
    const unregisterToken = {}
    const releasePrepared = (): void => {
      if (releasedOrTransferred) return
      releasedOrTransferred = true
      signal?.removeEventListener('abort', onAbortBeforeStream)
      abandonedPrepareLeaseRegistry.unregister(unregisterToken)
      acquired.release()
    }
    const onAbortBeforeStream = (): void => {
      releasePrepared()
    }
    if (signal !== undefined) {
      if (signal.aborted) {
        releasePrepared()
        throw signal.reason ?? new DOMException('Aborted', 'AbortError')
      }
      signal.addEventListener('abort', onAbortBeforeStream, { once: true })
    }

    const handle = {
      model: prepared.model,
      stream: (options: GenerateOptions): AsyncIterable<StreamChunk> => {
        const sessionKey = String(options.sessionId ?? '')
        const drainingOwner =
          sessionKey.length > 0 ? this.manager.findDrainingHandoffOwner(this.profileId, sessionKey) : undefined
        if (drainingOwner !== undefined) {
          // Route suspended handoff continuation back to the draining generation that owns it.
          const subOp = drainingOwner.record.coordinator.retainSubOperation({
            kind: 'handoff-resume',
            label: `${this.profileId}:${sessionKey}`,
          })
          releasePrepared()
          const source = drainingOwner.adapter.stream(options)
          return wrapIterableWithRelease(source, () => subOp?.release())
        }

        if (releasedOrTransferred) {
          // Fallback if a caller invokes stream() more than once or after prepare signal abort.
          return this.stream(options)
        }
        releasedOrTransferred = true
        signal?.removeEventListener('abort', onAbortBeforeStream)
        abandonedPrepareLeaseRegistry.unregister(unregisterToken)
        let source: AsyncIterable<StreamChunk>
        try {
          source = prepared.stream(options)
        } catch (error) {
          acquired.release()
          throw error
        }
        return wrapIterableWithRelease(source, acquired.release)
      },
    }
    abandonedPrepareLeaseRegistry.register(handle, releasePrepared, unregisterToken)
    return handle
  }

  override stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    const sessionKey = String(options.sessionId ?? '')
    const drainingOwner =
      sessionKey.length > 0 ? this.manager.findDrainingHandoffOwner(this.profileId, sessionKey) : undefined
    if (drainingOwner !== undefined) {
      const subOp = drainingOwner.record.coordinator.retainSubOperation({
        kind: 'handoff-resume',
        label: `${this.profileId}:${sessionKey}`,
      })
      let source: AsyncIterable<StreamChunk>
      try {
        source = drainingOwner.adapter.stream(options)
      } catch (error) {
        subOp?.release()
        throw error
      }
      return wrapIterableWithRelease(source, () => subOp?.release())
    }

    const acquired = this.manager.acquireTopLease({
      kind: 'stream',
      label: `${this.profileId}:${sessionKey || 'anonymous'}`,
    })
    let source: AsyncIterable<StreamChunk>
    try {
      source = acquired.generation.ensureProfile(this.profileId).stream(options)
    } catch (error) {
      acquired.release()
      throw error
    }
    return wrapIterableWithRelease(source, acquired.release)
  }

  subscribeDiscoveryChanges(listener: () => void): () => void {
    return this.manager.subscribeDiscovery(this.profileId, listener)
  }

  probeSnapshot(routeId: string): AcpProbeCacheEntry | undefined {
    const acquired = this.manager.acquireTopLease({ kind: 'probe-snapshot', label: this.profileId })
    try {
      return acquired.generation.ensureProfile(this.profileId).probeSnapshot(routeId)
    } finally {
      acquired.release()
    }
  }

  supportsNamedModelSwitch(provider: string): boolean {
    const acquired = this.manager.acquireTopLease({ kind: 'supports-model-switch', label: this.profileId })
    try {
      return acquired.generation.ensureProfile(this.profileId).supportsNamedModelSwitch(provider)
    } finally {
      acquired.release()
    }
  }

  invalidateProbe(routeId: string): void {
    const acquired = this.manager.acquireTopLease({ kind: 'invalidate-probe', label: this.profileId })
    try {
      acquired.generation.ensureProfile(this.profileId).invalidateProbe(routeId)
    } finally {
      acquired.release()
    }
  }

  workingDirectoryChangeDenial(sessionId: string, owner: object): string | undefined {
    for (const rec of this.manager.liveGenerations()) {
      const denial = rec.generation.peekProfile(this.profileId)?.workingDirectoryChangeDenial(sessionId, owner)
      if (denial !== undefined) return denial
    }
    return undefined
  }

  async isAutomaticDirectoryHandoff(sessionId: string, state: AcpRecoveryState): Promise<boolean> {
    for (const rec of this.manager.liveGenerations()) {
      const adapter = rec.generation.peekProfile(this.profileId)
      if (adapter !== undefined && (await adapter.isAutomaticDirectoryHandoff(sessionId, state))) return true
    }
    return false
  }

  confirmedLegacyModel(sessionId: string, provider: string): Promise<string | undefined> {
    return this.manager.withActiveGeneration({ kind: 'confirmed-legacy-model', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).confirmedLegacyModel(sessionId, provider),
    )
  }

  firstTurnControls(sessionId: string): AcpAgentSessionSnapshotView | undefined {
    const acquired = this.manager.acquireTopLease({ kind: 'first-turn-controls', label: this.profileId })
    try {
      return acquired.generation.ensureProfile(this.profileId).firstTurnControls(sessionId)
    } finally {
      acquired.release()
    }
  }

  setFirstTurnOption(
    sessionId: string,
    choice: AcpAgentSessionOptionWrite | null,
    authorized: () => boolean,
    expectedRevision: number | undefined,
  ): AcpAgentSessionSnapshotView {
    const acquired = this.manager.acquireTopLease({ kind: 'set-first-turn-option', label: this.profileId })
    try {
      return acquired.generation
        .ensureProfile(this.profileId)
        .setFirstTurnOption(sessionId, choice, authorized, expectedRevision)
    } finally {
      acquired.release()
    }
  }

  agentSessionSnapshot(sessionId: string): Promise<AcpAgentSessionSnapshotView> {
    const drainingOwner = this.manager.findDrainingHandoffOwner(this.profileId, sessionId)
    if (drainingOwner !== undefined) {
      const subOp = drainingOwner.record.coordinator.retainSubOperation({
        kind: 'session-snapshot',
        label: `${this.profileId}:${sessionId}`,
      })
      return drainingOwner.adapter.agentSessionSnapshot(sessionId).finally(() => subOp?.release())
    }
    return this.manager.withActiveGeneration({ kind: 'session-snapshot', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).agentSessionSnapshot(sessionId),
    )
  }

  availableCommandsOnlySnapshot(sessionId: string): AcpAgentSessionSnapshotView | undefined {
    const acquired = this.manager.acquireTopLease({ kind: 'available-commands', label: this.profileId })
    try {
      return acquired.generation.ensureProfile(this.profileId).availableCommandsOnlySnapshot(sessionId)
    } finally {
      acquired.release()
    }
  }

  recoveryStateFallback(sessionId: string): AcpRecoveryState | undefined {
    for (const rec of this.manager.liveGenerations()) {
      const state = rec.generation.peekProfile(this.profileId)?.recoveryStateFallback(sessionId)
      if (state !== undefined) return state
    }
    return undefined
  }

  isSavingDirectoryFork(sessionId: string, state: AcpRecoveryState): boolean {
    for (const rec of this.manager.liveGenerations()) {
      if (rec.generation.peekProfile(this.profileId)?.isSavingDirectoryFork(sessionId, state) === true) return true
    }
    return false
  }

  localSettlementStatus(sessionId: string): AcpLocalSettlementViewStatus | undefined {
    for (const rec of this.manager.liveGenerations()) {
      const status = rec.generation.peekProfile(this.profileId)?.localSettlementStatus(sessionId)
      if (status !== undefined) return status
    }
    return undefined
  }

  setTeamMemberMode(sessionId: string, modeId: string): Promise<AcpAgentSessionSnapshotView> {
    return this.manager.withActiveGeneration({ kind: 'set-team-member-mode', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).setTeamMemberMode(sessionId, modeId),
    )
  }

  setAgentSessionOption(
    sessionId: string,
    option: AcpAgentSessionOptionWrite,
    authorized?: () => boolean,
    signal?: AbortSignal,
  ): Promise<AcpAgentSessionSnapshotView> {
    return this.manager.withActiveGeneration({ kind: 'set-session-option', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).setAgentSessionOption(sessionId, option, authorized, signal),
    )
  }

  confirmModelSwitch(
    sessionId: string,
    owner: object,
    binding: AcpBindingData,
    target: LlmCallConfig,
    signal?: AbortSignal,
    requireKnownAgent?: boolean,
  ): Promise<void> {
    return this.manager.withActiveGeneration({ kind: 'confirm-model-switch', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).confirmModelSwitch(sessionId, owner, binding, target, signal, requireKnownAgent),
    )
  }

  async rebindBlank(sessionId: string): Promise<void> {
    const drainingOwner = this.manager.findDrainingHandoffOwner(this.profileId, sessionId)
    if (drainingOwner !== undefined) {
      await drainingOwner.adapter.disposeSession({ id: sessionId }).catch(() => undefined)
    }
    await this.manager.withActiveGeneration({ kind: 'rebind-blank', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).rebindBlank(sessionId),
    )
  }

  retryOriginal(sessionId: string): Promise<void> {
    return this.manager.withActiveGeneration({ kind: 'retry-original', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).retryOriginal(sessionId),
    )
  }

  hasBusySession(sessionId: string): boolean {
    return this.manager
      .liveGenerations()
      .some((rec) => rec.generation.peekProfile(this.profileId)?.hasBusySession(sessionId) === true)
  }

  supportsSessionCheckpoints(routeId: string): boolean {
    const acquired = this.manager.acquireTopLease({ kind: 'supports-checkpoints', label: this.profileId })
    try {
      return acquired.generation.ensureProfile(this.profileId).supportsSessionCheckpoints(routeId)
    } finally {
      acquired.release()
    }
  }

  async forkWorkingSessionFromCheckpoint(
    sessionId: string,
    checkpoint: { readonly checkpointAcpSessionId: string; readonly bindingPayload: string },
  ): Promise<AcpBindingData> {
    const drainingOwner = this.manager.findDrainingHandoffOwner(this.profileId, sessionId)
    if (drainingOwner !== undefined) {
      await drainingOwner.adapter.disposeSession({ id: sessionId }).catch(() => undefined)
    }
    return await this.manager.withActiveGeneration({ kind: 'fork-from-checkpoint', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).forkWorkingSessionFromCheckpoint(sessionId, checkpoint),
    )
  }

  async activateBranchTipBinding(
    sessionId: string,
    branchTip: { readonly tipPlacementId?: string; readonly acpSessionId: string; readonly bindingPayload: string },
  ): Promise<boolean> {
    const drainingOwner = this.manager.findDrainingHandoffOwner(this.profileId, sessionId)
    if (drainingOwner !== undefined) {
      await drainingOwner.adapter.disposeSession({ id: sessionId }).catch(() => undefined)
    }
    return await this.manager.withActiveGeneration({ kind: 'activate-branch-tip', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).activateBranchTipBinding(sessionId, branchTip),
    )
  }

  async reclaimAntigravityUuids(uuids: readonly string[]): Promise<string[]> {
    return await this.manager.withActiveGeneration({ kind: 'reclaim-agy-uuids', label: this.profileId }, (gen) =>
      gen.ensureProfile(this.profileId).reclaimAntigravityUuids(uuids),
    )
  }

  configureApprovalReview(enabled: boolean, devinModel: string): void {
    for (const rec of this.manager.liveGenerations()) {
      rec.generation.peekProfile(this.profileId)?.configureApprovalReview(enabled, devinModel)
    }
  }

  configureRuntimeLifecycle(config: AcpRuntimeLifecycleConfig): void {
    for (const rec of this.manager.liveGenerations()) {
      rec.generation.peekProfile(this.profileId)?.configureRuntimeLifecycle?.(config)
    }
  }

  async disposeSession(session: { readonly id: string; readonly identity?: object }): Promise<void> {
    const tasks: Promise<void>[] = []
    for (const rec of this.manager.liveGenerations()) {
      const adapter = rec.generation.peekProfile(this.profileId)
      if (adapter === undefined) continue
      const subOp = rec.coordinator.retainSubOperation({
        kind: 'dispose-session',
        label: `${this.profileId}:${session.id}`,
      })
      tasks.push(adapter.disposeSession(session).finally(() => subOp?.release()))
    }
    const results = await Promise.allSettled(tasks)
    const failures = results.flatMap((r) => (r.status === 'rejected' ? [r.reason] : []))
    if (failures.length > 0) throw new AggregateError(failures, `ACP session disposal failed for ${this.profileId}`)
  }

  close(): Promise<void> {
    return this.manager.retireProfile(this.profileId)
  }
}

function wrapIterableWithRelease(
  source: AsyncIterable<StreamChunk>,
  releaseOnce: () => void,
): AsyncIterable<StreamChunk> {
  let released = false
  const finish = (): void => {
    if (released) return
    released = true
    releaseOnce()
  }
  const wrapper: AsyncIterable<StreamChunk> = {
    [Symbol.asyncIterator](): AsyncIterator<StreamChunk> {
      let iterator: AsyncIterator<StreamChunk>
      try {
        iterator = source[Symbol.asyncIterator]()
      } catch (error) {
        finish()
        throw error
      }
      return {
        async next(): Promise<IteratorResult<StreamChunk>> {
          try {
            const result = await iterator.next()
            if (result.done) finish()
            return result
          } catch (error) {
            finish()
            throw error
          }
        },
        async return(value?: unknown): Promise<IteratorResult<StreamChunk>> {
          try {
            return iterator.return ? await iterator.return(value) : { done: true, value: undefined }
          } finally {
            finish()
          }
        },
        async throw(err?: unknown): Promise<IteratorResult<StreamChunk>> {
          try {
            if (iterator.throw) return await iterator.throw(err)
            throw err
          } finally {
            finish()
          }
        },
      }
    },
  }
  return wrapper
}

export { LlmError }
