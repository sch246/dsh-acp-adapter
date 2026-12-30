/**
 * Swappable ACP business runtime entry module loaded dynamically behind a Cordis
 * `GenerationSlot` (`swappableEntryUrl`).
 *
 * The stable plugin shell (`installed-profile-registry.ts`) NEVER statically
 * value-imports this module or its business subtree (`profile-adapter.ts`,
 * `tools/bridge.ts`, `runtime/**`, `protocol/**`, `agents/**`), so HMR routes
 * edits under this subtree into in-process micro-generation swaps without
 * tearing down the stable shell Fiber or active turns.
 */
/// <reference types="node" />

import { createDshToolBridge, createDshToolBridgeKey } from '../tools/bridge.ts'
import type { AcpRuntimeLifecycleConfig } from './config.ts'
import { AcpProfileAdapter } from './profile-adapter.ts'
import {
  ACP_SWAPPABLE_ABI_VERSION,
  type AcpOperationRetainer,
  type AcpSwappableGeneration,
  type AcpSwappableHostDeps,
  type AcpSwappableProfileAdapter,
} from './micro-gen-abi.ts'

export { ACP_SWAPPABLE_ABI_VERSION }

export function createSwappableProfileRuntime(
  deps: AcpSwappableHostDeps,
  options?: { readonly retainOperation?: AcpOperationRetainer },
): AcpSwappableGeneration {
  const adapters = new Map<string, AcpProfileAdapter>()
  const retiring = new Set<Promise<void>>()
  const toolBridgeKey = createDshToolBridgeKey(deps.readToolAdmission)
  let disposed = false

  const closeAdapter = (adapter: AcpProfileAdapter): Promise<void> => {
    const completion = Promise.withResolvers<void>()
    retiring.add(completion.promise)
    const release = (): void => {
      retiring.delete(completion.promise)
    }
    void completion.promise.then(release, release)
    try {
      void adapter.close().then(completion.resolve, completion.reject)
    } catch (error) {
      completion.reject(error)
    }
    return completion.promise
  }

  const ensureProfile = (profileId: string): AcpProfileAdapter => {
    if (disposed) throw new Error('ACP swappable generation is disposed')
    let adapter = adapters.get(profileId)
    if (adapter !== undefined) return adapter
    const watchers = deps.getAntigravityWatchers(profileId)
    adapter = new AcpProfileAdapter(
      profileId,
      () => deps.readActiveAgent(profileId),
      deps.subprocess,
      deps.sessionOf,
      deps.ledgerStore,
      undefined,
      undefined,
      deps.sidecar,
      deps.attachments,
      deps.resolveQuestions,
      deps.projectExternalDelegation,
      deps.log,
      deps.terminalJobs,
      (sessionId, capabilities, wireProfile, schemas) =>
        createDshToolBridge(deps.ctx, sessionId, capabilities, wireProfile, schemas, deps.readToolAdmission),
      (sessionId, schemas) => toolBridgeKey(deps.ctx, sessionId, schemas),
      deps.controlsChanged,
      deps.hostRoot,
      deps.qwenTaskJobs,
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
    const review = deps.readReviewConfig()
    adapter.configureApprovalReview(review.enabled, review.devinModel)
    if (deps.readRuntimeLifecycleConfig !== undefined) {
      adapter.configureRuntimeLifecycle(deps.readRuntimeLifecycleConfig())
    }
    adapters.set(profileId, adapter)
    return adapter
  }

  return {
    abiVersion: ACP_SWAPPABLE_ABI_VERSION,
    ensureProfile(profileId: string): AcpSwappableProfileAdapter {
      return ensureProfile(profileId)
    },
    peekProfile(profileId: string): AcpSwappableProfileAdapter | undefined {
      return adapters.get(profileId)
    },
    listProfiles(): readonly AcpSwappableProfileAdapter[] {
      return [...adapters.values()]
    },
    activateProfile(profileId: string): void {
      if (disposed) return
      const adapter = ensureProfile(profileId)
      adapter.activateSettlementOwner()
    },
    activateAll(profileIds: readonly string[]): void {
      if (disposed) return
      for (const profileId of profileIds) {
        const adapter = ensureProfile(profileId)
        adapter.activateSettlementOwner()
      }
    },
    async retireProfile(profileId: string): Promise<void> {
      const adapter = adapters.get(profileId)
      if (adapter === undefined) return
      adapters.delete(profileId)
      await closeAdapter(adapter)
    },
    configureApprovalReview(enabled: boolean, devinModel: string): void {
      for (const adapter of adapters.values()) {
        adapter.configureApprovalReview(enabled, devinModel)
      }
    },
    configureRuntimeLifecycle(config: AcpRuntimeLifecycleConfig): void {
      for (const adapter of adapters.values()) {
        adapter.configureRuntimeLifecycle(config)
      }
    },
    async dispose(): Promise<void> {
      if (disposed) return
      disposed = true
      const current = [...adapters.values()]
      adapters.clear()
      const failures: unknown[] = []
      const results = await Promise.allSettled(current.map(closeAdapter))
      for (const result of results) {
        if (result.status === 'rejected') failures.push(result.reason)
      }
      while (retiring.size > 0) {
        const tail = await Promise.allSettled([...retiring])
        for (const result of tail) {
          if (result.status === 'rejected') failures.push(result.reason)
        }
      }
      if (failures.length > 0) {
        throw new AggregateError(failures, 'ACP swappable generation cleanup failed')
      }
    },
  }
}
