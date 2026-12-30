/**
 * Stable cross-generation ABI contract between the ACP plugin's stable shell
 * and its swappable business runtime loaded behind a Cordis `GenerationSlot`.
 *
 * This module must NEVER value-import swappable business modules (`profile-adapter.ts`,
 * `runtime/**`, `protocol/**`, `agents/**`, `tools/bridge.ts`, `approval-review/**`).
 */
/// <reference types="node" />

import type { Context } from '@deepseek-ai/cordis'
import type { AttachmentStore } from '@deepseek-ai/dsh-attachment'
import type {
  GenerateOptions,
  LlmAdapter,
  LlmCallConfig,
  LlmModelInfo,
  LlmProviderInfo,
  LlmResolvedModelInfo,
  ResolvedRetryPolicy,
  StreamChunk,
} from '@deepseek-ai/dsh-llm'
import type { AcpAgentConfig } from '../../domain/session/agent-config.ts'
import type { AcpRuntimeLifecycleConfig } from './config.ts'
import type { AcpLogFields } from '../../domain/observability/logging.ts'
import type { SessionLike } from '../../domain/session/current-step-admission.ts'
import type { ExternalDelegationObservation } from '../../domain/subagent/external-delegation.ts'
import type { AcpAgentSessionOptionWrite, AcpAgentSessionSnapshotView } from '../../contract/remote.ts'
import type { AcpBindingData, AcpRecoveryState, AcpSidecar } from '../../persistence/sidecar.ts'
import type { SubprocessSeamResolution } from '../../runtime/process/subprocess.ts'
import type { DispatchLedgerStore } from '../../runtime/session/dispatch-ledger.ts'
import type { AcpTerminalJobStarter } from '../../runtime/client-capabilities/terminal-job.ts'
import type { QwenTaskJobStarter } from '../../runtime/session/qwen-background.ts'
import type { AcpHostContinuity } from './host-continuity.ts'
import type { AcpLocalSettlementStatus } from './local-settlement.ts'
import type { NamedModelSteps } from './named-model-compaction.ts'
import type { AcpProbeCacheEntry } from './llm-stub.ts'
import type { AcpNativeQuestionBinding } from './profile-adapter.ts'
import type { AntigravityLiveSubagentWriter } from '../subagent/antigravity-live-writer.ts'
import type { AntigravitySubagentTracker } from '../subagent/antigravity-watcher.ts'
import type { AntigravityMainTranscriptSync } from '../subagent/antigravity-main-sync.ts'
import type { installStepToolAdmissions } from '../tools/step-tool-admissions.ts'

export type StepToolAdmissionReader = ReturnType<typeof installStepToolAdmissions>

/** Declared ABI version between the stable ACP shell and its swappable runtime. */
export const ACP_SWAPPABLE_ABI_VERSION = 'acp-profile-runtime.v1'

export type KernelMicroGenerationState = 'staged' | 'active' | 'draining' | 'stalled' | 'retired'

export interface KernelGenerationCandidate<TImpl = unknown> {
  readonly impl: TImpl
  readonly abiVersion?: string
  readonly label?: string
  readonly ready?: () => void | Promise<void>
  readonly dispose?: (impl: TImpl) => void | Promise<void>
}

export interface KernelGenerationSlotOptions<TImpl = unknown> {
  readonly name: string
  readonly abiVersion?: string
  readonly ownerEntryId?: string
  readonly swappableEntryUrl?: string
  readonly buildCandidate?: (
    moduleNamespace: unknown,
  ) => KernelGenerationCandidate<TImpl> | Promise<KernelGenerationCandidate<TImpl>>
  readonly drainTimeoutMs?: number
  readonly maxRetiredHistory?: number
}

export interface KernelStagedGenerationToken {
  readonly slotName: string
  readonly generationId: number
  readonly expectedActiveId: number | undefined
}

export interface KernelOperationalLeaseMetadata {
  readonly label?: string
  readonly kind?: string
}

export interface KernelOperationalLeaseInfo {
  readonly leaseId: number
  readonly label: string | undefined
  readonly kind: string | undefined
  readonly acquiredAt: number
}

export interface KernelOperationalLease<TImpl = unknown> {
  readonly leaseId: number
  readonly generationId: number
  readonly impl: TImpl
  readonly released: boolean
  release(): void
  bindResponse?(response: Response): Response
}

export interface KernelMicroGenerationSnapshot {
  readonly generationId: number
  readonly state: KernelMicroGenerationState
  readonly label: string | undefined
  readonly abiVersion: string | undefined
  readonly activeLeases: number
  readonly heldLeases: readonly KernelOperationalLeaseInfo[]
  readonly createdAt: number
  readonly committedAt: number | undefined
  readonly drainingAt: number | undefined
  readonly stalledAt: number | undefined
  readonly retiredAt: number | undefined
  readonly disposeCount: number
}

export interface KernelGenerationSlotSnapshot {
  readonly name: string
  readonly abiVersion: string | undefined
  readonly ownerEntryId: string | undefined
  readonly swappableEntryUrl: string | undefined
  readonly active: KernelMicroGenerationSnapshot | undefined
  readonly draining: KernelMicroGenerationSnapshot | undefined
  readonly staged: KernelMicroGenerationSnapshot | undefined
  readonly recentRetired: readonly KernelMicroGenerationSnapshot[]
}

export interface KernelGenerationSlot<TImpl = unknown> {
  readonly name: string
  readonly abiVersion: string | undefined
  readonly ownerEntryId: string | undefined
  readonly swappableEntryUrl: string | undefined
  readonly activeGenerationId: number | undefined
  readonly drainingGenerationId: number | undefined
  canStage(): boolean
  onStalled?(listener: (snapshot: KernelMicroGenerationSnapshot) => void): () => void
  stage(candidate: KernelGenerationCandidate<TImpl>): Promise<KernelStagedGenerationToken>
  commit(token: KernelStagedGenerationToken): KernelMicroGenerationSnapshot
  abortStage(token?: KernelStagedGenerationToken): Promise<boolean>
  swap(candidate: KernelGenerationCandidate<TImpl>): Promise<KernelMicroGenerationSnapshot>
  acquire(meta?: KernelOperationalLeaseMetadata): KernelOperationalLease<TImpl>
  withLease<TResult>(
    operation: (impl: TImpl, lease: KernelOperationalLease<TImpl>) => TResult | Promise<TResult>,
    meta?: KernelOperationalLeaseMetadata,
  ): Promise<TResult>
  waitDrained(): Promise<void>
  snapshot(): KernelGenerationSlotSnapshot
  dispose(): Promise<void>
}

export interface KernelGenerationSlotRegistry {
  register<TImpl = unknown>(options: KernelGenerationSlotOptions<TImpl>): KernelGenerationSlot<TImpl>
  get<TImpl = unknown>(name: string): KernelGenerationSlot<TImpl> | undefined
  unregister(name: string): Promise<void>
}

export interface AcpRetainedOperationHandle {
  release(): void
}

export type AcpOperationRetainer = (meta: {
  readonly kind: string
  readonly label?: string
}) => AcpRetainedOperationHandle | undefined

export type AcpLocalSettlementViewStatus = AcpLocalSettlementStatus | 'finishing-tools'

/** Public face shared by both `AcpProfileAdapter` and the stable `ProfileAdapterSlotProxy`. */
export interface AcpProfileAdapterFace extends LlmAdapter {
  readonly profileId: string
  readonly antigravitySubagents: AntigravitySubagentTracker
  readonly antigravityMainSync: AntigravityMainTranscriptSync
  providerInfo(provider: string): LlmProviderInfo
  providerRetryPolicy(provider: string): ResolvedRetryPolicy
  listModels(provider: string): Promise<readonly LlmModelInfo[]>
  resolveModel(provider: string, model: string, signal?: AbortSignal): Promise<LlmResolvedModelInfo>
  prepareCall(
    provider: string,
    model: string,
    signal?: AbortSignal,
  ): Promise<{
    readonly model: LlmResolvedModelInfo
    readonly stream: (options: GenerateOptions) => AsyncIterable<StreamChunk>
  }>
  stream(options: GenerateOptions): AsyncIterable<StreamChunk>
  subscribeDiscoveryChanges(listener: () => void): () => void
  probeSnapshot(routeId: string): AcpProbeCacheEntry | undefined
  supportsNamedModelSwitch(provider: string): boolean
  invalidateProbe(routeId: string): void
  workingDirectoryChangeDenial(sessionId: string, owner: object): string | undefined
  isAutomaticDirectoryHandoff(sessionId: string, state: AcpRecoveryState): Promise<boolean>
  confirmedLegacyModel(sessionId: string, provider: string): Promise<string | undefined>
  firstTurnControls(sessionId: string): AcpAgentSessionSnapshotView | undefined
  setFirstTurnOption(
    sessionId: string,
    choice: AcpAgentSessionOptionWrite | null,
    authorized: () => boolean,
    expectedRevision: number | undefined,
  ): AcpAgentSessionSnapshotView
  agentSessionSnapshot(sessionId: string): Promise<AcpAgentSessionSnapshotView>
  availableCommandsOnlySnapshot(sessionId: string): AcpAgentSessionSnapshotView | undefined
  recoveryStateFallback(sessionId: string): AcpRecoveryState | undefined
  isSavingDirectoryFork(sessionId: string, state: AcpRecoveryState): boolean
  localSettlementStatus(sessionId: string): AcpLocalSettlementViewStatus | undefined
  setTeamMemberMode(sessionId: string, modeId: string): Promise<AcpAgentSessionSnapshotView>
  setAgentSessionOption(
    sessionId: string,
    option: AcpAgentSessionOptionWrite,
    authorized?: () => boolean,
    signal?: AbortSignal,
  ): Promise<AcpAgentSessionSnapshotView>
  confirmModelSwitch(
    sessionId: string,
    owner: object,
    binding: AcpBindingData,
    target: LlmCallConfig,
    signal?: AbortSignal,
    requireKnownAgent?: boolean,
  ): Promise<void>
  rebindBlank(sessionId: string): Promise<void>
  retryOriginal(sessionId: string): Promise<void>
  hasBusySession(sessionId: string): boolean
  supportsSessionCheckpoints(routeId: string): boolean
  forkWorkingSessionFromCheckpoint(
    sessionId: string,
    checkpoint: { readonly checkpointAcpSessionId: string; readonly bindingPayload: string },
  ): Promise<AcpBindingData>
  activateBranchTipBinding(
    sessionId: string,
    branchTip: { readonly tipPlacementId?: string; readonly acpSessionId: string; readonly bindingPayload: string },
  ): Promise<boolean>
  reclaimAntigravityUuids(uuids: readonly string[]): Promise<string[]>
  configureApprovalReview(enabled: boolean, devinModel: string): void
  configureRuntimeLifecycle?(config: AcpRuntimeLifecycleConfig): void
  disposeSession(session: { readonly id: string; readonly identity?: object }): Promise<void>
  close(): Promise<void>
}

/** Structural contract implemented by a swappable `AcpProfileAdapter` instance. */
export interface AcpSwappableProfileAdapter extends AcpProfileAdapterFace {
  activateSettlementOwner(): void
  hasSuspendedHandoff(sessionId: string): boolean
  hasBusySession(sessionId: string): boolean
  notifyAntigravityBackgroundActivity(parentDshSessionId: string): void
}

export interface AcpShellAntigravityWatchers {
  readonly subagents: AntigravitySubagentTracker
  readonly mainSync: AntigravityMainTranscriptSync
}

/** Stable shell dependencies passed into each swappable generation on stage. */
export interface AcpSwappableHostDeps {
  readonly ctx: Context
  readonly readActiveAgent: (profileId: string) => AcpAgentConfig | undefined
  readonly subprocess: SubprocessSeamResolution
  readonly sessionOf: (sessionId: string) => SessionLike | undefined
  readonly ledgerStore: DispatchLedgerStore
  readonly sidecar: AcpSidecar | undefined
  readonly attachments: Pick<AttachmentStore, 'readImage' | 'imageLimits' | 'saveImages'> | undefined
  readonly resolveQuestions: (dshSessionId: string) => AcpNativeQuestionBinding | undefined
  readonly projectExternalDelegation:
    | ((
        operation: (
          project: (
            observation: ExternalDelegationObservation,
            context: {
              readonly profileId: string
              readonly bindingGeneration: number
              readonly rootAcpSessionId: string
              readonly parentDshSessionId: string
              readonly parentCwd: string
              readonly parentDelegationDepth?: number
            },
          ) => Promise<string | undefined>,
        ) => Promise<void>,
      ) => Promise<void>)
    | undefined
  readonly log: (message: string, fields?: AcpLogFields) => void
  readonly terminalJobs: (sessionId: string) => AcpTerminalJobStarter | undefined
  readonly readToolAdmission: StepToolAdmissionReader
  readonly controlsChanged: (sessionId: string) => void
  readonly hostRoot: Context
  readonly qwenTaskJobs: (sessionId: string) => QwenTaskJobStarter | undefined
  readonly continuity: AcpHostContinuity
  readonly namedSteps: NamedModelSteps
  readonly getAntigravityLiveWriter: () => AntigravityLiveSubagentWriter | undefined
  readonly getSessions: () => unknown
  readonly getAntigravityWatchers: (profileId: string) => AcpShellAntigravityWatchers
  readonly readReviewConfig: () => { readonly enabled: boolean; readonly devinModel: string }
  readonly readRuntimeLifecycleConfig?: () => AcpRuntimeLifecycleConfig
  readonly listActiveProfileIds: () => readonly string[]
}

/** One swappable business generation held inside a `GenerationSlot`. */
export interface AcpSwappableGeneration {
  readonly abiVersion: string
  readonly label?: string
  readonly ready?: () => void | Promise<void>
  ensureProfile(profileId: string): AcpSwappableProfileAdapter
  peekProfile(profileId: string): AcpSwappableProfileAdapter | undefined
  listProfiles(): readonly AcpSwappableProfileAdapter[]
  activateProfile(profileId: string): void
  activateAll(profileIds: readonly string[]): void
  retireProfile(profileId: string): Promise<void>
  configureApprovalReview(enabled: boolean, devinModel: string): void
  configureRuntimeLifecycle?(config: AcpRuntimeLifecycleConfig): void
  dispose(): Promise<void>
}

export interface AcpSwappableModuleNamespace {
  readonly ACP_SWAPPABLE_ABI_VERSION: string
  readonly createSwappableProfileRuntime: (
    deps: AcpSwappableHostDeps,
    options?: { readonly retainOperation?: AcpOperationRetainer },
  ) => AcpSwappableGeneration
}
