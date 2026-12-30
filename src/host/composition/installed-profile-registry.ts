/** Live ACP routes derived from native volatile plugin configuration. */
/// <reference types="node" />

import { installCreateAgentSession } from '../tools/create-agent-session.ts'
import { currentHostVersionMismatch } from './host-version.ts'
import { hostLocale } from './host-locale.ts'
import { installInheritedModelSelection } from './inherited-model-selection.ts'
import { resolveTerminalJobs } from './terminal-jobs.ts'
import { resolveQwenTaskJobs } from './qwen-task-jobs.ts'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { installStepToolAdmissions } from '../tools/step-tool-admissions.ts'
import { ensureHostLiveDiagnostics } from './live-diagnostics.ts'
import { ensureHostContinuity } from './host-continuity.ts'
import type { AttachmentStore } from '@deepseek-ai/dsh-attachment'
import type { AdapterRegistrationHandle } from '@deepseek-ai/dsh-llm'
import type { AcpProbeOptions } from '../../protocol/v1/types.ts'
import { effectiveRuntimeOf } from '../../contract/agent-config.ts'
import { acpAgentIdFromRoute, acpRouteId, retiredAgentReason } from '../../domain/session/agent-config.ts'
import type { AcpAgentConfig, AcpResolvedAgent } from '../../domain/session/agent-config.ts'
import { createTeamManagement } from '../teams/management.ts'
import { createApprovalChildrenReader } from '../subagent/approval-children.ts'
import { createAcpLogger } from '../../domain/observability/logging.ts'
import { installExternalAgentContext } from './external-agent-context.ts'
import { externalAgentApproval } from './external-agent-approval.ts'
import { externalAgentPermissionQuestions } from './external-agent-questions.ts'
import { AcpMicroGenerationManager, ProfileAdapterSlotProxy } from './micro-generation.ts'
import type { AcpSwappableGeneration, KernelGenerationSlot } from './micro-gen-abi.ts'
import { installWorkingDirectoryGuard } from './working-directory-guard.ts'
import { installAcpForkTools } from './fork-tools.ts'
import { profileLaunchIdentityHash } from '../../domain/session/launch-fingerprint.ts'
import type { SubprocessSeamResolution } from '../../runtime/process/subprocess.ts'
import { installAcpSidecar } from '../../persistence/sidecar.ts'
import type { AcpSidecar } from '../../persistence/sidecar.ts'
import type { AcpNativeUserQuestionService } from '../../domain/policy/elicitation.ts'
import type { AcpNativeQuestionBinding } from './profile-adapter.ts'
import type { Session } from '@deepseek-ai/dsh-session'
import { AcpSessionFacts, acpSessionView, sessionFactsReader } from './session-facts.ts'
import type { DispatchLedgerStore } from '../../runtime/session/dispatch-ledger.ts'
import { resolveSubprocessSeam } from './subprocess.ts'
import { AcpRemoteService } from '../../remote/service.ts'
import { AcpHandoffs } from '../handoff/service.ts'
import { HandoffPickerDefault } from '../handoff/picker-default.ts'
import { auditTimelineRowOf } from './audit-row.ts'
import { installAcpBackendGuard } from './backend-guard.ts'
import { NamedModelSteps } from './named-model-compaction.ts'
import { assertScopeActive } from '../kernel-seam.ts'
import { retryModelSwitchInput } from './retry-model-switch-input.ts'
import { createNativeForkRegistrar } from './native-fork.ts'
import type { SessionPersistence } from '@deepseek-ai/dsh-session-persistence'
import { installExternalChildCatalog } from '../subagent/catalog-publication.ts'
import { ExternalSubagentProjector } from '../subagent/external-projector.ts'
import {
  AntigravityLiveSubagentWriter,
  type AntigravityLiveSubagentWriterDeps,
} from '../subagent/antigravity-live-writer.ts'
import type { AcpActivityFilterView, AcpCheckpointRecordView, AcpRecoveryView } from '../../contract/remote.ts'
import { DEFAULT_ACP_CHECKPOINT_POLICY, type AcpCheckpointStoredRecord, type AcpRecoveryState } from '../../persistence/sidecar.ts'

export type ActivityReadStatus = 'owned' | 'binding-pending' | 'denied'

/**
 * Resolve the activity stream's strict read status. A confirmed owned live ACP
 * route with no durable binding returns a temporary pending signal for initial-
 * follow retry; it never grants access. Malformed records remain denied,
 * while storage failures propagate so callers can retry without seeing a false
 * healthy or unauthorized result.
 */
export async function activityReadStatusOf(input: {
  readonly sessionId: string
  readonly sidecar: Pick<AcpSidecar, 'hasDurableActivityOwner' | 'readLatestBinding'> | undefined
  readonly liveProvider: string | undefined
  readonly ownsProvider: (provider: string) => boolean
}): Promise<ActivityReadStatus> {
  if (input.sidecar === undefined) return 'denied'
  if (await input.sidecar.hasDurableActivityOwner(input.sessionId as never)) return 'owned'
  const binding = await input.sidecar.readLatestBinding(input.sessionId as never)
  if (binding !== undefined) return 'denied'
  // Include an owner committed between the first owner check and binding read.
  if (await input.sidecar.hasDurableActivityOwner(input.sessionId as never)) return 'owned'
  return input.liveProvider !== undefined && input.ownsProvider(input.liveProvider) ? 'binding-pending' : 'denied'
}

/** Compose volatile settlement context over the recovery fact without persisting it. */
export function recoveryViewWithLocalStatus(
  sessionId: string,
  visibleState: AcpRecoveryState | undefined,
  localStatus: AcpRecoveryView['localStatus'],
): AcpRecoveryView | undefined {
  if (visibleState !== undefined && visibleState.kind !== 'healthy')
    return {
      dshSessionId: visibleState.dshSessionId,
      kind: visibleState.kind,
      cause:
        visibleState.cause === 'transport-disconnected' && !visibleState.disconnectedDispatchKey
          ? null
          : (visibleState.cause ?? null),
      detail: visibleState.detail ?? null,
      provider: visibleState.provider ?? null,
      acpSessionId: visibleState.acpSessionId ?? null,
      generation: visibleState.generation ?? null,
      interruptedTurnId: visibleState.interruptedTurnId ?? null,
      lastAttemptAt: visibleState.lastAttemptAt ?? null,
      lastUserAction: visibleState.lastUserAction ?? null,
      updatedAt: visibleState.updatedAt,
    }
  if (visibleState === undefined && localStatus === undefined) return undefined
  return {
    dshSessionId: visibleState?.dshSessionId ?? sessionId,
    kind: 'healthy',
    ...(localStatus === undefined ? {} : { localStatus }),
    cause: visibleState?.cause ?? null,
    detail: visibleState?.detail ?? null,
    provider: visibleState?.provider ?? null,
    acpSessionId: visibleState?.acpSessionId ?? null,
    generation: visibleState?.generation ?? null,
    interruptedTurnId: visibleState?.interruptedTurnId ?? null,
    lastAttemptAt: visibleState?.lastAttemptAt ?? null,
    lastUserAction: visibleState?.lastUserAction ?? null,
    updatedAt: visibleState?.updatedAt ?? Date.now(),
  }
}

export { acpSettingsSchema } from './config.ts'
export type { AcpSettings, AcpSettingsSchema } from './config.ts'
import { DEFAULT_IDLE_TIMEOUT_MINUTES, DEFAULT_MAX_LIVE_RUNTIMES, type Config } from './config.ts'

async function flushClosedParent(
  store: { get(id: string): Session | undefined; flush(session: Session): Promise<boolean> },
  sessionId: string,
  expected: Session,
  isOpen: () => boolean,
): Promise<boolean> {
  // The adapter starts projection just before yielding the terminal chunk.
  // Give the stock AgentLoop a bounded window to append turn/end; publishing a
  // child against an open or replaced parent would assert lineage too early.
  const deadline = Date.now() + 10_000
  while (isOpen()) {
    if (store.get(sessionId) !== expected || Date.now() >= deadline) return false
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 10)
    })
  }
  if (store.get(sessionId) !== expected) return false
  return await store.flush(expected)
}

/** What the registry hands to `registerAdapter`/`replace`: route id plus the display name the selector shows. */
export interface AcpRegistrationFact {
  provider: string
  displayName: string
}

/**
 * Route facts captured by the LLM registry at registration time, sorted by
 * provider so a settings document that merely reorders its keys is not
 * mistaken for a route change (llm-pi-ai precedent). `displayName` rides along
 * because the registry snapshots `providerInfo().name` per route: a rename
 * that did not re-register would leave the old label showing.
 */
export function acpRegistrationFacts(agents: Record<string, AcpAgentConfig>): AcpRegistrationFact[] {
  return Object.entries(agents)
    .filter(([id, config]) => retiredAgentReason(id, config) === undefined)
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([id, config]) => ({ provider: acpRouteId(id), displayName: config.name }))
}

/** Live face of the installed-profile route registry.
 * This is deliberately not the official ACP Registry catalog. */
export interface InstalledProfileRegistry {
  /**
   * Resolves after the initial settings snapshot has been applied to the LLM
   * route registry.  Session creation can race Cordis' inject callback during
   * startup; callers must await this barrier before resolving an `acp-*` route,
   * otherwise a configured ACP default can be mistaken for an unknown native
   * provider and fall through to DSH's LLM stub.
   */
  readonly ready: Promise<void>
  /**
   * Current agents, keyed by agent id (detached snapshot). Writes go through
   * the settings service (`settings.update/mutate/replace` on `dsh-acp`); this
   * registry is the read + watch + route-registration side.
   */
  agents(): ReadonlyMap<string, AcpAgentConfig>
  /** Resolve an LLM route id (`acp-<id>`) to its agent; undefined for foreign/unknown routes. */
  resolveRoute(provider: string): AcpResolvedAgent | undefined
  /** Micro-generation slot backing swappable ACP business implementations. */
  readonly generationSlot?: KernelGenerationSlot<AcpSwappableGeneration>
}

export interface InstalledProfileRegistryOptions {
  /** Mount the additive dshAcp activity Remote in the provider composition.
   * The additive provider composition mounts its own service when enabled. */
  installRemote?: boolean
  /** Connection knobs forwarded to every probe (tests shorten the teardown ladder). */
  probeOptions?: AcpProbeOptions
  /**
   * 加载期解析的 subprocess seam（host composition 经
   * ./subprocess.ts 的 `resolveSubprocessSeam` 解析一次后传入；probe 经它
   * spawn）。缺席 = 未接线，probe 以 spawn-failure fail closed。
   */
  subprocess?: SubprocessSeamResolution
  /** Optional overrides for the micro-generation slot (primarily for targeted tests). */
  microGeneration?: {
    readonly slotName?: string
    readonly swappableEntryUrl?: string
    readonly initialNamespace?: unknown
  }
}

/** Release ACP producers alongside native jobs during owner-scope disposal.
 * session/disposed follows that scope's cleanup, so waiting for it alone
 * deadlocks when jobs are still waiting for the Agent process to stop. */
export function installAcpSessionRuntimeCleanup(
  ctx: Context,
  disposeSession: (session: { readonly id: string; readonly identity?: object }) => Promise<void>,
): () => Promise<void> {
  const owners = new Map<Agent, () => void>()
  const pendingCleanups = new Set<Promise<void>>()
  let closed = false
  let closing: Promise<void> | undefined
  const attach = (agent: Agent): void => {
    if (closed || owners.has(agent)) return
    const detach = agent.ctx.effect(
      () => () => {
        const operation = Promise.resolve().then(() => disposeSession({ id: agent.id, identity: agent.session }))
        pendingCleanups.add(operation)
        const release = () => {
          pendingCleanups.delete(operation)
          owners.delete(agent)
        }
        void operation.then(release, release)
        return operation
      },
      'ACP session runtime owner cleanup',
    )
    owners.set(agent, detach)
  }
  ctx.on('agent/created', ({ agent }) => {
    attach(agent)
    return undefined
  })
  // A plugin can be enabled after the owner was created.
  for (const agent of ctx.get('agents', false)?.list() ?? []) attach(agent)
  ctx.on('session/disposed', disposeSession)
  return () => {
    if (closing !== undefined) return closing
    closed = true
    return (closing = (async () => {
      const failures = new Set<unknown>()
      const detaching = [...owners.values()].map(async (detach) => {
        await detach()
      })
      // Cordis detachers are single-shot. A second call does not join an
      // owner-initiated cleanup, so retain and await its actual operation.
      while (detaching.length > 0 || pendingCleanups.size > 0) {
        const results = await Promise.allSettled([...detaching.splice(0), ...pendingCleanups])
        for (const result of results) if (result.status === 'rejected') failures.add(result.reason)
      }
      owners.clear()
      if (failures.size > 0) throw new AggregateError([...failures], 'ACP session runtime cleanup failed')
    })())
  }
}

/** Keep ACP routes synchronized with Loader-owned volatile Agent configuration. */
export async function installInstalledProfileRegistry(
  ctx: Context,
  config: Config,
  options: InstalledProfileRegistryOptions = {},
): Promise<InstalledProfileRegistry> {
  ensureHostLiveDiagnostics(ctx)
  const continuity = ensureHostContinuity(ctx)
  const executionFacts = await ctx.plugin(AcpSessionFacts)
  assertScopeActive(ctx)
  const registrations = new Map<string, AdapterRegistrationHandle>()
  let routeGenerations = new Map<string, { identity: string; generation: string }>()
  const ownsProvider = (provider: string): boolean => {
    const id = acpAgentIdFromRoute(provider)
    return id !== undefined && registrations.has(id)
  }
  const isForeignProvider = (provider: string): boolean =>
    !ownsProvider(provider) && ctx.llm.listProviders().some((row) => row.id === provider)
  await installAcpForkTools(ctx, ownsProvider)
  assertScopeActive(ctx)
  const readFacts = sessionFactsReader(ctx)
  const readToolAdmission = installStepToolAdmissions(ctx)
  let disposed = false
  const log = createAcpLogger(ctx.logger)
  const sidecar = installAcpSidecar(ctx, continuity.uncommittedWithdrawals)
  const stopCreates =
    sidecar?.independentSessions &&
    installCreateAgentSession(
      ctx,
      sidecar.independentSessions,
      () => [...registrations.keys()],
      (id) => routeGenerations.get(acpRouteId(id))?.identity,
    )
  const profileAdapters = new Map<string, ProfileAdapterSlotProxy>()
  const namedSteps = new NamedModelSteps()
  const canSwitchNamedModel = (provider: string) => {
    const profile = acpAgentIdFromRoute(provider)
    return profile !== undefined && profileAdapters.get(profile)?.supportsNamedModelSwitch(provider) === true
  }
  if (sidecar !== undefined)
    installAcpBackendGuard(ctx, {
      namedSteps,
      sidecar,
      ownsProvider,
      canSwitchNamedModel,
      confirmModelSwitch: async (profileId, sessionId, owner, binding, target, signal, requireKnownAgent) => {
        const adapter = profileAdapters.get(profileId)
        if (adapter === undefined) throw new Error('The selected ACP Agent is no longer available.')
        await adapter.confirmModelSwitch(sessionId, owner, binding, target, signal, requireKnownAgent)
      },
    })
  // The additive composition has no AgentLoop constructor to hand this seam
  // down. Resolve the host-owned service at the composition boundary instead;
  // keeping the explicit option is useful for isolated tests and embedders.
  const subprocess = options.subprocess ?? resolveSubprocessSeam(ctx)
  const holder = ctx as Context & { get(name: string, strict?: boolean): unknown }
  const sessionStore =
    typeof holder.get === 'function'
      ? (holder.get('sessions') as
          | ({
              get(id: string): Session | undefined
              flush(session: Session): Promise<boolean>
            } & AntigravityLiveSubagentWriterDeps['sessions'])
          | undefined)
      : undefined
  let externalSubagentProjector: ExternalSubagentProjector | undefined
  let antigravityLiveWriter: AntigravityLiveSubagentWriter | undefined
  const projectionOwners = new Set<ExternalSubagentProjector>()
  const persistenceFiber =
    sidecar === undefined
      ? undefined
      : ctx.inject(['sessionPersistence', 'sessions', 'sessionProjections'], (childCtx: Context) => {
          if (disposed) return
          const persistence = (childCtx as Context & { sessionPersistence: SessionPersistence }).sessionPersistence
          let publishChild: ReturnType<typeof installExternalChildCatalog> | undefined
          const catalog =
            sessionStore === undefined
              ? undefined
              : childCtx.plugin({
                  name: 'dsh-acp-external-child-catalog',
                  apply(catalogCtx: Context) {
                    publishChild = installExternalChildCatalog(catalogCtx, sessionStore)
                  },
                })
          const publishChildSafe =
            catalog === undefined
              ? undefined
              : async (header: Parameters<NonNullable<typeof publishChild>>[0], label: string) => {
                  await catalog.await()
                  if (publishChild === undefined) throw new Error('ACP_SUBAGENT_CATALOG_UNAVAILABLE')
                  await publishChild(header, label)
                }
          const projector = new ExternalSubagentProjector(persistence, sidecar, publishChildSafe)
          const agyLiveWriter =
            sessionStore === undefined
              ? undefined
              : new AntigravityLiveSubagentWriter({
                  ctx: childCtx,
                  sidecar,
                  persistence,
                  sessions: sessionStore,
                  publishChild: publishChildSafe,
                  log,
                  onPeerMessageSent: (targetVendorId, parentDshSessionId) => {
                    for (const adapter of profileAdapters.values()) {
                      void adapter.antigravitySubagents
                        ?.wakePeerOrChild?.(targetVendorId, parentDshSessionId)
                        .catch((error: unknown) => {
                          log.warn(
                            `dsh-acp: failed to wake antigravity peer/child ${targetVendorId}: ${error instanceof Error ? error.message : String(error)}`,
                          )
                        })
                    }
                  },
                })
          antigravityLiveWriter = agyLiveWriter
          projectionOwners.add(projector)
          externalSubagentProjector = projector
          void projector
            .repairInterrupted()
            .then((summary) => {
              if (summary.repaired > 0 || summary.conflicted > 0) {
                log.info(
                  `dsh-acp: external subagent projection recovery completed (repaired=${summary.repaired}, conflicted=${summary.conflicted})`,
                  {
                    operation: 'subagent-projection-repair',
                    result: summary.conflicted > 0 ? 'conflict' : 'ok',
                  },
                )
              }
            })
            .catch((error: unknown) => {
              log.warn(
                `dsh-acp: external subagent projection recovery failed: ${error instanceof Error ? error.message : String(error)}`,
                { operation: 'subagent-projection-repair', result: 'error' },
              )
            })
            .finally(() => {
              // Hydrate persisted & historical Antigravity subagents and main-session sync right after repair finishes
              for (const adapter of profileAdapters.values()) {
                void adapter.antigravitySubagents?.bootstrapFromSidecar?.().catch((error: unknown) => {
                  log.warn(
                    `dsh-acp: antigravity subagent bootstrap failed: ${error instanceof Error ? error.message : String(error)}`,
                  )
                })
                void adapter.antigravityMainSync?.bootstrapFromSidecar?.().catch((error: unknown) => {
                  log.warn(
                    `dsh-acp: antigravity main sync bootstrap failed: ${error instanceof Error ? error.message : String(error)}`,
                  )
                })
              }
            })
          childCtx.effect(function* () {
            // Keep the exact catalog fiber registered while accepted transactions finish.
            if (catalog !== undefined) yield catalog.dispose
            yield childCtx.effect(() => async () => {
              if (antigravityLiveWriter === agyLiveWriter) antigravityLiveWriter = undefined
              await agyLiveWriter?.close().catch((error: unknown) => {
                log.warn(
                  `dsh-acp: antigravity live writer close failed: ${error instanceof Error ? error.message : String(error)}`,
                )
              })
              if (externalSubagentProjector === projector) externalSubagentProjector = undefined
              await projector.close()
              projectionOwners.delete(projector)
            })
          }, 'dsh-acp: drain external subagent projector before catalog disposal')
        })
  let attachments: Pick<AttachmentStore, 'readImage' | 'imageLimits' | 'saveImages'> | undefined
  try {
    attachments = holder.get('attachments') as
      Pick<AttachmentStore, 'readImage' | 'imageLimits' | 'saveImages'> | undefined
  } catch {
    attachments = undefined
  }
  // Resolve these host-owned services lazily. The provider composition can be
  // mounted before userQuestions/agents, and a live Agent must be looked up for
  // every interactive request so DSH remains the lifecycle and audit owner.
  const resolveNativeQuestions = (dshSessionId: string): AcpNativeQuestionBinding | undefined => {
    let userQuestions: AcpNativeUserQuestionService | undefined
    let approval: import('../../domain/policy/permissions.ts').AcpNativeApprovalService | undefined
    let agents: { get(id: string): unknown } | undefined
    try {
      userQuestions = (ctx as unknown as { userQuestions?: AcpNativeUserQuestionService }).userQuestions
    } catch {
      /* optional seam */
    }
    try {
      agents = (ctx as unknown as { agents?: { get(id: string): unknown } }).agents
    } catch {
      /* optional seam */
    }
    try {
      userQuestions ??= holder.get('userQuestions') as AcpNativeUserQuestionService | undefined
    } catch {
      /* optional seam */
    }
    try {
      approval = holder.get('approval') as
        import('../../domain/policy/permissions.ts').AcpNativeApprovalService | undefined
    } catch {
      /* optional seam */
    }
    try {
      agents ??= holder.get('agents') as { get(id: string): unknown } | undefined
    } catch {
      /* optional seam */
    }
    if (
      (userQuestions === undefined && approval === undefined) ||
      agents === undefined ||
      agents.get(dshSessionId) === undefined
    )
      return undefined
    const locale = hostLocale(ctx)
    const requestOwner = agents.get(dshSessionId) as Agent
    return {
      ...(userQuestions === undefined
        ? {}
        : {
            userQuestions,
            permissionQuestions: externalAgentPermissionQuestions(
              ctx,
              () => agents?.get(dshSessionId) as Agent | undefined,
              userQuestions,
              locale,
            ),
          }),
      ...(approval === undefined
        ? {}
        : { approval: externalAgentApproval(ctx, () => agents?.get(dshSessionId) as Agent | undefined) }),
      getAgent: () => agents?.get(dshSessionId),
      onUnavailable: (issue) => {
        if (agents?.get(dshSessionId) !== requestOwner || requestOwner.status !== 'running') return
        ctx.emit('api-session/error', requestOwner.id, `${issue.message} (${issue.code})`)
      },
      ...(locale === undefined ? {} : { locale }),
    }
  }
  const ledgerStore: DispatchLedgerStore =
    sidecar === undefined
      ? {
          begin: async () => {
            throw new Error('ACP sidecar is unavailable; durable dispatch ledger is required')
          },
          settle: async () => {
            throw new Error('ACP sidecar is unavailable; durable dispatch ledger is required')
          },
          read: async () => undefined,
        }
      : {
          begin: (record, previous) => sidecar.beginDispatch(record, previous),
          settle: (sessionId, key) =>
            sidecar.settleDispatch(sessionId as Parameters<AcpSidecar['settleDispatch']>[0], key),
          read: async (sessionId, key) =>
            await sidecar.readDispatch(sessionId as Parameters<AcpSidecar['readDispatch']>[0], key),
        }
  let agents: Record<string, AcpAgentConfig> = {}
  // Desired settings and the last successfully installed snapshot are kept
  // separate. A partially failed registration must never make an old route's
  // closure observe `undefined` just because the settings watcher advanced.
  let activeAgents: Record<string, AcpAgentConfig> = {}
  // Adapters are also the owner of provider-composition recovery verbs. Keep
  // this map available before constructing the additive Remote service.
  const retiringProfiles = new Set<Promise<void>>()
  const closeProfile = (adapter: ProfileAdapterSlotProxy): Promise<void> => {
    const completion = Promise.withResolvers<void>()
    retiringProfiles.add(completion.promise)
    const release = (): void => {
      retiringProfiles.delete(completion.promise)
    }
    void completion.promise.then(release, release)
    try {
      void adapter.close().then(completion.resolve, completion.reject)
    } catch (error) {
      completion.reject(error)
    }
    return completion.promise
  }
  const controlSubscribers = new Map<string, Set<() => void>>()
  const controlsChanged = (sessionId: string): void => {
    for (const notify of controlSubscribers.get(sessionId) ?? []) notify()
  }
  const microGen = new AcpMicroGenerationManager(
    ctx,
    {
      ctx,
      readActiveAgent: (id) => activeAgents[id],
      subprocess,
      sessionOf: (sessionId) => acpSessionView(ctx, sessionStore?.get(sessionId), readFacts),
      ledgerStore,
      sidecar,
      attachments,
      resolveQuestions: resolveNativeQuestions,
      projectExternalDelegation:
        sidecar === undefined
          ? undefined
          : async (operation) => {
              const projector = externalSubagentProjector
              if (projector === undefined) throw new Error('ACP_SUBAGENT_PERSISTENCE_UNAVAILABLE')
              await projector.withProjection(async (project) => {
                await operation(async (observation, context) => {
                  const store = sessionStore
                  if (store === undefined) throw new Error('ACP_SUBAGENT_PARENT_UNAVAILABLE')
                  const parent = store.get(context.parentDshSessionId)
                  if (parent === undefined) throw new Error('ACP_SUBAGENT_PARENT_UNAVAILABLE')
                  const result = await project(observation, {
                    ...context,
                    flushParent: async () =>
                      await flushClosedParent(
                        store,
                        context.parentDshSessionId,
                        parent,
                        () => readFacts(parent).turnOpen,
                      ),
                  })
                  return result?.childSessionId
                })
              })
            },
      log: (message, fields) => log.warn(message, fields ?? { operation: 'claude-draft-subagent-capability' }),
      terminalJobs: (sessionId) => resolveTerminalJobs(ctx, sessionId),
      readToolAdmission,
      controlsChanged,
      hostRoot: ctx.root,
      qwenTaskJobs: (sessionId) => resolveQwenTaskJobs(ctx, sessionId),
      continuity,
      namedSteps,
      getAntigravityLiveWriter: () => antigravityLiveWriter,
      getSessions: () => sessionStore,
      readReviewConfig: () => ({
        enabled: config.aiApproval.get(),
        devinModel: config.devinReviewModel.get(),
      }),
      readRuntimeLifecycleConfig: () => ({
        idleTimeoutMinutes: config.idleTimeoutMinutes?.get() ?? DEFAULT_IDLE_TIMEOUT_MINUTES,
        maxLiveRuntimes: config.maxLiveRuntimes?.get() ?? DEFAULT_MAX_LIVE_RUNTIMES,
      }),
      listActiveProfileIds: () => [...registrations.keys()],
    },
    options.microGeneration === undefined
      ? undefined
      : {
          ...(options.microGeneration.slotName === undefined ? {} : { slotName: options.microGeneration.slotName }),
          ...(options.microGeneration.swappableEntryUrl === undefined
            ? {}
            : { swappableEntryUrl: options.microGeneration.swappableEntryUrl }),
        },
  )
  try {
    await microGen.initialize(options.microGeneration?.initialNamespace)
    assertScopeActive(ctx)
  } catch (error) {
    await microGen.dispose().catch(() => undefined)
    throw error
  }
  installWorkingDirectoryGuard(
    ctx,
    (profileId) => profileAdapters.get(profileId),
    isForeignProvider,
    sidecar === undefined ? undefined : (sessionId) => sidecar.readLatestBinding(sessionId),
  )
  // A turn finishing or a browser leaving the conversation does not dispose
  // the host session. Its actual teardown releases ACP processes and jobs.
  const disposeSessionRuntimeCleanup = installAcpSessionRuntimeCleanup(ctx, async (session) => {
    await Promise.all([...profileAdapters.values()].map((adapter) => adapter.disposeSession(session)))
  })
  const ownedSidecar = sidecar
  const ownedSessionReadGate = async (sessionId: string): Promise<boolean> => {
    // The sidecar is the authority for both audit and Activity ownership;
    // SessionStore liveness is intentionally not accepted as a grant.
    return (await ownedSidecar?.hasDurableActivityOwner(sessionId as never)) ?? false
  }
  const activityReadStatus = async (sessionId: string): Promise<'owned' | 'binding-pending' | 'denied'> => {
    let liveProvider: string | undefined
    try {
      liveProvider = sessionStore?.get(sessionId)?.requestHeader()?.config.provider
    } catch {
      liveProvider = undefined
    }
    return activityReadStatusOf({
      sessionId,
      sidecar,
      liveProvider,
      ownsProvider,
    })
  }
  const canRegisterRemote =
    typeof (ctx as Context & { reflect?: { provide?: unknown } }).reflect?.provide === 'function'
  let existingRemote: unknown
  try {
    existingRemote = holder.get('dshAcp')
  } catch {
    existingRemote = undefined
  }
  let nativeForkRegistrar: ReturnType<typeof createNativeForkRegistrar> | undefined
  let initializeNativeForkScope: (() => void) | undefined
  let handoffs: AcpHandoffs | undefined
  if (options.installRemote === true && canRegisterRemote && sidecar !== undefined && existingRemote === undefined) {
    const handoffService = (handoffs = new AcpHandoffs(
      ctx,
      sidecar,
      (provider) => routeGenerations.get(provider)?.identity ?? null,
    ))
    const pickerDefault = new HandoffPickerDefault(ctx, ownsProvider)
    const registrar = (nativeForkRegistrar = createNativeForkRegistrar(ctx, sidecar))
    let nativeForkScope:
      { readonly ok: true; readonly value: string } | { readonly ok: false; readonly error: unknown } | undefined
    initializeNativeForkScope = () => {
      try {
        nativeForkScope = { ok: true, value: sidecar.initializeNativeForkScope() }
      } catch (error) {
        nativeForkScope = { ok: false, error }
      }
    }
    const retryLifetime = new AbortController()
    ctx.effect(() => () => retryLifetime.abort())
    new AcpRemoteService(ctx, {
      createdSessions: (source) => sidecar.independentSessions?.list(source) ?? [],
      resolveVendorSubagent: (vendorChildId) => sidecar.getLiveSubagentChildByVendorId(vendorChildId),
      selectBlankSessionModel: (id, target, authorize) => pickerDefault.selectBlank(id, target, authorize),
      restoreHandoffSource: (id, source, target, authorize) => pickerDefault.restore(id, source, target, authorize),
      handoff: (sessionId, command, authorize, principal) =>
        handoffService.action(sessionId, command, authorize, principal),
      retryModelSwitchInput: (id, seq, principal, authorized, signal, canSelectModel) =>
        retryModelSwitchInput(
          ctx,
          sidecar,
          id,
          seq,
          principal,
          authorized,
          AbortSignal.any([signal, retryLifetime.signal]),
          async (profile, optionId, target) => {
            const adapter = profileAdapters.get(profile)
            if (!adapter || !canSelectModel?.()) throw new Error('ACP model selection is unavailable.')
            await adapter.setAgentSessionOption(
              id,
              { kind: 'config', id: optionId, value: target },
              canSelectModel,
              signal,
            )
          },
          canSwitchNamedModel,
        ),
      nativeForkScope: () => {
        if (nativeForkScope === undefined) throw new Error('ACP fork scope has not been initialized')
        if (!nativeForkScope.ok) throw nativeForkScope.error
        return nativeForkScope.value
      },
      nativeFork: (sessionId, sourceSessionId, atSeq) =>
        registrar.register({ dshSessionId: sessionId, sourceSessionId, atSeq }),
      registry: {
        // Remote health addresses a configured profile by its stable settings
        // id (`codex`), while the LLM registry addresses the execution route
        // as `acp-codex`. Keep those two namespaces separate; otherwise the
        // Settings panel's targeted check is always reported as unknown.
        agents: () => new Map(Object.entries(agents)),
        registeredProviders: () => [...registrations.keys()].map(acpRouteId),
        switchableProviders: () =>
          [...registrations.keys()]
            .filter((id) => profileAdapters.get(id)?.supportsNamedModelSwitch(acpRouteId(id)))
            .map(acpRouteId),
        registeredProviderGenerations: () =>
          Object.fromEntries([...routeGenerations].map(([route, { generation }]) => [route, generation])),
        // Health delegates to the exact adapter registered for the profile;
        // this keeps Settings and the stock ModelPicker on one cache/key and
        // one in-flight probe. There is deliberately no detached fallback.
        probeCacheFor: (profileId) => profileAdapters.get(profileId),
        modelsChanged: (profileIds) => {
          for (const id of profileIds) registrations.get(id)?.replace([acpRouteId(id)])
        },
      },
      // Health's executable/version facts must use the same host subprocess
      // seam as the ACP probe.  Omitting this made a successful probe coexist
      // with executable=false/version=null in the Settings panel.
      subprocess,
      hostVersion: currentHostVersionMismatch,
      approvalChildren: createApprovalChildrenReader(ctx, ownsProvider),
      teamManagement: createTeamManagement(
        ctx,
        ownsProvider,
        async (id) => {
          const lookup = await sidecar.readLatestBinding(id as never)
          return lookup?.status === 'ok' ? lookup.binding.provider : undefined
        },
        { sidecar, adapterFor: (provider) => profileAdapters.get(provider.slice(4)) },
      ),
      // Header/audit facts are read-only host facts.  Keeping them here makes
      // the additive provider composition useful to the stock header utility
      // without creating a second Agent lifecycle in the provider bridge.
      backendFacts: {
        readBindingProvider: async (sessionId) => {
          const lookup = await sidecar.readLatestBinding(sessionId as never).catch(() => undefined)
          return lookup?.status === 'ok' ? lookup.binding.provider : undefined
        },
        peekHeaderProvider: async (sessionId) => {
          const session = sessionStore?.get(sessionId)
          if (session === undefined) throw new Error('DSH session is not available')
          return session.requestHeader()?.config.provider
        },
        hasLiveAgent: (sessionId) => sessionStore?.get(sessionId) !== undefined,
      },
      bindingFacts: {
        countBoundSessions: async (provider) => {
          const bindings = await sidecar.listBindings()
          return bindings.filter((entry) => entry.binding.provider === provider).length
        },
        listBoundProviders: () => sidecar.listBoundProviders(),
      },
      auditTimeline: {
        list: async (sessionId, afterSeq, limit, throughSeq) => {
          const rows = await sidecar.listPage(sessionId as never, afterSeq, limit, throughSeq)
          return rows.map(auditTimelineRowOf)
        },
        hasMore: async (sessionId, seq, throughSeq) =>
          (await sidecar.listPage(sessionId as never, seq, 1, throughSeq)).length > 0,
        head: async (sessionId) => sidecar.auditHead(sessionId as never),
        scanPage: async (sessionId, afterSeq, limit, throughSeq) => {
          const page = await sidecar.listPageScan(sessionId as never, afterSeq, limit, throughSeq)
          return { ...page, entries: page.entries.map(auditTimelineRowOf) }
        },
      },
      activityTimeline: {
        snapshot: (sessionId, limit, filter) => sidecar.activitySnapshot(sessionId as never, limit, filter),
        ...(sidecar.activitySummarySnapshot === undefined
          ? {}
          : {
              summarySnapshot: (sessionId: string, limit: number, filter?: AcpActivityFilterView) =>
                sidecar.activitySummarySnapshot!(sessionId as never, limit, filter),
            }),
        ...(sidecar.activityOpeningSnapshot === undefined
          ? {}
          : {
              openingSnapshot: (sessionId: string, throughRevision: number, filter?: AcpActivityFilterView) =>
                sidecar.activityOpeningSnapshot!(sessionId as never, throughRevision, filter),
            }),
        page: (sessionId, afterRevision, limit, filter, throughRevision) =>
          sidecar.activityPage(sessionId as never, afterRevision, limit, filter, throughRevision),
        ...(sidecar.activitySummaryPage === undefined
          ? {}
          : {
              summaryPage: (
                sessionId: string,
                afterRevision: number,
                limit: number,
                filter?: AcpActivityFilterView,
                throughRevision?: number,
              ) => sidecar.activitySummaryPage!(sessionId as never, afterRevision, limit, filter, throughRevision),
            }),
        ...(sidecar.activityDetailAtRevision === undefined
          ? {}
          : {
              detailAtRevision: (sessionId: string, revisionSeq: number) =>
                sidecar.activityDetailAtRevision!(sessionId as never, revisionSeq),
            }),
        head: (sessionId, filter) => sidecar.activityHead(sessionId as never, filter),
        subscribe: (sessionId, filter, subscriber) =>
          sidecar.subscribeActivity(sessionId as never, filter ?? {}, subscriber),
      },
      ownedSessionReadGate,
      activityReadStatus,
      activityAccess: ownedSessionReadGate,
      projectedSubagentIds: () => sidecar.listProjectedSubagentIds(),
      imageInputAvailable: attachments !== undefined,
      recoveryStateStore: {
        read: async (sessionId) => {
          const adapters = [...profileAdapters.values()]
          const fallback = adapters
            .map((adapter) => adapter.recoveryStateFallback(sessionId))
            .find((candidate) => candidate !== undefined)
          // An in-memory gate exists only when durable recovery persistence
          // failed, so it must outrank any older healthy sidecar record.
          let visibleState = fallback ?? (await sidecar.readRecoveryState(sessionId as never))
          if (fallback === undefined && visibleState !== undefined) {
            const profileId =
              visibleState.provider === undefined ? undefined : acpAgentIdFromRoute(visibleState.provider)
            const adapter = profileId === undefined ? undefined : profileAdapters.get(profileId)
            if (adapter?.isSavingDirectoryFork(sessionId, visibleState)) visibleState = undefined
            else if (
              visibleState.kind === 'reconnect-required' &&
              (await adapter?.isAutomaticDirectoryHandoff(sessionId, visibleState))
            )
              visibleState = { ...visibleState, kind: 'healthy' }
          }
          // A real recovery outcome (especially outcome-unknown) always wins.
          // Settlement status is volatile display context and is never written
          // to the recovery sidecar.
          const localStatus =
            visibleState === undefined || visibleState.kind === 'healthy'
              ? adapters
                  .map((adapter) => adapter.localSettlementStatus(sessionId))
                  .find((candidate) => candidate !== undefined)
              : undefined
          return recoveryViewWithLocalStatus(sessionId, visibleState, localStatus)
        },
      },
      recoveryAdapter: (provider) => {
        const id = acpAgentIdFromRoute(provider)
        return id === undefined ? undefined : profileAdapters.get(id)
      },
      agentSessionChanges: {
        canRead: async (sessionId) =>
          sessionStore?.get(sessionId) !== undefined || (await ownedSessionReadGate(sessionId)),
        subscribe: (sessionId, changed) => {
          const subscribers = controlSubscribers.get(sessionId) ?? new Set<() => void>()
          controlSubscribers.set(sessionId, subscribers)
          subscribers.add(changed)
          return () => {
            subscribers.delete(changed)
            if (subscribers.size === 0) controlSubscribers.delete(sessionId)
          }
        },
      },
      swarm: {
        canRead: async (sessionId) =>
          sessionStore?.get(sessionId) !== undefined ||
          sidecar.hasLiveSubagentChild(sessionId) ||
          (await ownedSessionReadGate(sessionId)),
        snapshot: async (sessionId, canReadSession) => {
          let rootDshSessionId = sessionId
          const visited = new Set<string>([sessionId])
          for (let depth = 0; depth < 16; depth++) {
            const child = sidecar.getLiveSubagentChildByDshSessionId(rootDshSessionId)
            if (!child) break
            const parentId = child.parentDshSessionId
            if (!parentId || visited.has(parentId)) break
            if (!canReadSession(parentId)) return null
            visited.add(parentId)
            rootDshSessionId = parentId
          }
          if (
            rootDshSessionId !== sessionId &&
            sessionStore?.get(rootDshSessionId) === undefined &&
            !(await ownedSessionReadGate(rootDshSessionId))
          ) {
            return null
          }
          const lookup = await sidecar.readLatestBinding(rootDshSessionId as never).catch(() => undefined)
          if (lookup?.status !== 'ok') return null
          const profileId = acpAgentIdFromRoute(lookup.binding.provider)
          if (profileId === undefined) return null
          const profileConfig = activeAgents[profileId] ?? agents[profileId]
          if (effectiveRuntimeOf(profileId, profileConfig) !== 'antigravity') return null
          const adapter = profileAdapters.get(profileId)
          if (adapter === undefined) return null
          const rootSession = sessionStore?.get(rootDshSessionId)
          const view = await adapter.antigravitySubagents.getSwarmSnapshot({
            dshSessionId: rootDshSessionId,
            acpSessionId: lookup.binding.agentSessionId,
            bindingGeneration: lookup.binding.generation ?? 1,
            cwd: lookup.binding.canonicalCwd ?? rootSession?.header?.cwd,
            delegationDepth: rootSession?.header?.delegationDepth ?? 0,
          })
          if (view === null) return null
          return {
            ...view,
            members: view.members.map((member) => {
              const allowedSelf = member.dshSessionId !== null && canReadSession(member.dshSessionId)
              const allowedParent = member.parentDshSessionId !== null && canReadSession(member.parentDshSessionId)
              return {
                ...member,
                dshSessionId: allowedSelf ? member.dshSessionId : null,
                parentDshSessionId: allowedSelf && allowedParent ? member.parentDshSessionId : null,
              }
            }),
          }
        },
        subscribe: async (sessionId, canReadSession, changed) => {
          let rootDshSessionId = sessionId
          const visited = new Set<string>([sessionId])
          for (let depth = 0; depth < 16; depth++) {
            const child = sidecar.getLiveSubagentChildByDshSessionId(rootDshSessionId)
            if (!child) break
            const parentId = child.parentDshSessionId
            if (!parentId || visited.has(parentId)) break
            if (!canReadSession(parentId)) return () => {}
            visited.add(parentId)
            rootDshSessionId = parentId
          }
          const unsubs: Array<() => void> = []
          const addControlSub = (id: string): void => {
            const subscribers = controlSubscribers.get(id) ?? new Set<() => void>()
            controlSubscribers.set(id, subscribers)
            subscribers.add(changed)
            unsubs.push(() => {
              subscribers.delete(changed)
              if (subscribers.size === 0) controlSubscribers.delete(id)
            })
          }
          addControlSub(sessionId)
          if (rootDshSessionId !== sessionId) addControlSub(rootDshSessionId)
          for (const [profileId, adapter] of profileAdapters.entries()) {
            const profileConfig = activeAgents[profileId] ?? agents[profileId]
            if (effectiveRuntimeOf(profileId, profileConfig) !== 'antigravity') continue
            unsubs.push(adapter.antigravitySubagents.subscribeSwarm(rootDshSessionId, changed))
          }
          const lookup = await sidecar.readLatestBinding(rootDshSessionId as never).catch(() => undefined)
          if (lookup?.status === 'ok') {
            const profileId = acpAgentIdFromRoute(lookup.binding.provider)
            if (profileId !== undefined) {
              const profileConfig = activeAgents[profileId] ?? agents[profileId]
              if (effectiveRuntimeOf(profileId, profileConfig) === 'antigravity') {
                const adapter = profileAdapters.get(profileId)
                const rootSession = sessionStore?.get(rootDshSessionId)
                adapter?.antigravitySubagents.primeParent(lookup.binding.agentSessionId, {
                  dshSessionId: rootDshSessionId,
                  bindingGeneration: lookup.binding.generation ?? 1,
                  ...(lookup.binding.canonicalCwd ?? rootSession?.header?.cwd
                    ? { parentCwd: lookup.binding.canonicalCwd ?? rootSession?.header?.cwd }
                    : {}),
                  ...(rootSession?.header?.delegationDepth === undefined
                    ? {}
                    : { parentDelegationDepth: rootSession.header.delegationDepth }),
                })
              }
            }
          }
          return () => {
            for (const unsub of unsubs) {
              try {
                unsub()
              } catch {
                /* best effort */
              }
            }
          }
        },
      },
      agentSessionControl: (provider) => {
        const id = acpAgentIdFromRoute(provider)
        return id === undefined ? undefined : profileAdapters.get(id)
      },
      checkpoints: (() => {
        const toCheckpointView = (record: AcpCheckpointStoredRecord): AcpCheckpointRecordView => ({
          checkpointId: record.checkpointId,
          dshSessionId: record.dshSessionId,
          anchorPlacementId: record.anchorPlacementId,
          turnOrdinal: record.turnOrdinal,
          assistantMessageId: record.assistantMessageId,
          provider: record.provider,
          profileId: record.profileId,
          createdAt: record.createdAt,
        })

        const isRouteCheckpointCapable = (route: string | undefined): boolean => {
          if (route === undefined) return false
          const profileId = acpAgentIdFromRoute(route)
          if (profileId === undefined) return false
          const profileConfig = activeAgents[profileId] ?? agents[profileId]
          if (profileConfig === undefined || retiredAgentReason(profileId, profileConfig) !== undefined) return false
          if (effectiveRuntimeOf(profileId, profileConfig) === 'antigravity') return true
          return profileAdapters.get(profileId)?.supportsSessionCheckpoints(route) === true
        }

        const resolveSessionRoute = async (sessionId: string, providerHint?: string): Promise<string | undefined> => {
          const lookup = await sidecar.readLatestBinding(sessionId as never).catch(() => undefined)
          if (lookup?.status === 'ok') return lookup.binding.provider
          if (typeof providerHint === 'string' && providerHint.trim().length > 0) return providerHint.trim()
          const liveHeader = sessionStore?.get(sessionId)?.requestHeader()?.config.provider
          if (typeof liveHeader === 'string' && liveHeader.length > 0) return liveHeader
          try {
            const liveAgents = holder.get('agents', false) as
              | { get?: (id: string) => { model?: { current?: () => { provider?: string } | undefined } } | undefined }
              | undefined
            const liveSelected = liveAgents?.get?.(sessionId)?.model?.current?.()?.provider
            if (typeof liveSelected === 'string' && liveSelected.length > 0) return liveSelected
          } catch {
            /* optional seam */
          }
          try {
            const query = holder.get('sessionQuery', false) as
              | {
                  observeSession?: (
                    id: string,
                    opts: { projectionMode: 'all' },
                  ) => Promise<{
                    projections?: { values?: { modelSelection?: { next?: { provider?: string } } } }
                    [Symbol.dispose](): void
                  }>
                }
              | undefined
            const obs = await query?.observeSession?.(sessionId, { projectionMode: 'all' })
            if (obs !== undefined) {
              try {
                const savedProvider = obs.projections?.values?.modelSelection?.next?.provider
                if (typeof savedProvider === 'string' && savedProvider.length > 0) return savedProvider
              } finally {
                obs[Symbol.dispose]()
              }
            }
          } catch {
            /* optional seam */
          }
          return undefined
        }

        const assertSessionIdle = (sessionId: string): void => {
          for (const adapter of profileAdapters.values()) {
            if (adapter.hasBusySession(sessionId)) {
              throw new Error('ACP session is currently streaming; wait for or stop the current turn first.')
            }
          }
        }

        const reclaimWithProfile = async (
          preferredProfileId: string | undefined,
          uuids: readonly string[],
        ): Promise<string[]> => {
          if (uuids.length === 0) return []
          if (preferredProfileId !== undefined) {
            const adapter = profileAdapters.get(preferredProfileId)
            if (adapter !== undefined) return await adapter.reclaimAntigravityUuids(uuids)
          }
          for (const [id, adapter] of profileAdapters.entries()) {
            const cfg = activeAgents[id] ?? agents[id]
            if (effectiveRuntimeOf(id, cfg) === 'antigravity') {
              return await adapter.reclaimAntigravityUuids(uuids)
            }
          }
          return []
        }

        return {
          checkpointCapableProviderRoutes: async () => {
            const capable: string[] = []
            for (const id of registrations.keys()) {
              const route = acpRouteId(id)
              if (isRouteCheckpointCapable(route)) capable.push(route)
            }
            return capable.sort()
          },
          getPolicy: async () => sidecar.checkpoints?.readPolicy() ?? DEFAULT_ACP_CHECKPOINT_POLICY,
          setPolicy: async (patch) => {
            if (sidecar.checkpoints === undefined) throw new Error('ACP checkpoint store is unavailable')
            return sidecar.checkpoints.writePolicy(patch)
          },
          getSessionState: async (sessionId, providerHint) => {
            const policy = sidecar.checkpoints?.readPolicy() ?? DEFAULT_ACP_CHECKPOINT_POLICY
            const rows = sidecar.checkpoints?.listCheckpoints(sessionId) ?? []
            const tips = sidecar.checkpoints?.listBranchBindings(sessionId) ?? []
            const resolvedRoute = await resolveSessionRoute(sessionId, providerHint)
            const supported = rows.length > 0 || isRouteCheckpointCapable(resolvedRoute)
            return {
              supported,
              policy,
              checkpoints: rows.map(toCheckpointView),
              boundTipPlacementIds: tips.map((tip) => tip.tipPlacementId),
            }
          },
          anchorTurnPlacement: async (input) => {
            if (sidecar.checkpoints === undefined) return { boundTip: false }
            const lookup = await sidecar.readLatestBinding(input.sessionId as never).catch(() => undefined)
            const recovery = await sidecar.readRecoveryState(input.sessionId as never).catch(() => undefined)
            const fallbackLatestBinding =
              lookup?.status === 'ok' && recovery?.lastUserAction !== 'rebind-blank'
                ? {
                    acpSessionId: lookup.binding.agentSessionId,
                    bindingPayload: JSON.stringify(lookup.binding),
                    turnOrdinal: Math.max(1, lookup.binding.committedPromptOrdinal ?? 1),
                  }
                : undefined
            const result = sidecar.checkpoints.anchorTurnPlacement({
              ...input,
              ...(fallbackLatestBinding === undefined ? {} : { fallbackLatestBinding }),
            })
            return {
              ...(result.checkpoint === undefined ? {} : { checkpoint: toCheckpointView(result.checkpoint) }),
              boundTip: result.boundTip,
            }
          },
          deleteCheckpoint: async (input) => {
            if (sidecar.checkpoints === undefined) return { deleted: false }
            const existing = sidecar.checkpoints.getCheckpointById(input.sessionId, input.checkpointId)
            if (existing === undefined) return { deleted: false }
            const deleted = sidecar.checkpoints.deleteCheckpoint(input.sessionId, input.checkpointId)
            if (!deleted.deleted) return { deleted: false }
            let reclaimedSessionId: string | undefined
            if (deleted.reclaimableSessionId !== undefined) {
              const reclaimed = await reclaimWithProfile(existing.profileId, [deleted.reclaimableSessionId])
              reclaimedSessionId = reclaimed[0] ?? deleted.reclaimableSessionId
            }
            return {
              deleted: true,
              ...(reclaimedSessionId === undefined ? {} : { reclaimedSessionId }),
            }
          },
          prepareCheckpointBranch: async (input) => {
            if (sidecar.checkpoints === undefined) throw new Error('ACP checkpoint store is unavailable')
            assertSessionIdle(input.sessionId)

            let origin: 'blank' | 'checkpoint'
            let targetProfileId: string | undefined

            if (input.anchorPlacementId === null) {
              origin = 'blank'
              const latest = await sidecar.readLatestBinding(input.sessionId as never)
              if (latest?.status === 'ok') {
                targetProfileId = acpAgentIdFromRoute(latest.binding.provider) ?? latest.binding.profileId
                const adapter = profileAdapters.get(targetProfileId)
                if (adapter !== undefined) {
                  await adapter.rebindBlank(input.sessionId)
                }
              }
            } else {
              origin = 'checkpoint'
              const ckpt =
                input.checkpointId !== undefined && input.checkpointId !== null
                  ? sidecar.checkpoints.getCheckpointById(input.sessionId, input.checkpointId)
                  : sidecar.checkpoints.getCheckpointByAnchor(input.sessionId, input.anchorPlacementId)
              if (
                ckpt === undefined ||
                (ckpt.anchorPlacementId !== null && ckpt.anchorPlacementId !== input.anchorPlacementId)
              ) {
                throw new Error('ACP checkpoint is unavailable or has already been deleted for this turn')
              }
              targetProfileId = ckpt.profileId
              const adapter = profileAdapters.get(ckpt.profileId)
              if (adapter === undefined) {
                throw new Error(`ACP profile "${ckpt.profileId}" is no longer available`)
              }
              await adapter.forkWorkingSessionFromCheckpoint(input.sessionId, ckpt)
            }

            let reclaimedCount = 0
            if (
              input.mode === 'replaceSubtree' &&
              Array.isArray(input.reclaimPlacementIds) &&
              input.reclaimPlacementIds.length > 0
            ) {
              const plan = sidecar.checkpoints.reclaimPlacements({
                dshSessionId: input.sessionId,
                reclaimPlacementIds: input.reclaimPlacementIds,
                protectedAnchorPlacementId: input.anchorPlacementId,
              })
              if (plan.reclaimableSessionIds.length > 0) {
                const reclaimed = await reclaimWithProfile(targetProfileId, plan.reclaimableSessionIds)
                reclaimedCount = reclaimed.length > 0 ? reclaimed.length : plan.reclaimableSessionIds.length
              }
            }

            return {
              ok: true as const,
              origin,
              reclaimedCount,
            }
          },
          switchBranchTip: async (input) => {
            if (sidecar.checkpoints === undefined) return { ok: false, switched: false }
            assertSessionIdle(input.sessionId)

            if (input.tipPlacementId === null) {
              const latest = await sidecar.readLatestBinding(input.sessionId as never)
              const recovery = await sidecar.readRecoveryState(input.sessionId as never)
              if (latest?.status === 'ok' && recovery?.lastUserAction !== 'rebind-blank') {
                const profileId = acpAgentIdFromRoute(latest.binding.provider) ?? latest.binding.profileId
                const adapter = profileAdapters.get(profileId)
                if (adapter !== undefined) {
                  await adapter.rebindBlank(input.sessionId)
                  return { ok: true, switched: true }
                }
              }
              return { ok: true, switched: false }
            }

            const tip = sidecar.checkpoints.getBranchBinding(input.sessionId, input.tipPlacementId)
            if (tip !== undefined) {
              let profileId: string | undefined
              try {
                const parsed = JSON.parse(tip.bindingPayload) as { provider?: string; profileId?: string }
                profileId =
                  (typeof parsed.provider === 'string' ? acpAgentIdFromRoute(parsed.provider) : undefined) ??
                  parsed.profileId
              } catch {
                profileId = undefined
              }
              if (profileId === undefined) {
                const latest = await sidecar.readLatestBinding(input.sessionId as never)
                if (latest?.status === 'ok') {
                  profileId = acpAgentIdFromRoute(latest.binding.provider) ?? latest.binding.profileId
                }
              }
              const adapter = profileId === undefined ? undefined : profileAdapters.get(profileId)
              if (adapter === undefined) return { ok: false, switched: false }
              const switched = await adapter.activateBranchTipBinding(input.sessionId, tip)
              return { ok: true, switched }
            }

            // Fallback: fork a fresh working session from tipPlacementId's immutable checkpoint if present.
            const ckpt = sidecar.checkpoints.getCheckpointByAnchor(input.sessionId, input.tipPlacementId)
            if (ckpt !== undefined) {
              const adapter = profileAdapters.get(ckpt.profileId)
              if (adapter === undefined) return { ok: false, switched: false }
              const forkedBinding = await adapter.forkWorkingSessionFromCheckpoint(input.sessionId, ckpt)
              sidecar.checkpoints.upsertBranchBinding({
                dshSessionId: input.sessionId,
                tipPlacementId: input.tipPlacementId,
                acpSessionId: forkedBinding.agentSessionId,
                bindingPayload: JSON.stringify(forkedBinding),
              })
              return { ok: true, switched: true }
            }

            return { ok: false, switched: false }
          },
        }
      })(),
    })
  }

  // Each registered profile adapter owns both its model-catalog probe and the
  // Settings health view of that probe. There is no detached fallback cache.
  const ready = Promise.withResolvers<void>()
  // A create/resume may already be waiting when the plugin is unloaded.  Do
  // not leave that caller suspended forever: resolving the barrier lets the
  // authoritative route lookup fail closed below.  `resolve` is idempotent,
  // so normal initialization and disposal may safely race.
  ctx.effect(() => () => ready.resolve(), '@zaimokuza/dsh-acp-adapter: release ACP route readiness waiters')
  // Facts are constructed by the sorted builder above, so their JSON is
  // canonical; a string compare replaces a deep-equal helper.
  let registeredKey = ''
  const ensureRegistration = (): void => {
    const availableAgents = Object.fromEntries(
      Object.entries(agents).filter(([id, config]) => retiredAgentReason(id, config) === undefined),
    )
    const facts = acpRegistrationFacts(availableAgents)
    // Registration facts include the selector label, while the shared launch
    // identity additionally fences the model catalogue from command/args/env/
    // runtime edits. Values are hashed and never enter the registration key.
    const identities = Object.entries(availableAgents)
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([id, config]) => [id, profileLaunchIdentityHash(id, config)] as const)
    const key = JSON.stringify({ facts, identities })
    if (key === registeredKey) {
      activeAgents = { ...availableAgents }
      return
    }
    const previousActive = activeAgents
    const created: string[] = []
    const touched: string[] = []
    // Existing adapters resolve their config through this detached candidate
    // during replace/register; restore it if any registration fails.
    activeAgents = { ...availableAgents }
    try {
      for (const id of Object.keys(availableAgents)) {
        const config = availableAgents[id]
        if (config === undefined) continue
        let routeAdapter = profileAdapters.get(id)
        if (routeAdapter === undefined) {
          // Prepare profile adapter in the active micro-generation WITHOUT preempting
          // LocalSettlementOwner until LLM registration succeeds.
          microGen.prepareProfile(id)
          routeAdapter = microGen.getOrCreateProxy(id, () => activeAgents[id])
          profileAdapters.set(id, routeAdapter)
          created.push(id)
        }
        const route = acpRouteId(id)
        const handle = registrations.get(id)
        if (handle === undefined) {
          registrations.set(id, ctx.llm.registerAdapter([route], routeAdapter))
        } else {
          touched.push(id)
          handle.replace([route])
        }
      }
    } catch (error) {
      for (const id of created) {
        try {
          registrations.get(id)?.()
        } catch {
          /* best effort rollback */
        }
        registrations.delete(id)
        const adapter = profileAdapters.get(id)
        if (adapter !== undefined) void closeProfile(adapter).catch(() => undefined)
        profileAdapters.delete(id)
      }
      activeAgents = previousActive
      // A replace may have synchronously refreshed host metadata before a
      // later profile collided. Re-emit the old snapshot for those routes.
      for (const id of touched) {
        try {
          registrations.get(id)?.replace([acpRouteId(id)])
        } catch {
          /* best effort */
        }
      }
      throw error
    }
    // Only now that LLM registration succeeded, activate LocalSettlementOwner sinks
    // and bootstrap Antigravity watchers for newly created profiles.
    for (const id of created) {
      microGen.activateProfile(id)
      const routeAdapter = profileAdapters.get(id)
      if (routeAdapter !== undefined && antigravityLiveWriter !== undefined) {
        void routeAdapter.antigravitySubagents?.bootstrapFromSidecar?.().catch((error: unknown) => {
          log.warn(
            `dsh-acp: antigravity subagent bootstrap failed: ${error instanceof Error ? error.message : String(error)}`,
          )
        })
        void routeAdapter.antigravityMainSync?.bootstrapFromSidecar?.().catch((error: unknown) => {
          log.warn(
            `dsh-acp: antigravity main sync bootstrap failed: ${error instanceof Error ? error.message : String(error)}`,
          )
        })
      }
    }
    for (const [id, handle] of registrations) {
      if (availableAgents[id] !== undefined) continue
      handle()
      registrations.delete(id)
      const adapter = profileAdapters.get(id)
      if (adapter !== undefined) void closeProfile(adapter).catch(() => undefined)
      profileAdapters.delete(id)
    }
    // Advance only after the whole registration succeeds. A rename or catalog
    // refresh keeps its generation; reinstating even the same command gets a new one.
    routeGenerations = new Map(
      identities.map(([id, identity]) => {
        const route = acpRouteId(id)
        const previous = routeGenerations.get(route)
        return [
          route,
          previous?.identity === identity ? previous : { identity, generation: globalThis.crypto.randomUUID() },
        ]
      }),
    )
    registeredKey = key
  }

  installExternalAgentContext(ctx, (provider) => provider !== undefined && ownsProvider(provider))

  const onSettingsChange = (): void => {
    // llm-pi-ai precedent: a refused swap (route owned by another adapter
    // family) keeps the previous routes serving and advances no facts, so
    // returning to a working configuration re-applies.
    try {
      ensureRegistration()
    } catch (error: unknown) {
      log.error('dsh-acp: keeping the previously registered routes after a refused update', {
        operation: 'registry-sync',
        result: 'error',
      })
      log.error(error)
    }
  }

  // Capture the exact disposers: Cordis otherwise starts sibling cleanup concurrently.
  // Accepted projection/repair and final Activity writes retain their registry,
  // catalog, persistence scope and Sidecar until their final dependency use.
  const disposeResources = ctx.effect(function* () {
    const resources: Array<() => void | Promise<void>> = []
    const own = (dispose: () => void | Promise<void>) => {
      resources.push(dispose)
      return dispose
    }
    yield own(executionFacts.dispose)
    yield own(ctx.effect(() => () => sidecar?.dispose()))
    if (persistenceFiber !== undefined) yield own(persistenceFiber.dispose)
    if (nativeForkRegistrar !== undefined) yield own(nativeForkRegistrar.releaseQuery)
    yield own(disposeSessionRuntimeCleanup)
    yield own(
      ctx.effect(() => async () => {
        disposed = true
        await handoffs?.close()
        await stopCreates?.()
        await nativeForkRegistrar?.drain()
        externalSubagentProjector = undefined
        const projections = [...projectionOwners].map((projector) => projector.close())
        for (const handle of registrations.values()) {
          try {
            handle()
          } catch (error) {
            log.warn(`dsh-acp: route disposal failed: ${String(error)}`)
          }
        }
        registrations.clear()
        routeGenerations.clear()
        const results = await Promise.allSettled([...profileAdapters.values()].map(closeProfile))
        for (const result of results) {
          if (result.status === 'rejected')
            log.warn(`dsh-acp: profile runtime disposal failed: ${String(result.reason)}`)
        }
        profileAdapters.clear()
        while (retiringProfiles.size > 0) await Promise.allSettled([...retiringProfiles])
        await microGen.dispose()
        await Promise.allSettled(projections)
      }),
    )
    // Cordis serial effects skip later disposers on rejection. Attempt every
    // owned cleanup in order before reporting a failure, including final storage release.
    yield ctx.effect(() => async () => {
      const failures: unknown[] = []
      for (const dispose of resources.reverse()) {
        try {
          await dispose()
        } catch (error) {
          failures.push(error)
        }
      }
      if (failures.length > 0) throw new AggregateError(failures, 'ACP registry cleanup failed')
    })
  }, '@zaimokuza/dsh-acp-adapter: drain profile routes and projections before dependencies')
  const continuityLease = continuity.borrow(disposeResources)
  ctx.effect(function* () {
    yield disposeResources
    yield ctx.effect(() => () => continuityLease.close())
  }, '@zaimokuza/dsh-acp-adapter: retain registry cleanup until Host shutdown')

  // Initialize scope metadata only after its exact disposal chain is owned.
  // This setup is synchronous; Remote reads never create or replace the scope.
  initializeNativeForkScope?.()

  const refreshConfig = (initial = false): void => {
    if (disposed) return
    agents = structuredClone(config.agents.get())
    if (initial) {
      try {
        ensureRegistration()
      } catch (error: unknown) {
        log.error('dsh-acp: initial profile route registration failed', {
          operation: 'registry-sync',
          result: 'error',
        })
        log.error(error)
        ready.promise.catch(() => undefined)
        ready.reject(error)
        throw error
      }
    } else {
      onSettingsChange()
    }
    const reviewEnabled = config.aiApproval.get()
    const devinModel = config.devinReviewModel.get()
    microGen.configureApprovalReview(reviewEnabled, devinModel)
    microGen.configureRuntimeLifecycle({
      idleTimeoutMinutes: config.idleTimeoutMinutes?.get() ?? DEFAULT_IDLE_TIMEOUT_MINUTES,
      maxLiveRuntimes: config.maxLiveRuntimes?.get() ?? DEFAULT_MAX_LIVE_RUNTIMES,
    })
  }
  try {
    refreshConfig(true)
  } catch (error) {
    await disposeResources().catch(() => undefined)
    throw error
  }
  ready.resolve()
  if (sidecar !== undefined)
    installInheritedModelSelection(ctx, (provider) => {
      const id = acpAgentIdFromRoute(provider)
      return id === undefined ? undefined : profileAdapters.get(id)
    })
  ctx.on('loader/volatile-update', () => refreshConfig(false))

  return {
    ready: ready.promise,
    generationSlot: microGen.slot,
    agents: () => new Map(Object.entries(agents)),
    resolveRoute(provider: string): AcpResolvedAgent | undefined {
      const id = acpAgentIdFromRoute(provider)
      if (id === undefined) return undefined
      const config = activeAgents[id]
      if (config === undefined) return undefined
      // 运行时身份由消费方经 effectiveRuntimeOf(id, config) 解析
      // （runtime 字段优先、id 回退），不随解析结果复制一份
      return { id, config }
    },
  }
}
