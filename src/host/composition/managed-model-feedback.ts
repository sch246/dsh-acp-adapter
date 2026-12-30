import type * as acp from '@agentclientprotocol/sdk'
import { LlmError } from '@deepseek-ai/dsh-llm'
import { SessionId } from '@deepseek-ai/dsh-session'
import { openCodeInlineModelFacts } from '../../agents/opencode.ts'
import { normalizeAcpConfigOptionKey } from '../../contract/config-options.ts'
import { acpModelSelection } from '../../contract/model-selection.ts'
import type { AcpContextUsageView } from '../../contract/remote.ts'
import type { AcpStubAgentConfig } from '../../domain/session/agent-config.ts'
import { acpLaunchFingerprint, acpLaunchFingerprintsCompatible } from '../../domain/session/launch-fingerprint.ts'
import type { AcpSessionNotification } from '../../protocol/v1/types.ts'
import { ACP_SNAPSHOT_FIELD_MAX } from '../../persistence/options-snapshot.ts'
import {
  acpCanonicalHash16,
  modeIntentBindingKey,
  type AcpBindingData,
  type AcpSidecar,
} from '../../persistence/sidecar.ts'

type Usage = Pick<AcpContextUsageView, 'used' | 'size' | 'cost'>

/** Observe only updates delivered to this prompt on the original ACP session.
 * A model change within a turn makes its attribution ambiguous. */
export class ManagedModelTurnObservation {
  private usage: Usage | undefined
  private readonly initialModel: string | undefined
  constructor(
    private model: string | undefined,
    private readonly sessionId: string | undefined,
  ) {
    this.initialModel = model
  }

  /**
   * Model id used to anchor a conservative atomic guard persisted together with
   * the binding head advance before final outcome settlement finishes.
   */
  provisionalModel(): string | undefined {
    return this.model ?? this.initialModel
  }

  observe(notification: AcpSessionNotification, model: string | undefined): void {
    if (notification.sessionId !== this.sessionId) return
    if (model !== this.model) this.model = undefined
    const update = notification.update
    if (
      update.sessionUpdate === 'usage_update' &&
      Number.isSafeInteger(update.used) &&
      update.used >= 0 &&
      Number.isSafeInteger(update.size) &&
      update.size > 0
    ) {
      const cost = update.cost
      this.usage = {
        used: update.used,
        size: update.size,
        cost:
          cost &&
          Number.isFinite(cost.amount) &&
          typeof cost.currency === 'string' &&
          cost.currency.length <= ACP_SNAPSHOT_FIELD_MAX
            ? { amount: cost.amount, currency: cost.currency }
            : null,
      }
    }
  }

  async commit(
    store: Pick<AcpSidecar, 'recordManagedModelTurn' | 'recordManagedModelInterruption'>,
    sessionId: string,
    binding: AcpBindingData,
    confirmedModel: string | undefined,
    outcome: 'completed' | 'cancelled' | 'failed' = 'completed',
  ): Promise<void> {
    if (binding.agentSessionId !== this.sessionId || binding.committedPromptOrdinal <= 0) return
    const key = acpCanonicalHash16(modeIntentBindingKey(binding))
    if (outcome === 'failed') {
      const model = this.model ?? this.initialModel ?? confirmedModel
      if (!model) return
      await store.recordManagedModelInterruption(
        SessionId(sessionId),
        key,
        model,
        binding.committedPromptOrdinal,
        'failed',
      )
      return
    }
    if (!this.model || this.model !== confirmedModel) {
      // Model attribution drifted mid-turn or disagreed at settlement. Persist an
      // explicit ambiguous marker at this ordinal so legacy fallback never mistakes
      // this settled turn for a pre-receipt binding, without falsely reporting a
      // delivery failure.
      const model = this.initialModel ?? confirmedModel
      if (!model) return
      await store.recordManagedModelInterruption(
        SessionId(sessionId),
        key,
        model,
        binding.committedPromptOrdinal,
        'ambiguous',
      )
      return
    }
    if (outcome === 'cancelled') {
      await store.recordManagedModelInterruption(
        SessionId(sessionId),
        key,
        this.model,
        binding.committedPromptOrdinal,
        outcome,
      )
      return
    }
    await store.recordManagedModelTurn(SessionId(sessionId), key, {
      model: this.model,
      ordinal: binding.committedPromptOrdinal,
      used: this.usage?.used ?? null,
      size: this.usage?.size ?? null,
      costAmount: this.usage?.cost?.amount ?? null,
      costCurrency: this.usage?.cost?.currency ?? null,
    })
  }

  async recordFailure(
    store: Pick<AcpSidecar, 'recordManagedModelInterruption'>,
    sessionId: string,
    binding: AcpBindingData,
  ): Promise<void> {
    const model = this.model ?? this.initialModel
    if (!model || binding.agentSessionId !== this.sessionId || binding.committedPromptOrdinal <= 0) return
    await store.recordManagedModelInterruption(
      SessionId(sessionId),
      acpCanonicalHash16(modeIntentBindingKey(binding)),
      model,
      binding.committedPromptOrdinal,
      'failed',
    )
  }
}

export async function clearManagedModelDeliveryFailure(
  store: Pick<AcpSidecar, 'clearManagedModelFailures'>,
  sessionId: string,
  binding: AcpBindingData,
): Promise<void> {
  await store.clearManagedModelFailures(
    SessionId(sessionId),
    acpCanonicalHash16(modeIntentBindingKey(binding)),
    binding.committedPromptOrdinal,
  )
}

function inlineModels(binding: AcpBindingData, profile: AcpStubAgentConfig | undefined, models: ReadonlySet<string>) {
  const raw = profile?.env.OPENCODE_CONFIG_CONTENT
  if (binding.agent.name !== 'OpenCode' || !raw || raw.length > 1_048_576) return undefined
  if (
    !profile ||
    !acpLaunchFingerprintsCompatible(
      binding.launchFingerprint,
      acpLaunchFingerprint({ profileId: binding.profileId, config: profile }),
    )
  )
    return undefined
  return openCodeInlineModelFacts(raw, models)
}

interface ManagedModelFeedback {
  readonly possiblyDelivered?: true
  readonly lastSuccessfulModel?: string
  readonly lastUsage?: Usage
  readonly capacityRisks?: readonly { readonly model: string; readonly lastUsed: number; readonly targetSize: number }[]
}

/** A fresh connection can report its default after the original session completed or confirmed cancellation. */
export async function lastConfirmedBindingModel(
  store: Pick<AcpSidecar, 'readManagedModelTurns' | 'hasUncertainDispatch'>,
  sessionId: string,
  binding: AcpBindingData,
  target: string,
): Promise<boolean> {
  const id = SessionId(sessionId)
  const turns = await store.readManagedModelTurns(id, acpCanonicalHash16(modeIntentBindingKey(binding)))
  const head = binding.committedPromptOrdinal
  const atHead = turns.filter((turn) => turn.ordinal === head || turn.cancelledOrdinal === head)
  return (
    head > 0 &&
    atHead.length === 1 &&
    atHead[0]?.model === target &&
    !turns.some(
      (turn) =>
        Math.max(turn.ordinal, turn.cancelledOrdinal ?? 0) > head ||
        (turn.failureOrdinal ?? 0) >= head ||
        (turn.rawFailureOrdinal ?? 0) >= head ||
        (turn.ambiguousOrdinal ?? 0) >= head,
    ) &&
    !(await store.hasUncertainDispatch(id))
  )
}

export type NamedBindingModelContinuationKind = 'receipt' | 'legacy' | 'none'

/**
 * Classify whether a named-model continuation on a cold-resumed connection whose
 * default differs from `target` is backed by:
 * - `'receipt'`: an exact `managed_model_turns` receipt at `binding.committedPromptOrdinal`
 * - `'legacy'`: durable sidecar corroboration (`option_snapshots` + latest settled
 *   `dispatch_ledger` row) for a pre-receipt binding with zero failures, zero
 *   ambiguous attributions, zero uncertain dispatches, and matching timestamps/fingerprint
 * - `'none'`: fail closed.
 */
export async function classifyNamedBindingModelContinuation(
  store: Pick<
    AcpSidecar,
    | 'readManagedModelTurns'
    | 'hasUncertainDispatch'
    | 'readOptionSnapshot'
    | 'readLatestDispatch'
    | 'readManagedModelIntent'
  >,
  sessionId: string,
  binding: AcpBindingData,
  target: string,
  expectedSnapshotFingerprint?: string,
): Promise<NamedBindingModelContinuationKind> {
  if (await lastConfirmedBindingModel(store, sessionId, binding, target)) return 'receipt'
  const head = binding.committedPromptOrdinal
  if (head <= 0) return 'none'
  const id = SessionId(sessionId)
  if (await store.hasUncertainDispatch(id)) return 'none'
  const bindingKey = modeIntentBindingKey(binding)
  const turns = await store.readManagedModelTurns(id, acpCanonicalHash16(bindingKey))
  // If any receipt, failure (even acknowledged), or ambiguous-attribution marker
  // exists at or past `head`, `lastConfirmedBindingModel` above is authoritative
  // and must fail closed.
  if (
    turns.some(
      (turn) =>
        turn.ordinal === head ||
        turn.cancelledOrdinal === head ||
        Math.max(turn.ordinal, turn.cancelledOrdinal ?? 0) > head ||
        (turn.failureOrdinal ?? 0) >= head ||
        (turn.rawFailureOrdinal ?? 0) >= head ||
        (turn.ambiguousOrdinal ?? 0) >= head,
    )
  )
    return 'none'
  const intent = await store.readManagedModelIntent(id)
  if (intent?.bindingKey === bindingKey && intent.confirmed && intent.target !== target) return 'none'
  const snapshot = await store.readOptionSnapshot(id)
  if (snapshot === undefined || snapshot.updatedAt < binding.establishedAt) return 'none'
  if (expectedSnapshotFingerprint !== undefined && snapshot.fingerprint !== expectedSnapshotFingerprint) return 'none'
  const snapshotModel = snapshot.options.find(
    (option) => normalizeAcpConfigOptionKey(option.category ?? '') === 'model',
  )?.value
  if (snapshotModel !== target) return 'none'
  const latestDispatch = await store.readLatestDispatch(id)
  if (
    latestDispatch === undefined ||
    latestDispatch.state !== 'settled' ||
    latestDispatch.provider !== binding.provider ||
    latestDispatch.provenanceCorrupt === true
  )
    return 'none'
  const dispatchSelection = acpModelSelection(latestDispatch.model)
  if (dispatchSelection.kind !== 'declared-model' || dispatchSelection.value !== target) return 'none'
  if (
    latestDispatch.provenance?.confirmedAgentModel !== undefined &&
    latestDispatch.provenance.confirmedAgentModel !== target
  )
    return 'none'
  const dispatchTime = latestDispatch.settledAt ?? latestDispatch.createdAt
  if (dispatchTime < binding.establishedAt) return 'none'
  return 'legacy'
}

export async function canContinueNamedBindingModel(
  store: Pick<
    AcpSidecar,
    | 'readManagedModelTurns'
    | 'hasUncertainDispatch'
    | 'readOptionSnapshot'
    | 'readLatestDispatch'
    | 'readManagedModelIntent'
  >,
  sessionId: string,
  binding: AcpBindingData,
  target: string,
  expectedSnapshotFingerprint?: string,
): Promise<boolean> {
  return (await classifyNamedBindingModelContinuation(store, sessionId, binding, target, expectedSnapshotFingerprint)) !== 'none'
}

/**
 * Promote a verified legacy binding continuation into a durable `managed_model_turns`
 * receipt at `binding.committedPromptOrdinal` before a new dispatch clears the prior
 * `dispatch_ledger` row. Uses `cancelled_ordinal` so continuation survives a
 * pre-dispatch abort without fabricating `lastSuccessfulModel` or context usage.
 */
export async function promoteLegacyBindingModelConfirmation(
  store: Pick<AcpSidecar, 'recordManagedModelInterruption'>,
  sessionId: string,
  binding: AcpBindingData,
  target: string,
): Promise<void> {
  if (binding.committedPromptOrdinal <= 0) return
  await store.recordManagedModelInterruption(
    SessionId(sessionId),
    acpCanonicalHash16(modeIntentBindingKey(binding)),
    target,
    binding.committedPromptOrdinal,
    'cancelled',
  )
}

export async function readManagedModelFeedback(
  store: Pick<AcpSidecar, 'readManagedModelTurns'>,
  sessionId: string,
  binding: AcpBindingData,
  profile?: AcpStubAgentConfig,
  advertisedModelIds?: ReadonlySet<string>,
): Promise<ManagedModelFeedback> {
  const turns = await store.readManagedModelTurns(
    SessionId(sessionId),
    acpCanonicalHash16(modeIntentBindingKey(binding)),
  )
  const last = turns[0]
  const delivery = turns.some((turn) => (turn.failureOrdinal ?? 0) > (last?.ordinal ?? 0))
    ? { possiblyDelivered: true as const }
    : {}
  if (!last || last.ordinal === 0) return delivery
  const lastSuccessfulModel = last.model
  if (last.used === null || last.size === null) return { ...delivery, lastSuccessfulModel }
  const lastUsage = {
    used: last.used,
    size: last.size,
    cost:
      last.costAmount != null && last.costCurrency != null
        ? { amount: last.costAmount, currency: last.costCurrency }
        : null,
  }
  const choices = advertisedModelIds ?? new Set(turns.map((turn) => turn.model))
  const capacities = new Map<string, number>()
  const declared = inlineModels(binding, profile, choices)
  // Corroborate a local declaration against the current Agent's observed
  // window before using it to advise on an untried model in this profile.
  if (declared?.get(lastSuccessfulModel)?.context === last.size) {
    for (const [model, info] of declared) if (info.context !== undefined) capacities.set(model, info.context)
  }
  for (const turn of turns) if (turn.size !== null && choices.has(turn.model)) capacities.set(turn.model, turn.size)
  const capacityRisks = Array.from(capacities, ([model, targetSize]) => ({
    model,
    targetSize,
    lastUsed: lastUsage.used,
  })).filter(({ model, targetSize }) => model !== lastSuccessfulModel && targetSize < lastUsage.used)
  return { ...delivery, lastSuccessfulModel, lastUsage, ...(capacityRisks.length ? { capacityRisks } : {}) }
}

/** Raw occupancy can still belong to A after B has been confirmed. */
export function matchedManagedContextUsage(
  latest: AcpContextUsageView | null,
  confirmed: string | null | undefined,
  feedback: ManagedModelFeedback,
): AcpContextUsageView | null {
  if (!latest || !feedback.lastUsage || confirmed !== feedback.lastSuccessfulModel) return null
  return feedback.lastUsage.used === latest.used && feedback.lastUsage.size === latest.size
    ? { ...latest, cost: feedback.lastUsage.cost }
    : null
}

/** Check the actual image payload on the confirmed dispatch connection. */
export function assertManagedModelImageInput(
  binding: AcpBindingData,
  profile: AcpStubAgentConfig,
  model: string,
  agentSupportsImage: boolean | undefined,
  prompt: readonly acp.ContentBlock[],
): void {
  if (!prompt.some((block) => block.type === 'image')) return
  if (
    agentSupportsImage !== true ||
    inlineModels(binding, profile, new Set([model]))?.get(model)?.imageInput === false
  ) {
    throw LlmError.fromFailure({
      code: 'MODEL_DOES_NOT_SUPPORT_IMAGES',
      message: 'The selected Agent model cannot receive the attached image.',
    })
  }
}
