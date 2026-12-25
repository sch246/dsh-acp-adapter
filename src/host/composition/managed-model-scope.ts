import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { LlmError } from '@deepseek-ai/dsh-llm'
import type {} from '@deepseek-ai/dsh-agent-preset-registry'
import { isAcpAgentManagedModel } from '../../contract/model-selection.ts'

/** Current selection, session composition and main-conversation identity must all agree. */
export function permitsManagedModelScope(ctx: Context, agent: Agent, model: string): boolean {
  return isAcpAgentManagedModel(model) && permitsOrdinaryModelScope(ctx, agent)
}

export function permitsOrdinaryModelScope(ctx: Context, agent: Agent): boolean {
  if (agent.session.header.origin === 'subagent') return false
  const presets = ctx.get('agentPresets', false)
  const preset = presets?.presetForSession(agent.session)
  return (
    typeof preset === 'string' &&
    ['standard', 'cordis', 'ptc', 'minimal'].includes(preset) &&
    presets?.composedPreset(agent.ctx) === preset
  )
}

export function managedModelUnavailable(): LlmError {
  return LlmError.fromFailure({
    code: 'ACP_MODEL_SWITCH_UNAVAILABLE',
    message:
      'Confirm the model in the original Agent session. If this mode has no Agent model control, choose a named model in the model picker.',
  })
}
