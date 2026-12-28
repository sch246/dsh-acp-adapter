/** Immutable Agent differences. Shared connection, lifecycle and permission
 * owners consume these narrow facts; these modules never own a second client. */
import type { AcpAgentId, AcpStubAgentConfig } from '../contract/agent-config.ts'
import { antigravityCompatibility, isAntigravityPeer } from './antigravity.ts'
import { claudeCompatibility } from './claude.ts'
import { isCodeBuddyPeer, codebuddySessionOptions } from './codebuddy.ts'
import { isAnonymousCodeBuddyLaunch } from '../contract/codebuddy-profile.ts'
import { codexModelProbeOptions } from './codex.ts'
import { devinModelProbeOptions, devinToolDiscoveryInstructions } from './devin.ts'
import { qwenHasModelSpecificConfiguration } from './qwen.ts'

export { isOpenCodeQuestion } from './opencode.ts'
export { executableOverrideEnvFor } from '../domain/session/executable-override-env.ts'

export function toolDiscoveryInstructions(runtime: string | undefined): string {
  return runtime === 'devin'
    ? devinToolDiscoveryInstructions
    : 'Use your MCP client’s supported discovery operations for this server to obtain the tool definitions you need. A truncated or partial catalog is not evidence that a tool is unavailable; retrieve the missing definitions before calling it.'
}

export function modelProbeOptions(
  runtime: AcpAgentId | undefined,
  profile?: Pick<AcpStubAgentConfig, 'command' | 'args' | 'runtime'>,
): {
  probeModelConfigOptions: boolean | 'if-anonymous'
  probeModelConfigConcurrency: number
} {
  if (runtime === 'devin') return devinModelProbeOptions
  if (runtime === 'codex') return codexModelProbeOptions
  if ((runtime === undefined || runtime === 'codebuddy') && isAnonymousCodeBuddyLaunch(profile))
    return { probeModelConfigOptions: 'if-anonymous', probeModelConfigConcurrency: 1 }
  return {
    probeModelConfigOptions: runtime === 'antigravity' && antigravityCompatibility.probeModelConfigOptions,
    probeModelConfigConcurrency: 1,
  }
}

/** These are observed protocol identities, not catalog names or profile ids. */
export function hasModelSpecificConfiguration(agentName: string | undefined): boolean {
  return isCodeBuddyPeer(agentName) || qwenHasModelSpecificConfiguration(agentName) || isAntigravityPeer(agentName)
}

type SwitchableAgentKind = 'codebuddy' | 'opencode' | 'antigravity'

function switchableAgentKind(
  agentName: string | undefined,
  profile?: Pick<AcpStubAgentConfig, 'command' | 'args' | 'runtime'>,
): SwitchableAgentKind | undefined {
  if (agentName === undefined) return isAnonymousCodeBuddyLaunch(profile) ? 'codebuddy' : undefined
  if (isCodeBuddyPeer(agentName)) return 'codebuddy'
  if (agentName === 'OpenCode') return 'opencode'
  if (isAntigravityPeer(agentName)) return 'antigravity'
  return undefined
}

/** Peers verified to report their selected model on both session creation and restoration. */
export function supportsAgentManagedModels(
  agentName: string | undefined,
  profile?: Pick<AcpStubAgentConfig, 'command' | 'args' | 'runtime'>,
): boolean {
  return switchableAgentKind(agentName, profile) !== undefined
}

/** An anonymous CodeBuddy handshake can become named across versions; it cannot become another peer kind. */
export function sameSwitchableAgent(
  saved: string | undefined,
  live: string | undefined,
  profile: Pick<AcpStubAgentConfig, 'command' | 'args' | 'runtime'>,
): boolean {
  const savedKind = switchableAgentKind(saved, profile)
  return savedKind !== undefined && savedKind === switchableAgentKind(live, profile)
}

export function sessionCompatibilityOptions(
  runtime: AcpAgentId | undefined,
  profile?: Pick<AcpStubAgentConfig, 'command' | 'args' | 'runtime'>,
) {
  return {
    enableClaudeDraftSubagents: runtime === 'claude' && claudeCompatibility.enableDraftSubagents,
    ...codebuddySessionOptions(runtime, profile),
  }
}
