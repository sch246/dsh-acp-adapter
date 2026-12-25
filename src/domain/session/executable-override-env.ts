import type { AcpAgentId } from '../../contract/agent-config.ts'

/**
 * Narrow pure-data executable override env keys per runtime.
 * Kept in a zero-dependency leaf so stable-shell launch fingerprinting does not
 * statically import `agents/*` runtime adapters.
 */
export const ACP_EXECUTABLE_OVERRIDE_ENV = {
  claude: 'CLAUDE_CODE_EXECUTABLE',
  antigravity: 'REFINED_AGY_ACP_BIN',
} as const

export function executableOverrideEnvFor(runtime: AcpAgentId | undefined): string | undefined {
  if (runtime === 'claude') return ACP_EXECUTABLE_OVERRIDE_ENV.claude
  if (runtime === 'antigravity') return ACP_EXECUTABLE_OVERRIDE_ENV.antigravity
  return undefined
}
