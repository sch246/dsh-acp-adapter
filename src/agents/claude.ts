import { ACP_EXECUTABLE_OVERRIDE_ENV } from '../domain/session/executable-override-env.ts'

/** Explicit runtime binding enables Claude's draft notification extension. */
export const claudeCompatibility = {
  executableOverrideEnv: ACP_EXECUTABLE_OVERRIDE_ENV.claude,
  enableDraftSubagents: true,
} as const
