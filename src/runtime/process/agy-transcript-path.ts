/// <reference types="node" />
/**
 * Shared Antigravity (`agy`) local transcript path helpers.
 *
 * Lives in `runtime/process/` so both runtime hooks (`session-runtime.ts`) and
 * host transcript observers (`host/subagent/*`) share one contract without an
 * upward `runtime -> host` dependency.
 */
import os from 'node:os'
import path from 'node:path'

const AGY_CONVERSATION_UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

export function resolveAgyBrainRoot(): string {
  const configured = process.env.AGY_BRAIN_ROOT?.trim()
  if (configured && path.isAbsolute(configured)) return configured
  return path.join(os.homedir(), '.gemini', 'antigravity-cli', 'brain')
}

export function resolveAgyTranscriptPath(
  conversationId: string,
  brainRoot = resolveAgyBrainRoot(),
): string | undefined {
  if (typeof conversationId !== 'string' || !AGY_CONVERSATION_UUID_RE.test(conversationId)) return undefined
  return path.join(brainRoot, conversationId, '.system_generated', 'logs', 'transcript.jsonl')
}

export function resolveAgyFullTranscriptPath(
  conversationId: string,
  brainRoot = resolveAgyBrainRoot(),
): string | undefined {
  if (typeof conversationId !== 'string' || !AGY_CONVERSATION_UUID_RE.test(conversationId)) return undefined
  return path.join(brainRoot, conversationId, '.system_generated', 'logs', 'transcript_full.jsonl')
}
