/// <reference types="node" />
/**
 * Antigravity (`agy`) native `/swarm` disk reader, member state derivation,
 * mention wake detection, and wire view projection (`AcpSwarmView`).
 *
 * Reads `<brainRoot>/<acpSessionId>/.system_generated/swarm/{swarm.json,members.json,board.jsonl}`
 * using lightweight `statSync` fingerprinting so non-swarm sessions incur near-zero overhead.
 */
import { existsSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'
import type {
  AcpSwarmBoardMessageView,
  AcpSwarmMemberState,
  AcpSwarmMemberView,
  AcpSwarmView,
} from '../../contract/swarm.ts'
import { resolveAgyBrainRoot } from '../../runtime/process/agy-transcript-path.ts'

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

/** Maximum trailing board messages returned in `AcpSwarmView.messages`. */
export const SWARM_BOARD_TAIL_LIMIT = 300

export interface SwarmFileFingerprint {
  readonly swarmDir: string
  readonly stamp: string
  readonly latestMtimeMs: number
}

export interface RawSwarmMember {
  readonly name: string
  readonly conversationId: string
  readonly role: 'coordinator' | 'worker'
  readonly addedBy: string | null
  readonly model: string | null
  readonly workspaceMode: string | null
  readonly phase: string
  readonly desiredState: string
  readonly wakeMode: string
  readonly killed: boolean
  readonly lastReadSeq: number
}

export interface ParsedSwarmDiskState {
  readonly swarmId: string
  readonly title: string | null
  readonly createdAt: string | null
  readonly members: readonly RawSwarmMember[]
  readonly messages: readonly AcpSwarmBoardMessageView[]
  readonly totalMessages: number
  readonly truncated: boolean
  readonly latestSeq: number
}

export interface SwarmMemberResolution {
  readonly dshSessionId: string | null
  readonly parentDshSessionId: string | null
  readonly liveWorking?: boolean | undefined
}

function isEnoent(error: unknown): boolean {
  return (
    typeof error === 'object' &&
    error !== null &&
    'code' in error &&
    (error as { code?: unknown }).code === 'ENOENT'
  )
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function trimOrNull(value: unknown): string | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : null
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** Resolve `<brainRoot>/<acpSessionId>/.system_generated/swarm` if `acpSessionId` is a valid UUID. */
export function resolveAgySwarmDir(acpSessionId: string, brainRoot?: string): string | undefined {
  if (typeof acpSessionId !== 'string' || !UUID_RE.test(acpSessionId)) return undefined
  const root = brainRoot ?? resolveAgyBrainRoot()
  return path.join(root, acpSessionId, '.system_generated', 'swarm')
}

function statOptional(filePath: string): { readonly ino: number; readonly size: number; readonly mtimeMs: number } | null {
  try {
    const st = statSync(filePath)
    return { ino: st.ino, size: st.size, mtimeMs: st.mtimeMs }
  } catch (error) {
    if (isEnoent(error)) return null
    return null
  }
}

/**
 * Lightweight stat-only check for swarm files.
 * Returns `null` immediately when neither `swarm.json` nor `members.json` exists.
 */
export function statSwarmFiles(swarmDir: string): SwarmFileFingerprint | null {
  const swarmStat = statOptional(path.join(swarmDir, 'swarm.json'))
  const membersStat = statOptional(path.join(swarmDir, 'members.json'))
  if (swarmStat === null && membersStat === null) return null
  const boardStat = statOptional(path.join(swarmDir, 'board.jsonl'))
  const fmt = (st: { readonly ino: number; readonly size: number; readonly mtimeMs: number } | null): string =>
    st === null ? '-' : `${st.ino}:${st.size}:${st.mtimeMs}`
  const latestMtimeMs = Math.max(swarmStat?.mtimeMs ?? 0, membersStat?.mtimeMs ?? 0, boardStat?.mtimeMs ?? 0)
  return {
    swarmDir,
    stamp: `${fmt(swarmStat)}|${fmt(membersStat)}|${fmt(boardStat)}`,
    latestMtimeMs,
  }
}

function readJsonFile(filePath: string, onWarn?: (message: string) => void): Record<string, unknown> | undefined {
  if (!existsSync(filePath)) return undefined
  try {
    const raw = readFileSync(filePath, 'utf8').trim()
    if (raw.length === 0) return undefined
    const parsed: unknown = JSON.parse(raw)
    return parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : undefined
  } catch (error) {
    if (!isEnoent(error)) {
      onWarn?.(`dsh-acp: failed to parse swarm JSON ${filePath}: ${errorMessage(error)}`)
    }
    return undefined
  }
}

function parseMembersFile(
  raw: Record<string, unknown> | undefined,
): { readonly title: string | null; readonly members: readonly RawSwarmMember[] } {
  if (raw === undefined) return { title: null, members: [] }
  const title = trimOrNull(raw.title)
  const rawMembers = raw.members
  if (rawMembers === null || typeof rawMembers !== 'object' || Array.isArray(rawMembers)) {
    return { title, members: [] }
  }
  const coordinators: RawSwarmMember[] = []
  const workers: RawSwarmMember[] = []
  for (const [rosterName, entry] of Object.entries(rawMembers as Record<string, unknown>)) {
    if (entry === null || typeof entry !== 'object' || Array.isArray(entry)) continue
    const info = entry as Record<string, unknown>
    const rawCid = trimOrNull(info.conversation_id)
    if (rawCid === null || !UUID_RE.test(rawCid)) continue
    const conversationId = rawCid.toLowerCase()
    const rawRole = trimOrNull(info.role)?.toLowerCase()
    const role: 'coordinator' | 'worker' =
      rawRole === 'coordinator' || (rawRole === undefined && rosterName === 'coordinator') ? 'coordinator' : 'worker'
    const rawAddedBy = trimOrNull(info.added_by)
    const addedBy =
      role === 'coordinator' || rawAddedBy === null || rawAddedBy === 'coordinator' || rawAddedBy === rosterName
        ? null
        : rawAddedBy
    const model = trimOrNull(info.applied_model) ?? trimOrNull(info.model) ?? trimOrNull(info.desired_model)
    const workspaceMode = trimOrNull(info.workspace_mode)
    const phase = (trimOrNull(info.phase) ?? '').toUpperCase()
    const desiredState = (trimOrNull(info.desired_state) ?? '').toUpperCase()
    const wakeMode = (trimOrNull(info.wake_mode) ?? '').toLowerCase()
    const killed = info.killed === true
    const rawLastRead = Number(info.last_read_seq)
    const lastReadSeq = Number.isFinite(rawLastRead) && rawLastRead >= 0 ? Math.trunc(rawLastRead) : 0
    const parsedMember: RawSwarmMember = {
      name: rosterName,
      conversationId,
      role,
      addedBy,
      model,
      workspaceMode,
      phase,
      desiredState,
      wakeMode,
      killed,
      lastReadSeq,
    }
    if (role === 'coordinator') coordinators.push(parsedMember)
    else workers.push(parsedMember)
  }
  return {
    title,
    members: [...coordinators, ...workers],
  }
}

function parseBoardFile(
  filePath: string,
  tailLimit = SWARM_BOARD_TAIL_LIMIT,
  onWarn?: (message: string) => void,
): {
  readonly messages: readonly AcpSwarmBoardMessageView[]
  readonly totalMessages: number
  readonly truncated: boolean
  readonly latestSeq: number
} {
  if (!existsSync(filePath)) {
    return { messages: [], totalMessages: 0, truncated: false, latestSeq: 0 }
  }
  let rawText: string
  try {
    rawText = readFileSync(filePath, 'utf8')
  } catch (error) {
    if (!isEnoent(error)) {
      onWarn?.(`dsh-acp: failed to read swarm board ${filePath}: ${errorMessage(error)}`)
    }
    return { messages: [], totalMessages: 0, truncated: false, latestSeq: 0 }
  }
  const lines = rawText.split(/\r?\n/)
  const tail: AcpSwarmBoardMessageView[] = []
  let totalMessages = 0
  let latestSeq = 0
  for (const rawLine of lines) {
    const line = rawLine.trim()
    if (line.length === 0) continue
    let obj: unknown
    try {
      obj = JSON.parse(line)
    } catch {
      // Ignore incomplete trailing line or malformed JSONL entry
      continue
    }
    if (obj === null || typeof obj !== 'object' || Array.isArray(obj)) continue
    const rec = obj as Record<string, unknown>
    totalMessages += 1
    const rawSeq = Number(rec.seq)
    const seq = Number.isFinite(rawSeq) && rawSeq >= 0 ? Math.trunc(rawSeq) : totalMessages
    if (seq > latestSeq) latestSeq = seq
    const agent = trimOrNull(rec.agent) ?? 'unknown'
    const text = typeof rec.text === 'string' ? rec.text : ''
    const timestamp = trimOrNull(rec.timestamp) ?? trimOrNull(rec.time) ?? trimOrNull(rec.created_at)
    tail.push({ seq, agent, text, timestamp })
    if (tail.length > tailLimit) {
      tail.shift()
    }
  }
  return {
    messages: tail,
    totalMessages,
    truncated: totalMessages > tail.length,
    latestSeq,
  }
}

/** Read and parse `swarm.json`, `members.json`, and `board.jsonl` from a swarm directory. */
export function readSwarmDiskState(
  swarmDir: string,
  fallbackSwarmId: string,
  onWarn?: (message: string) => void,
): ParsedSwarmDiskState | null {
  const swarmMeta = readJsonFile(path.join(swarmDir, 'swarm.json'), onWarn)
  const membersRaw = readJsonFile(path.join(swarmDir, 'members.json'), onWarn)
  if (swarmMeta === undefined && membersRaw === undefined) return null
  const swarmId = trimOrNull(swarmMeta?.swarm_id) ?? fallbackSwarmId
  const createdAt = trimOrNull(swarmMeta?.created_at)
  const { title, members } = parseMembersFile(membersRaw)
  const board = parseBoardFile(path.join(swarmDir, 'board.jsonl'), SWARM_BOARD_TAIL_LIMIT, onWarn)
  return {
    swarmId,
    title,
    createdAt,
    members,
    messages: board.messages,
    totalMessages: board.totalMessages,
    truncated: board.truncated,
    latestSeq: board.latestSeq,
  }
}

/**
 * Derive live `AcpSwarmMemberState` from `members.json` fields and live transcript state.
 *
 * Priority:
 * 1. `killed === true || phase === 'KILLED' || desired_state === 'KILLED'` → `'killed'`
 * 2. Active working: `wake_mode === 'working'` (when running) or live transcript open/woken → `'working'`
 * 3. `phase === 'RUNNING'` with idle wake mode (`mentions`, `anything`, etc.) → `'waiting'`
 * 4. Otherwise → `'stopped'`
 */
export function deriveSwarmMemberState(
  member: RawSwarmMember,
  opts?: { readonly liveWorking?: boolean | undefined },
): AcpSwarmMemberState {
  if (member.killed || member.phase === 'KILLED' || member.desiredState === 'KILLED') {
    return 'killed'
  }
  const isRunningPhase =
    member.phase === 'RUNNING' || (member.phase.length === 0 && member.desiredState === 'RUNNING')
  if (isRunningPhase) {
    if (member.wakeMode === 'working' || opts?.liveWorking === true) {
      return 'working'
    }
    return 'waiting'
  }
  if (opts?.liveWorking === true && member.phase !== 'STOPPED' && member.desiredState !== 'STOPPED') {
    return 'working'
  }
  return 'stopped'
}

/**
 * Order swarm workers topologically so parent workers (`added_by`) are registered
 * before any helpers they spawned. Cycles or unknown `added_by` references fall back safely.
 */
export function sortWorkersTopologically(workers: readonly RawSwarmMember[]): RawSwarmMember[] {
  const byName = new Map<string, RawSwarmMember>()
  for (const w of workers) byName.set(w.name, w)
  const ordered: RawSwarmMember[] = []
  const visited = new Set<string>()
  const visiting = new Set<string>()

  const visit = (member: RawSwarmMember): void => {
    if (visited.has(member.name) || visiting.has(member.name)) return
    visiting.add(member.name)
    if (member.addedBy !== null) {
      const parent = byName.get(member.addedBy)
      if (parent !== undefined && !visited.has(parent.name) && !visiting.has(parent.name)) {
        visit(parent)
      }
    }
    visiting.delete(member.name)
    visited.add(member.name)
    ordered.push(member)
  }

  for (const w of workers) visit(w)
  return ordered
}

/**
 * Identify non-killed worker roster names that should be woken by newly arrived board messages.
 * Matches `@<name>`, `@all`, or workers whose `wake_mode === 'anything'`.
 */
export function extractBoardWakeTargets(
  newMessages: readonly AcpSwarmBoardMessageView[],
  members: readonly RawSwarmMember[],
): Set<string> {
  const targets = new Set<string>()
  if (newMessages.length === 0) return targets
  const liveWorkers = members.filter(
    (m) => m.role === 'worker' && !m.killed && m.phase !== 'KILLED' && m.desiredState !== 'KILLED',
  )
  if (liveWorkers.length === 0) return targets
  const mentionAllRe = /(?:^|[^\w-])@all(?=$|[^\w-])/i
  const workerRegexes = liveWorkers.map((w) => ({
    member: w,
    re: new RegExp(`(?:^|[^\\w-])@${escapeRegExp(w.name)}(?=$|[^\\w-])`, 'i'),
  }))
  for (const msg of newMessages) {
    const mentionsAll = mentionAllRe.test(msg.text)
    for (const { member, re } of workerRegexes) {
      if (member.name === msg.agent) continue
      if (mentionsAll || member.wakeMode === 'anything' || re.test(msg.text)) {
        targets.add(member.name)
      }
    }
  }
  return targets
}

/** Project parsed disk state + live DSH child session bindings into the wire `AcpSwarmView`. */
export function buildAcpSwarmView(
  parsed: ParsedSwarmDiskState,
  resolveMember: (member: RawSwarmMember) => SwarmMemberResolution,
): AcpSwarmView {
  const members: AcpSwarmMemberView[] = parsed.members.map((member) => {
    const resolved = resolveMember(member)
    return {
      name: member.name,
      conversationId: member.conversationId,
      role: member.role,
      addedBy: member.addedBy,
      model: member.model,
      state: deriveSwarmMemberState(member, { liveWorking: resolved.liveWorking }),
      workspaceMode: member.workspaceMode,
      lastReadSeq: member.lastReadSeq,
      dshSessionId: resolved.dshSessionId,
      parentDshSessionId: resolved.parentDshSessionId,
    }
  })
  return {
    swarmId: parsed.swarmId,
    title: parsed.title,
    createdAt: parsed.createdAt,
    members,
    messages: parsed.messages,
    totalMessages: parsed.totalMessages,
    truncated: parsed.truncated,
    latestSeq: parsed.latestSeq,
  }
}
