/**
 * Wire contract for Antigravity native `/swarm` projection (members + shared board).
 * Zero-import leaf contract shared by Host, Remote, and Client layers.
 * Keep all fields typert-strict compatible (primitives, literal unions, null, readonly arrays).
 */

export type AcpSwarmMemberState = 'working' | 'waiting' | 'stopped' | 'killed'

export interface AcpSwarmMemberView {
  /** Roster name on the shared board (e.g. "coordinator", "opus", "audit-cad-ops"). */
  readonly name: string
  /** Antigravity conversation UUID for this member. */
  readonly conversationId: string
  /** Role declared in members.json. */
  readonly role: 'coordinator' | 'worker'
  /** Roster name of the member who added this worker, or null if added directly by coordinator / self. */
  readonly addedBy: string | null
  /** Applied or configured model name, or null if unknown. */
  readonly model: string | null
  /** Derived live state from members.json (killed / phase / wake_mode / desired_state). */
  readonly state: AcpSwarmMemberState
  /** Workspace mode (e.g. "inherit", "share", "branch"), or null. */
  readonly workspaceMode: string | null
  /** Last board sequence number read by this member. */
  readonly lastReadSeq: number
  /** Projected DSH child session ID for workers (or root DSH session ID for coordinator), or null if not yet projected. */
  readonly dshSessionId: string | null
  /** Parent DSH session ID for subagent sidebar navigation (for workers), or null. */
  readonly parentDshSessionId: string | null
}

export interface AcpSwarmBoardMessageView {
  /** Monotonic board sequence number. */
  readonly seq: number
  /** Sender roster name (e.g. "coordinator", "opus"). */
  readonly agent: string
  /** Board message body. */
  readonly text: string
  /** Optional ISO timestamp if present on the board entry, or null. */
  readonly timestamp: string | null
}

export interface AcpSwarmView {
  /** Swarm identifier (normally the coordinator AGY conversation UUID). */
  readonly swarmId: string
  /** Swarm title from members.json, or null when untitled. */
  readonly title: string | null
  /** ISO creation timestamp from swarm.json, or null. */
  readonly createdAt: string | null
  /** Ordered roster: coordinator first, then workers. */
  readonly members: readonly AcpSwarmMemberView[]
  /** Board messages in sequence order (bounded tail when very large). */
  readonly messages: readonly AcpSwarmBoardMessageView[]
  /** Total message count in board.jsonl. */
  readonly totalMessages: number
  /** Whether older messages were omitted from the head of `messages`. */
  readonly truncated: boolean
  /** Highest sequence number observed on the board (0 if empty). */
  readonly latestSeq: number
}

/** Live stream frame for a session's Antigravity swarm state. */
export type AcpSwarmFrame =
  | { readonly type: 'opened'; readonly snapshot: AcpSwarmView | null }
  | { readonly type: 'changed'; readonly snapshot: AcpSwarmView | null }
