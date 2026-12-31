import { randomUUID } from 'node:crypto'
import type { DatabaseSync } from 'node:sqlite'

export type AcpCheckpointStrategy = 'every-turn-persistent' | 'windowed' | 'disabled'

export interface AcpCheckpointPolicy {
  readonly strategy: AcpCheckpointStrategy
  readonly maxPerSession: number
  readonly recentDenseCount: number
  readonly ttlMs: number | null
}

export interface AcpCheckpointPolicyPatch {
  readonly strategy?: AcpCheckpointStrategy
  readonly maxPerSession?: number
  readonly recentDenseCount?: number
  readonly ttlMs?: number | null
}

export const DEFAULT_ACP_CHECKPOINT_POLICY: AcpCheckpointPolicy = {
  strategy: 'every-turn-persistent',
  maxPerSession: 16,
  recentDenseCount: 6,
  ttlMs: null,
}

export interface AcpCheckpointStoredRecord {
  readonly checkpointId: string
  readonly dshSessionId: string
  readonly checkpointAcpSessionId: string
  readonly sourceAcpSessionId: string
  readonly bindingPayload: string
  readonly anchorPlacementId: string | null
  readonly turnOrdinal: number
  readonly assistantMessageId: string | null
  readonly provider: string
  readonly profileId: string
  readonly createdAt: number
}

export interface AcpBranchBindingStoredRecord {
  readonly dshSessionId: string
  readonly tipPlacementId: string
  readonly acpSessionId: string
  readonly bindingPayload: string
  readonly updatedAt: number
}

export interface AcpSettledTurnStoredRecord {
  readonly dshSessionId: string
  readonly acpSessionId: string
  readonly bindingPayload: string
  readonly turnOrdinal: number
  readonly checkpointId: string | null
  readonly assistantMessageId: string | null
  readonly updatedAt: number
}

const STRICT_UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

export function isStrictAgyUuid(value: string): boolean {
  return STRICT_UUID_RE.test(value)
}

export const acpCheckpointSchema = `
CREATE TABLE IF NOT EXISTS acp_checkpoint_policy (
  singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
  strategy TEXT NOT NULL,
  max_per_session INTEGER NOT NULL,
  recent_dense_count INTEGER NOT NULL,
  ttl_ms INTEGER,
  updated_at INTEGER NOT NULL
) STRICT;
CREATE TABLE IF NOT EXISTS acp_checkpoints (
  checkpoint_id TEXT PRIMARY KEY,
  dsh_session_id TEXT NOT NULL,
  acp_session_id TEXT NOT NULL,
  source_acp_session_id TEXT NOT NULL,
  binding_payload TEXT NOT NULL,
  anchor_placement_id TEXT,
  turn_ordinal INTEGER NOT NULL,
  assistant_message_id TEXT,
  profile_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  created_at INTEGER NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS acp_checkpoints_session_created
  ON acp_checkpoints(dsh_session_id, created_at ASC);
CREATE INDEX IF NOT EXISTS acp_checkpoints_session_anchor
  ON acp_checkpoints(dsh_session_id, anchor_placement_id);
CREATE TABLE IF NOT EXISTS acp_branch_bindings (
  dsh_session_id TEXT NOT NULL,
  tip_placement_id TEXT NOT NULL,
  acp_session_id TEXT NOT NULL,
  binding_payload TEXT NOT NULL,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (dsh_session_id, tip_placement_id)
) STRICT;
CREATE INDEX IF NOT EXISTS acp_branch_bindings_session_acp
  ON acp_branch_bindings(dsh_session_id, acp_session_id);
CREATE TABLE IF NOT EXISTS acp_settled_turns (
  dsh_session_id TEXT PRIMARY KEY,
  acp_session_id TEXT NOT NULL,
  binding_payload TEXT NOT NULL,
  turn_ordinal INTEGER NOT NULL,
  checkpoint_id TEXT,
  assistant_message_id TEXT,
  updated_at INTEGER NOT NULL
) STRICT;
`

function normalizeStrategy(value: unknown): AcpCheckpointStrategy | undefined {
  if (value === 'every-turn-persistent' || value === 'windowed' || value === 'disabled') return value
  return undefined
}

export function normalizeCheckpointPolicy(
  base: AcpCheckpointPolicy,
  patch?: AcpCheckpointPolicyPatch,
): AcpCheckpointPolicy {
  if (patch === undefined) return base
  const strategy = patch.strategy !== undefined ? (normalizeStrategy(patch.strategy) ?? base.strategy) : base.strategy
  const rawMax = patch.maxPerSession ?? base.maxPerSession
  const maxPerSession =
    typeof rawMax === 'number' && Number.isFinite(rawMax) ? Math.max(1, Math.min(512, Math.trunc(rawMax))) : base.maxPerSession
  const rawDense = patch.recentDenseCount ?? base.recentDenseCount
  const recentDenseCount =
    typeof rawDense === 'number' && Number.isFinite(rawDense)
      ? Math.max(0, Math.min(maxPerSession, Math.trunc(rawDense)))
      : Math.min(maxPerSession, base.recentDenseCount)
  let ttlMs: number | null = base.ttlMs
  if (patch.ttlMs !== undefined) {
    if (patch.ttlMs === null || (typeof patch.ttlMs === 'number' && patch.ttlMs <= 0)) {
      ttlMs = null
    } else if (typeof patch.ttlMs === 'number' && Number.isFinite(patch.ttlMs)) {
      ttlMs = Math.max(1_000, Math.trunc(patch.ttlMs))
    }
  }
  return {
    strategy,
    maxPerSession,
    recentDenseCount,
    ttlMs,
  }
}

interface RawCheckpointRow {
  checkpoint_id: string
  dsh_session_id: string
  acp_session_id: string
  source_acp_session_id: string
  binding_payload: string
  anchor_placement_id: string | null
  turn_ordinal: number
  assistant_message_id: string | null
  profile_id: string
  provider: string
  created_at: number
}

function sameBindingContinuity(leftPayload: string, rightPayload: string): boolean {
  try {
    const left = JSON.parse(leftPayload) as {
      readonly agentSessionId?: unknown
      readonly generation?: unknown
      readonly bindingEpoch?: unknown
    }
    const right = JSON.parse(rightPayload) as {
      readonly agentSessionId?: unknown
      readonly generation?: unknown
      readonly bindingEpoch?: unknown
    }
    if (
      typeof left.agentSessionId !== 'string' ||
      left.agentSessionId.length === 0 ||
      left.agentSessionId !== right.agentSessionId
    ) {
      return false
    }
    const leftGen = typeof left.generation === 'number' ? left.generation : 1
    const rightGen = typeof right.generation === 'number' ? right.generation : 1
    const leftEpoch = typeof left.bindingEpoch === 'number' ? left.bindingEpoch : leftGen
    const rightEpoch = typeof right.bindingEpoch === 'number' ? right.bindingEpoch : rightGen
    return leftGen === rightGen && leftEpoch === rightEpoch
  } catch {
    return false
  }
}

function mapCheckpointRow(row: RawCheckpointRow): AcpCheckpointStoredRecord {
  return {
    checkpointId: row.checkpoint_id,
    dshSessionId: row.dsh_session_id,
    checkpointAcpSessionId: row.acp_session_id,
    sourceAcpSessionId: row.source_acp_session_id,
    bindingPayload: row.binding_payload,
    anchorPlacementId: row.anchor_placement_id,
    turnOrdinal: row.turn_ordinal,
    assistantMessageId: row.assistant_message_id,
    profileId: row.profile_id,
    provider: row.provider,
    createdAt: row.created_at,
  }
}

/**
 * Durable SQLite store for ACP turn checkpoints, checkpoint retention policy,
 * and ContextOS intra-session branch tip bindings.
 */
export class AcpCheckpointStore {
  private readonly pendingAnchors = new Map<
    string,
    { readonly placementId: string; readonly assistantMessageId?: string; readonly turnOrdinal?: number }
  >()

  constructor(
    private readonly openWrite: () => DatabaseSync,
    private readonly openRead: () => DatabaseSync | undefined,
    private readonly now: () => number = () => Date.now(),
  ) {}

  readPolicy(): AcpCheckpointPolicy {
    const db = this.openRead()
    if (db === undefined) return DEFAULT_ACP_CHECKPOINT_POLICY
    const row = db
      .prepare(
        `SELECT strategy, max_per_session, recent_dense_count, ttl_ms
         FROM acp_checkpoint_policy WHERE singleton = 1`,
      )
      .get() as
      | {
          strategy: string
          max_per_session: number
          recent_dense_count: number
          ttl_ms: number | null
        }
      | undefined
    if (row === undefined) return DEFAULT_ACP_CHECKPOINT_POLICY
    return normalizeCheckpointPolicy(DEFAULT_ACP_CHECKPOINT_POLICY, {
      strategy: normalizeStrategy(row.strategy) ?? DEFAULT_ACP_CHECKPOINT_POLICY.strategy,
      maxPerSession: row.max_per_session,
      recentDenseCount: row.recent_dense_count,
      ttlMs: row.ttl_ms,
    })
  }

  writePolicy(patch: AcpCheckpointPolicyPatch): AcpCheckpointPolicy {
    const current = this.readPolicy()
    const next = normalizeCheckpointPolicy(current, patch)
    const db = this.openWrite()
    db.prepare(
      `INSERT INTO acp_checkpoint_policy (singleton, strategy, max_per_session, recent_dense_count, ttl_ms, updated_at)
       VALUES (1, ?, ?, ?, ?, ?)
       ON CONFLICT(singleton) DO UPDATE SET
         strategy = excluded.strategy,
         max_per_session = excluded.max_per_session,
         recent_dense_count = excluded.recent_dense_count,
         ttl_ms = excluded.ttl_ms,
         updated_at = excluded.updated_at`,
    ).run(next.strategy, next.maxPerSession, next.recentDenseCount, next.ttlMs, this.now())
    return next
  }

  listCheckpoints(dshSessionId: string): AcpCheckpointStoredRecord[] {
    const db = this.openRead()
    if (db === undefined) return []
    const rows = db
      .prepare(
        `SELECT checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
                anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
         FROM acp_checkpoints
         WHERE dsh_session_id = ?
         ORDER BY created_at ASC, rowid ASC`,
      )
      .all(dshSessionId) as unknown as RawCheckpointRow[]
    return rows.map(mapCheckpointRow)
  }

  getCheckpointById(dshSessionId: string, checkpointId: string): AcpCheckpointStoredRecord | undefined {
    const db = this.openRead()
    if (db === undefined) return undefined
    const row = db
      .prepare(
        `SELECT checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
                anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
         FROM acp_checkpoints
         WHERE dsh_session_id = ? AND checkpoint_id = ?`,
      )
      .get(dshSessionId, checkpointId) as RawCheckpointRow | undefined
    return row === undefined ? undefined : mapCheckpointRow(row)
  }

  getCheckpointByAnchor(dshSessionId: string, anchorPlacementId: string): AcpCheckpointStoredRecord | undefined {
    const db = this.openRead()
    if (db === undefined) return undefined
    const row = db
      .prepare(
        `SELECT checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
                anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
         FROM acp_checkpoints
         WHERE dsh_session_id = ? AND anchor_placement_id = ?
         ORDER BY created_at DESC, rowid DESC
         LIMIT 1`,
      )
      .get(dshSessionId, anchorPlacementId) as RawCheckpointRow | undefined
    return row === undefined ? undefined : mapCheckpointRow(row)
  }

  listBranchBindings(dshSessionId: string): AcpBranchBindingStoredRecord[] {
    const db = this.openRead()
    if (db === undefined) return []
    const rows = db
      .prepare(
        `SELECT dsh_session_id, tip_placement_id, acp_session_id, binding_payload, updated_at
         FROM acp_branch_bindings
         WHERE dsh_session_id = ?
         ORDER BY updated_at ASC`,
      )
      .all(dshSessionId) as unknown as Array<{
      dsh_session_id: string
      tip_placement_id: string
      acp_session_id: string
      binding_payload: string
      updated_at: number
    }>
    return rows.map((row) => ({
      dshSessionId: row.dsh_session_id,
      tipPlacementId: row.tip_placement_id,
      acpSessionId: row.acp_session_id,
      bindingPayload: row.binding_payload,
      updatedAt: row.updated_at,
    }))
  }

  getBranchBinding(dshSessionId: string, tipPlacementId: string): AcpBranchBindingStoredRecord | undefined {
    const db = this.openRead()
    if (db === undefined) return undefined
    const row = db
      .prepare(
        `SELECT dsh_session_id, tip_placement_id, acp_session_id, binding_payload, updated_at
         FROM acp_branch_bindings
         WHERE dsh_session_id = ? AND tip_placement_id = ?`,
      )
      .get(dshSessionId, tipPlacementId) as
      | {
          dsh_session_id: string
          tip_placement_id: string
          acp_session_id: string
          binding_payload: string
          updated_at: number
        }
      | undefined
    if (row === undefined) return undefined
    return {
      dshSessionId: row.dsh_session_id,
      tipPlacementId: row.tip_placement_id,
      acpSessionId: row.acp_session_id,
      bindingPayload: row.binding_payload,
      updatedAt: row.updated_at,
    }
  }

  /**
   * Bind a branch tip placement to a live ACP session ID.
   * Ensures a single live working `acpSessionId` only points to its newest tip placement,
   * preventing an advanced working session from masquerading as an older interior placement.
   */
  upsertBranchBinding(input: {
    readonly dshSessionId: string
    readonly tipPlacementId: string
    readonly acpSessionId: string
    readonly bindingPayload: string
  }): AcpBranchBindingStoredRecord {
    const db = this.openWrite()
    const updatedAt = this.now()
    db.exec('BEGIN IMMEDIATE')
    try {
      db.prepare(
        `DELETE FROM acp_branch_bindings
         WHERE dsh_session_id = ? AND acp_session_id = ? AND tip_placement_id != ?`,
      ).run(input.dshSessionId, input.acpSessionId, input.tipPlacementId)
      db.prepare(
        `INSERT INTO acp_branch_bindings (dsh_session_id, tip_placement_id, acp_session_id, binding_payload, updated_at)
         VALUES (?, ?, ?, ?, ?)
         ON CONFLICT(dsh_session_id, tip_placement_id) DO UPDATE SET
           acp_session_id = excluded.acp_session_id,
           binding_payload = excluded.binding_payload,
           updated_at = excluded.updated_at`,
      ).run(input.dshSessionId, input.tipPlacementId, input.acpSessionId, input.bindingPayload, updatedAt)
      db.exec('COMMIT')
    } catch (error) {
      try {
        db.exec('ROLLBACK')
      } catch {
        /* ignore rollback failure */
      }
      throw error
    }
    return {
      dshSessionId: input.dshSessionId,
      tipPlacementId: input.tipPlacementId,
      acpSessionId: input.acpSessionId,
      bindingPayload: input.bindingPayload,
      updatedAt,
    }
  }

  /**
   * Record a cleanly settled turn (and optional newly created immutable checkpoint)
   * at turn settlement time, applying `windowed` retention pruning when configured.
   */
  recordSettledTurnAndCheckpoint(input: {
    readonly dshSessionId: string
    readonly liveAcpSessionId: string
    readonly bindingPayload: string
    readonly turnOrdinal: number
    readonly provider: string
    readonly profileId: string
    readonly assistantMessageId?: string | null
    readonly checkpointAcpSessionId?: string
    readonly supersedePreviousUnconsumed?: boolean
  }): {
    readonly checkpoint?: AcpCheckpointStoredRecord
    readonly reclaimableSessionIds: readonly string[]
  } {
    const db = this.openWrite()
    const now = this.now()
    const policy = this.readPolicy()
    const pending = this.pendingAnchors.get(input.dshSessionId)
    if (pending !== undefined) this.pendingAnchors.delete(input.dshSessionId)

    let created: AcpCheckpointStoredRecord | undefined
    let supersededOrdinal: number | undefined
    const evictedCandidates: string[] = []

    db.exec('BEGIN IMMEDIATE')
    try {
      if (input.checkpointAcpSessionId !== undefined && input.checkpointAcpSessionId.trim().length > 0) {
        if (input.supersedePreviousUnconsumed === true) {
          const prevSettled = db
            .prepare(
              `SELECT acp_session_id, binding_payload, checkpoint_id
               FROM acp_settled_turns WHERE dsh_session_id = ?`,
            )
            .get(input.dshSessionId) as
            | {
                acp_session_id: string
                binding_payload: string
                checkpoint_id: string | null
              }
            | undefined
          if (
            prevSettled?.checkpoint_id &&
            prevSettled.acp_session_id === input.liveAcpSessionId &&
            sameBindingContinuity(prevSettled.binding_payload, input.bindingPayload)
          ) {
            const prevCkpt = db
              .prepare(
                `SELECT checkpoint_id, acp_session_id, source_acp_session_id, anchor_placement_id, turn_ordinal
                 FROM acp_checkpoints
                 WHERE dsh_session_id = ? AND checkpoint_id = ?`,
              )
              .get(input.dshSessionId, prevSettled.checkpoint_id) as
              | {
                  checkpoint_id: string
                  acp_session_id: string
                  source_acp_session_id: string
                  anchor_placement_id: string | null
                  turn_ordinal: number
                }
              | undefined
            const sharedWithOtherBranchTip =
              prevCkpt?.anchor_placement_id !== undefined && prevCkpt.anchor_placement_id !== null
                ? db
                    .prepare(
                      `SELECT 1 FROM acp_branch_bindings
                       WHERE dsh_session_id = ? AND tip_placement_id = ? AND acp_session_id != ?`,
                    )
                    .get(input.dshSessionId, prevCkpt.anchor_placement_id, input.liveAcpSessionId) !== undefined
                : false
            if (
              prevCkpt !== undefined &&
              prevCkpt.source_acp_session_id === input.liveAcpSessionId &&
              !sharedWithOtherBranchTip
            ) {
              db.prepare(`DELETE FROM acp_checkpoints WHERE checkpoint_id = ?`).run(prevCkpt.checkpoint_id)
              evictedCandidates.push(prevCkpt.acp_session_id)
              supersededOrdinal = prevCkpt.turn_ordinal
            }
          }
        }

        const checkpointId = `ckpt_${randomUUID()}`
        const anchorPlacementId = pending?.placementId ?? null
        const assistantMessageId = pending?.assistantMessageId ?? input.assistantMessageId ?? null
        const turnOrdinal = pending?.turnOrdinal ?? supersededOrdinal ?? input.turnOrdinal
        db.prepare(
          `INSERT INTO acp_checkpoints (
             checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
             anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        ).run(
          checkpointId,
          input.dshSessionId,
          input.checkpointAcpSessionId,
          input.liveAcpSessionId,
          input.bindingPayload,
          anchorPlacementId,
          turnOrdinal,
          assistantMessageId,
          input.profileId,
          input.provider,
          now,
        )
        created = {
          checkpointId,
          dshSessionId: input.dshSessionId,
          checkpointAcpSessionId: input.checkpointAcpSessionId,
          sourceAcpSessionId: input.liveAcpSessionId,
          bindingPayload: input.bindingPayload,
          anchorPlacementId,
          turnOrdinal,
          assistantMessageId,
          profileId: input.profileId,
          provider: input.provider,
          createdAt: now,
        }

        if (policy.strategy === 'windowed') {
          evictedCandidates.push(...this.pruneWindowedInTx(db, input.dshSessionId, policy, checkpointId, now))
        }
      }

      const settledTurnOrdinal = created?.turnOrdinal ?? pending?.turnOrdinal ?? input.turnOrdinal
      db.prepare(
        `INSERT INTO acp_settled_turns (
           dsh_session_id, acp_session_id, binding_payload, turn_ordinal, checkpoint_id, assistant_message_id, updated_at
         ) VALUES (?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(dsh_session_id) DO UPDATE SET
           acp_session_id = excluded.acp_session_id,
           binding_payload = excluded.binding_payload,
           turn_ordinal = excluded.turn_ordinal,
           checkpoint_id = excluded.checkpoint_id,
           assistant_message_id = excluded.assistant_message_id,
           updated_at = excluded.updated_at`,
      ).run(
        input.dshSessionId,
        input.liveAcpSessionId,
        input.bindingPayload,
        settledTurnOrdinal,
        created?.checkpointId ?? null,
        pending?.assistantMessageId ?? input.assistantMessageId ?? null,
        now,
      )

      if (pending !== undefined) {
        db.prepare(
          `DELETE FROM acp_branch_bindings
           WHERE dsh_session_id = ? AND acp_session_id = ? AND tip_placement_id != ?`,
        ).run(input.dshSessionId, input.liveAcpSessionId, pending.placementId)
        db.prepare(
          `INSERT INTO acp_branch_bindings (dsh_session_id, tip_placement_id, acp_session_id, binding_payload, updated_at)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(dsh_session_id, tip_placement_id) DO UPDATE SET
             acp_session_id = excluded.acp_session_id,
             binding_payload = excluded.binding_payload,
             updated_at = excluded.updated_at`,
        ).run(input.dshSessionId, pending.placementId, input.liveAcpSessionId, input.bindingPayload, now)
      }

      db.exec('COMMIT')
    } catch (error) {
      try {
        db.exec('ROLLBACK')
      } catch {
        /* ignore rollback failure */
      }
      throw error
    }

    const reclaimableSessionIds = this.filterReclaimableUuids(evictedCandidates)
    return {
      ...(created === undefined ? {} : { checkpoint: created }),
      reclaimableSessionIds,
    }
  }

  /**
   * Anchor a ContextOS assistant/turn placement to the settled turn's live branch tip
   * and (when available) its immutable checkpoint.
   */
  anchorTurnPlacement(input: {
    readonly sessionId: string
    readonly placementId: string
    readonly assistantMessageId?: string
    readonly turnOrdinal?: number
    readonly previousTipPlacementId?: string | null
    readonly fallbackLatestBinding?: { readonly acpSessionId: string; readonly bindingPayload: string; readonly turnOrdinal: number }
  }): {
    readonly checkpoint?: AcpCheckpointStoredRecord
    readonly boundTip: boolean
  } {
    const db = this.openWrite()
    const now = this.now()
    let anchoredCheckpoint: AcpCheckpointStoredRecord | undefined
    let boundTip = false

    db.exec('BEGIN IMMEDIATE')
    try {
      const settled = db
        .prepare(
          `SELECT dsh_session_id, acp_session_id, binding_payload, turn_ordinal, checkpoint_id, assistant_message_id, updated_at
           FROM acp_settled_turns WHERE dsh_session_id = ?`,
        )
        .get(input.sessionId) as
        | {
            dsh_session_id: string
            acp_session_id: string
            binding_payload: string
            turn_ordinal: number
            checkpoint_id: string | null
            assistant_message_id: string | null
            updated_at: number
          }
        | undefined

      // 1. Check if a checkpoint is already anchored to this placementId (idempotent repeat call).
      const existingAnchored = db
        .prepare(
          `SELECT checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
                  anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
           FROM acp_checkpoints
           WHERE dsh_session_id = ? AND anchor_placement_id = ?
           ORDER BY created_at DESC, rowid DESC LIMIT 1`,
        )
        .get(input.sessionId, input.placementId) as RawCheckpointRow | undefined

      if (existingAnchored !== undefined) {
        anchoredCheckpoint = mapCheckpointRow(existingAnchored)
      } else {
        // 2. Match unanchored checkpoint: prefer settled.checkpoint_id (when turnOrdinal agrees or unset),
        // then assistant_message_id match, then turn_ordinal match, then newest unanchored on settled session.
        let candidate: RawCheckpointRow | undefined
        if (
          settled?.checkpoint_id &&
          (input.turnOrdinal === undefined || input.turnOrdinal === settled.turn_ordinal)
        ) {
          candidate = db
            .prepare(
              `SELECT checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
                      anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
               FROM acp_checkpoints
               WHERE dsh_session_id = ? AND checkpoint_id = ? AND anchor_placement_id IS NULL`,
            )
            .get(input.sessionId, settled.checkpoint_id) as RawCheckpointRow | undefined
        }
        if (candidate === undefined && input.assistantMessageId !== undefined) {
          candidate = db
            .prepare(
              `SELECT checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
                      anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
               FROM acp_checkpoints
               WHERE dsh_session_id = ? AND anchor_placement_id IS NULL AND assistant_message_id = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1`,
            )
            .get(input.sessionId, input.assistantMessageId) as RawCheckpointRow | undefined
        }
        if (candidate === undefined && input.turnOrdinal !== undefined) {
          candidate = db
            .prepare(
              `SELECT checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
                      anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
               FROM acp_checkpoints
               WHERE dsh_session_id = ? AND anchor_placement_id IS NULL AND turn_ordinal = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1`,
            )
            .get(input.sessionId, input.turnOrdinal) as RawCheckpointRow | undefined
        }
        if (candidate === undefined && settled !== undefined && input.turnOrdinal === undefined) {
          candidate = db
            .prepare(
              `SELECT checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
                      anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
               FROM acp_checkpoints
               WHERE dsh_session_id = ? AND anchor_placement_id IS NULL AND source_acp_session_id = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1`,
            )
            .get(input.sessionId, settled.acp_session_id) as RawCheckpointRow | undefined
        }

        if (candidate !== undefined) {
          const nextAssistantMsgId = input.assistantMessageId ?? candidate.assistant_message_id
          const nextOrdinal = input.turnOrdinal ?? candidate.turn_ordinal
          db.prepare(
            `UPDATE acp_checkpoints
             SET anchor_placement_id = ?, assistant_message_id = ?, turn_ordinal = ?
             WHERE checkpoint_id = ?`,
          ).run(input.placementId, nextAssistantMsgId, nextOrdinal, candidate.checkpoint_id)
          anchoredCheckpoint = mapCheckpointRow({
            ...candidate,
            anchor_placement_id: input.placementId,
            assistant_message_id: nextAssistantMsgId,
            turn_ordinal: nextOrdinal,
          })
        }
      }

      // 3. Bind live branch tip when this placement represents the latest settled turn on that working session.
      const tipSource =
        settled !== undefined && (input.turnOrdinal === undefined || input.turnOrdinal === settled.turn_ordinal)
          ? { acpSessionId: settled.acp_session_id, bindingPayload: settled.binding_payload }
          : input.fallbackLatestBinding !== undefined &&
              (input.turnOrdinal === undefined || input.turnOrdinal === input.fallbackLatestBinding.turnOrdinal)
            ? {
                acpSessionId: input.fallbackLatestBinding.acpSessionId,
                bindingPayload: input.fallbackLatestBinding.bindingPayload,
              }
            : undefined

      if (tipSource !== undefined) {
        if (input.previousTipPlacementId) {
          db.prepare(
            `DELETE FROM acp_branch_bindings
             WHERE dsh_session_id = ? AND tip_placement_id = ? AND acp_session_id = ?`,
          ).run(input.sessionId, input.previousTipPlacementId, tipSource.acpSessionId)
        }
        db.prepare(
          `DELETE FROM acp_branch_bindings
           WHERE dsh_session_id = ? AND acp_session_id = ? AND tip_placement_id != ?`,
        ).run(input.sessionId, tipSource.acpSessionId, input.placementId)
        db.prepare(
          `INSERT INTO acp_branch_bindings (dsh_session_id, tip_placement_id, acp_session_id, binding_payload, updated_at)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(dsh_session_id, tip_placement_id) DO UPDATE SET
             acp_session_id = excluded.acp_session_id,
             binding_payload = excluded.binding_payload,
             updated_at = excluded.updated_at`,
        ).run(input.sessionId, input.placementId, tipSource.acpSessionId, tipSource.bindingPayload, now)
        boundTip = true
      } else if (anchoredCheckpoint === undefined) {
        // Turn settlement has not arrived yet; stage pending anchor for recordSettledTurnAndCheckpoint.
        this.pendingAnchors.set(input.sessionId, {
          placementId: input.placementId,
          ...(input.assistantMessageId === undefined ? {} : { assistantMessageId: input.assistantMessageId }),
          ...(input.turnOrdinal === undefined ? {} : { turnOrdinal: input.turnOrdinal }),
        })
      }

      db.exec('COMMIT')
    } catch (error) {
      try {
        db.exec('ROLLBACK')
      } catch {
        /* ignore rollback failure */
      }
      throw error
    }

    return {
      ...(anchoredCheckpoint === undefined ? {} : { checkpoint: anchoredCheckpoint }),
      boundTip,
    }
  }

  /**
   * Delete a single checkpoint row and return its snapshot UUID if it is no longer
   * referenced by any surviving checkpoint, branch tip, or live session binding.
   */
  deleteCheckpoint(
    dshSessionId: string,
    checkpointId: string,
  ): { readonly deleted: boolean; readonly reclaimableSessionId?: string } {
    const db = this.openWrite()
    const row = db
      .prepare(`SELECT acp_session_id FROM acp_checkpoints WHERE dsh_session_id = ? AND checkpoint_id = ?`)
      .get(dshSessionId, checkpointId) as { acp_session_id: string } | undefined
    if (row === undefined) return { deleted: false }

    db.exec('BEGIN IMMEDIATE')
    try {
      db.prepare(`DELETE FROM acp_checkpoints WHERE dsh_session_id = ? AND checkpoint_id = ?`).run(
        dshSessionId,
        checkpointId,
      )
      db.prepare(
        `UPDATE acp_settled_turns SET checkpoint_id = NULL WHERE dsh_session_id = ? AND checkpoint_id = ?`,
      ).run(dshSessionId, checkpointId)
      db.exec('COMMIT')
    } catch (error) {
      try {
        db.exec('ROLLBACK')
      } catch {
        /* ignore rollback failure */
      }
      throw error
    }

    const reclaimable = this.filterReclaimableUuids([row.acp_session_id])
    return {
      deleted: true,
      ...(reclaimable[0] === undefined ? {} : { reclaimableSessionId: reclaimable[0] }),
    }
  }

  /**
   * Remove checkpoints and branch-tip bindings owned by truncated subtree placements
   * (never touching `protectedAnchorPlacementId`), returning unreferenced ACP UUIDs
   * ready for safe `agy conversations clean --yes <uuid>` reclamation.
   */
  reclaimPlacements(input: {
    readonly dshSessionId: string
    readonly reclaimPlacementIds: readonly string[]
    readonly protectedAnchorPlacementId?: string | null
  }): { readonly removedDbEntries: number; readonly reclaimableSessionIds: readonly string[]; readonly closedTipSessionIds: readonly string[] } {
    const targets = [...new Set(input.reclaimPlacementIds)].filter(
      (id) => typeof id === 'string' && id.length > 0 && id !== input.protectedAnchorPlacementId,
    )
    if (targets.length === 0) {
      return { removedDbEntries: 0, reclaimableSessionIds: [], closedTipSessionIds: [] }
    }
    const db = this.openWrite()
    const candidateIds: string[] = []
    const closedTipIds: string[] = []
    let removedDbEntries = 0

    db.exec('BEGIN IMMEDIATE')
    try {
      const selectCheckpointByAnchor = db.prepare(
        `SELECT checkpoint_id, acp_session_id FROM acp_checkpoints
         WHERE dsh_session_id = ? AND anchor_placement_id = ?`,
      )
      const deleteCheckpointById = db.prepare(`DELETE FROM acp_checkpoints WHERE checkpoint_id = ?`)
      const selectTip = db.prepare(
        `SELECT acp_session_id FROM acp_branch_bindings WHERE dsh_session_id = ? AND tip_placement_id = ?`,
      )
      const deleteTip = db.prepare(
        `DELETE FROM acp_branch_bindings WHERE dsh_session_id = ? AND tip_placement_id = ?`,
      )

      for (const placementId of targets) {
        const ckpts = selectCheckpointByAnchor.all(input.dshSessionId, placementId) as unknown as Array<{
          checkpoint_id: string
          acp_session_id: string
        }>
        for (const ckpt of ckpts) {
          candidateIds.push(ckpt.acp_session_id)
          const res = deleteCheckpointById.run(ckpt.checkpoint_id)
          removedDbEntries += Number(res.changes)
        }

        const tip = selectTip.get(input.dshSessionId, placementId) as { acp_session_id: string } | undefined
        if (tip !== undefined) {
          candidateIds.push(tip.acp_session_id)
          closedTipIds.push(tip.acp_session_id)
          const res = deleteTip.run(input.dshSessionId, placementId)
          removedDbEntries += Number(res.changes)
        }
      }

      if (closedTipIds.length > 0) {
        const settled = db
          .prepare(`SELECT acp_session_id FROM acp_settled_turns WHERE dsh_session_id = ?`)
          .get(input.dshSessionId) as { acp_session_id: string } | undefined
        if (settled !== undefined && closedTipIds.includes(settled.acp_session_id)) {
          db.prepare(`DELETE FROM acp_settled_turns WHERE dsh_session_id = ?`).run(input.dshSessionId)
        }
      }

      db.exec('COMMIT')
    } catch (error) {
      try {
        db.exec('ROLLBACK')
      } catch {
        /* ignore rollback failure */
      }
      throw error
    }

    const reclaimableSessionIds = this.filterReclaimableUuids(candidateIds)
    return {
      removedDbEntries,
      reclaimableSessionIds,
      closedTipSessionIds: [...new Set(closedTipIds)],
    }
  }

  /**
   * Filter candidate ACP session IDs down to strict UUIDs that are NOT referenced by:
   * 1. Any surviving row in `acp_checkpoints`,
   * 2. Any surviving row in `acp_branch_bindings`,
   * 3. Any active row in `bindings` (excluding a session currently in `rebind-blank` recovery,
   *    whose historical `bindings` row was explicitly abandoned for an upcoming `session/new`).
   */
  filterReclaimableUuids(candidateIds: readonly string[]): string[] {
    if (candidateIds.length === 0) return []
    const uniqueCandidates: string[] = []
    const seen = new Set<string>()
    for (const raw of candidateIds) {
      const id = typeof raw === 'string' ? raw.trim() : ''
      if (!id || seen.has(id) || !isStrictAgyUuid(id)) continue
      seen.add(id)
      uniqueCandidates.push(id)
    }
    if (uniqueCandidates.length === 0) return []

    const db = this.openRead()
    if (db === undefined) return []

    const protectedIds = new Set<string>()
    for (const row of db.prepare(`SELECT acp_session_id FROM acp_checkpoints`).all() as unknown as Array<{
      acp_session_id: string
    }>) {
      if (row.acp_session_id) protectedIds.add(row.acp_session_id)
    }
    for (const row of db.prepare(`SELECT acp_session_id FROM acp_branch_bindings`).all() as unknown as Array<{
      acp_session_id: string
    }>) {
      if (row.acp_session_id) protectedIds.add(row.acp_session_id)
    }
    for (const row of db
      .prepare(
        `SELECT b.acp_session_id AS acp_session_id, r.last_user_action AS last_user_action
         FROM bindings b
         LEFT JOIN recovery_states r ON r.dsh_session_id = b.dsh_session_id`,
      )
      .all() as unknown as Array<{ acp_session_id: string | null; last_user_action: string | null }>) {
      if (row.acp_session_id && row.last_user_action !== 'rebind-blank') {
        protectedIds.add(row.acp_session_id)
      }
    }

    return uniqueCandidates.filter((id) => !protectedIds.has(id))
  }

  /**
   * Carry binding-scoped model receipts (`managed_model_turns`, failure acknowledgements)
   * and user mode/managed-model intents across a checkpoint fork or intra-session branch switch
   * whose new `AcpBindingData` advances `generation` / `bindingEpoch`.
   */
  cloneBindingScopedState(input: {
    readonly dshSessionId: string
    readonly sourceHashKey: string
    readonly sourceRawKey: string
    readonly previousRawKey?: string
    readonly targetHashKey: string
    readonly targetRawKey: string
    readonly maxOrdinal: number
    readonly fallbackConfirmedModel?: string
  }): void {
    const db = this.openWrite()
    const hasTable = (name: string): boolean =>
      db.prepare(`SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?`).get(name) !== undefined
    const turnColumns = new Set(
      (db.prepare(`PRAGMA table_info(managed_model_turns)`).all() as Array<{ name?: string }>).flatMap((r) =>
        typeof r.name === 'string' ? [r.name] : [],
      ),
    )
    const hasAmbiguous = turnColumns.has('ambiguous_ordinal')

    db.exec('BEGIN IMMEDIATE')
    try {
      if (turnColumns.size > 0 && input.maxOrdinal > 0 && input.sourceHashKey !== input.targetHashKey) {
        const selectSql = hasAmbiguous
          ? `SELECT model, ordinal, failure_ordinal, cancelled_ordinal, ambiguous_ordinal,
                    used, size, cost_amount, cost_currency
             FROM managed_model_turns
             WHERE dsh_session_id = ? AND binding_key = ?`
          : `SELECT model, ordinal, failure_ordinal, cancelled_ordinal, NULL AS ambiguous_ordinal,
                    used, size, cost_amount, cost_currency
             FROM managed_model_turns
             WHERE dsh_session_id = ? AND binding_key = ?`

        const sourceRows = db.prepare(selectSql).all(input.dshSessionId, input.sourceHashKey) as unknown as Array<{
          model: string
          ordinal: number
          failure_ordinal: number | null
          cancelled_ordinal: number | null
          ambiguous_ordinal: number | null
          used: number | null
          size: number | null
          cost_amount: number | null
          cost_currency: string | null
        }>

        const upsertTurn = hasAmbiguous
          ? db.prepare(
              `INSERT INTO managed_model_turns (
                 dsh_session_id, binding_key, model, ordinal, failure_ordinal, cancelled_ordinal,
                 ambiguous_ordinal, used, size, cost_amount, cost_currency
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(dsh_session_id, binding_key, model) DO UPDATE SET
                 ordinal = excluded.ordinal,
                 failure_ordinal = excluded.failure_ordinal,
                 cancelled_ordinal = excluded.cancelled_ordinal,
                 ambiguous_ordinal = excluded.ambiguous_ordinal,
                 used = excluded.used,
                 size = excluded.size,
                 cost_amount = excluded.cost_amount,
                 cost_currency = excluded.cost_currency`,
            )
          : db.prepare(
              `INSERT INTO managed_model_turns (
                 dsh_session_id, binding_key, model, ordinal, failure_ordinal, cancelled_ordinal,
                 used, size, cost_amount, cost_currency
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(dsh_session_id, binding_key, model) DO UPDATE SET
                 ordinal = excluded.ordinal,
                 failure_ordinal = excluded.failure_ordinal,
                 cancelled_ordinal = excluded.cancelled_ordinal,
                 used = excluded.used,
                 size = excluded.size,
                 cost_amount = excluded.cost_amount,
                 cost_currency = excluded.cost_currency`,
            )

        const runUpsert = (
          model: string,
          ordinal: number,
          failure: number | null,
          cancelled: number | null,
          ambiguous: number | null,
          used: number | null,
          size: number | null,
          costAmount: number | null,
          costCurrency: string | null,
        ): void => {
          if (hasAmbiguous) {
            upsertTurn.run(
              input.dshSessionId,
              input.targetHashKey,
              model,
              ordinal,
              failure,
              cancelled,
              ambiguous,
              used,
              size,
              costAmount,
              costCurrency,
            )
          } else {
            upsertTurn.run(
              input.dshSessionId,
              input.targetHashKey,
              model,
              ordinal,
              failure,
              cancelled,
              used,
              size,
              costAmount,
              costCurrency,
            )
          }
        }

        for (const row of sourceRows) {
          const clampedOrdinal = row.ordinal <= input.maxOrdinal ? row.ordinal : 0
          const clampedFailure =
            row.failure_ordinal !== null && row.failure_ordinal <= input.maxOrdinal ? row.failure_ordinal : null
          const clampedCancelled =
            row.cancelled_ordinal !== null && row.cancelled_ordinal <= input.maxOrdinal ? row.cancelled_ordinal : null
          const clampedAmbiguous =
            hasAmbiguous && row.ambiguous_ordinal !== null && row.ambiguous_ordinal <= input.maxOrdinal
              ? row.ambiguous_ordinal
              : null
          if (
            clampedOrdinal === 0 &&
            clampedFailure === null &&
            clampedCancelled === null &&
            clampedAmbiguous === null
          ) {
            continue
          }
          runUpsert(
            row.model,
            clampedOrdinal,
            clampedFailure,
            clampedCancelled,
            clampedAmbiguous,
            row.used,
            row.size,
            row.cost_amount,
            row.cost_currency,
          )
        }

        if (hasTable('managed_model_failure_acknowledgements')) {
          const ack = db
            .prepare(
              `SELECT through_ordinal FROM managed_model_failure_acknowledgements
               WHERE dsh_session_id = ? AND binding_key = ?`,
            )
            .get(input.dshSessionId, input.sourceHashKey) as { through_ordinal: number } | undefined
          if (ack !== undefined) {
            db.prepare(
              `INSERT INTO managed_model_failure_acknowledgements (dsh_session_id, binding_key, through_ordinal)
               VALUES (?, ?, ?)
               ON CONFLICT(dsh_session_id, binding_key) DO UPDATE SET through_ordinal = excluded.through_ordinal`,
            ).run(input.dshSessionId, input.targetHashKey, Math.min(ack.through_ordinal, input.maxOrdinal))
          }
        }

        if (input.fallbackConfirmedModel !== undefined && input.fallbackConfirmedModel.length > 0) {
          const atHead = db
            .prepare(
              `SELECT model FROM managed_model_turns
               WHERE dsh_session_id = ? AND binding_key = ?
                 AND (ordinal = ? OR cancelled_ordinal = ?)`,
            )
            .all(input.dshSessionId, input.targetHashKey, input.maxOrdinal, input.maxOrdinal) as unknown as Array<{
            model: string
          }>
          if (atHead.length !== 1 || atHead[0]?.model !== input.fallbackConfirmedModel) {
            db.prepare(
              `UPDATE managed_model_turns
               SET ordinal = CASE WHEN ordinal >= ? THEN ? ELSE ordinal END,
                   cancelled_ordinal = CASE WHEN cancelled_ordinal >= ? THEN NULL ELSE cancelled_ordinal END
               WHERE dsh_session_id = ? AND binding_key = ? AND model != ?`,
            ).run(
              input.maxOrdinal,
              Math.max(0, input.maxOrdinal - 1),
              input.maxOrdinal,
              input.dshSessionId,
              input.targetHashKey,
              input.fallbackConfirmedModel,
            )
            runUpsert(input.fallbackConfirmedModel, input.maxOrdinal, null, null, null, null, null, null, null)
          }
        }
      }

      const prevRaw = input.previousRawKey ?? input.sourceRawKey
      if (input.targetRawKey !== input.sourceRawKey || input.targetRawKey !== prevRaw) {
        if (hasTable('mode_intents')) {
          db.prepare(
            `UPDATE mode_intents SET binding_key = ?
             WHERE dsh_session_id = ? AND (binding_key = ? OR binding_key = ?)`,
          ).run(input.targetRawKey, input.dshSessionId, input.sourceRawKey, prevRaw)
        }
        if (hasTable('managed_model_intents')) {
          db.prepare(
            `UPDATE managed_model_intents SET binding_key = ?, revision = revision + 1
             WHERE dsh_session_id = ? AND (binding_key = ? OR binding_key = ?)`,
          ).run(input.targetRawKey, input.dshSessionId, input.sourceRawKey, prevRaw)
        }
      }

      db.exec('COMMIT')
    } catch (error) {
      try {
        db.exec('ROLLBACK')
      } catch {
        /* ignore rollback failure */
      }
      throw error
    }
  }

  private pruneWindowedInTx(
    db: DatabaseSync,
    dshSessionId: string,
    policy: AcpCheckpointPolicy,
    protectedCheckpointId: string,
    now: number,
  ): string[] {
    const evicted: string[] = []
    const loadBucket = (): RawCheckpointRow[] =>
      db
        .prepare(
          `SELECT checkpoint_id, dsh_session_id, acp_session_id, source_acp_session_id, binding_payload,
                  anchor_placement_id, turn_ordinal, assistant_message_id, profile_id, provider, created_at
           FROM acp_checkpoints
           WHERE dsh_session_id = ?
           ORDER BY created_at ASC, rowid ASC`,
        )
        .all(dshSessionId) as unknown as RawCheckpointRow[]

    const deleteStmt = db.prepare(`DELETE FROM acp_checkpoints WHERE checkpoint_id = ?`)

    if (policy.ttlMs !== null && policy.ttlMs > 0) {
      const cutoff = now - policy.ttlMs
      for (const row of loadBucket()) {
        if (row.checkpoint_id === protectedCheckpointId) continue
        if (row.created_at <= cutoff) {
          deleteStmt.run(row.checkpoint_id)
          evicted.push(row.acp_session_id)
        }
      }
    }

    let bucket = loadBucket()
    while (bucket.length > policy.maxPerSession) {
      const recentProtected = new Set<string>([protectedCheckpointId])
      if (policy.recentDenseCount > 0) {
        const byRecent = [...bucket].sort(
          (a, b) => b.created_at - a.created_at || b.turn_ordinal - a.turn_ordinal,
        )
        for (const item of byRecent.slice(0, policy.recentDenseCount)) {
          recentProtected.add(item.checkpoint_id)
        }
      }

      const byOrdinal = [...bucket].sort(
        (a, b) => a.turn_ordinal - b.turn_ordinal || a.created_at - b.created_at,
      )
      const earliestId = byOrdinal[0]?.checkpoint_id

      let victim: RawCheckpointRow | undefined
      let victimGap = Infinity
      let victimCreatedAt = Infinity

      for (let i = 0; i < byOrdinal.length; i += 1) {
        const entry = byOrdinal[i]!
        if (recentProtected.has(entry.checkpoint_id)) continue
        if (entry.checkpoint_id === earliestId && byOrdinal.length - recentProtected.size > 1) continue

        const prevOrdinal = i > 0 ? byOrdinal[i - 1]!.turn_ordinal : undefined
        const nextOrdinal = i + 1 < byOrdinal.length ? byOrdinal[i + 1]!.turn_ordinal : undefined
        const gap =
          prevOrdinal !== undefined && nextOrdinal !== undefined
            ? Math.min(entry.turn_ordinal - prevOrdinal, nextOrdinal - entry.turn_ordinal)
            : prevOrdinal !== undefined
              ? entry.turn_ordinal - prevOrdinal
              : nextOrdinal !== undefined
                ? nextOrdinal - entry.turn_ordinal
                : Infinity

        if (gap < victimGap || (gap === victimGap && entry.created_at < victimCreatedAt)) {
          victimGap = gap
          victimCreatedAt = entry.created_at
          victim = entry
        }
      }

      if (victim === undefined) {
        victim = [...bucket]
          .filter((entry) => entry.checkpoint_id !== protectedCheckpointId)
          .sort((a, b) => a.created_at - b.created_at)[0]
      }
      if (victim === undefined) break

      deleteStmt.run(victim.checkpoint_id)
      evicted.push(victim.acp_session_id)
      bucket = loadBucket()
    }

    return evicted
  }
}
