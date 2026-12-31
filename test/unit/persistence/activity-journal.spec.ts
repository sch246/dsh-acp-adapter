/** Follow must deliver the shared SQLite commit order, even across independent Host instances. */
import { Context } from '@deepseek-ai/cordis'
import { AcpRemoteService } from '../../../src/remote/service.ts'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { afterEach, describe, expect, it } from 'vitest'
import { SessionId } from '@deepseek-ai/dsh-session'
import { ACP_SIDECAR_DB_FILENAME, createAcpSidecar, type AcpSidecar } from '../../../src/persistence/sidecar.ts'
import { activityRawDetail } from '../../../src/host/composition/notification-activities.ts'
import { AcpActivityJournalStore } from '../../../src/client/data/activity-journal.ts'

const roots: string[] = []
const sidecars: AcpSidecar[] = []
afterEach(async () => {
  for (const sidecar of sidecars.splice(0)) await sidecar.dispose().catch(() => undefined)
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
})

function store(now = 1_700_000_000_000) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-acp-activity-'))
  roots.push(root)
  const sidecar = createAcpSidecar({ root, now: () => now })
  sidecars.push(sidecar)
  return { root, sidecar }
}

function activity(id: string, time: number | undefined = 1_700_000_000_000, overrides: Record<string, unknown> = {}) {
  return {
    dshSessionId: 'session-1',
    ownerDshSessionId: 'session-1',
    promptAnchorMessageId: 'user-1',
    activityId: id,
    time,
    kind: 'tool' as const,
    status: 'running' as const,
    presentation: 'Run command',
    ...overrides,
  }
}

describe('ACP activity journal', () => {
  it('follows a draining writer without reconnecting or skipping its last revisions on handoff', async () => {
    const { root, sidecar: draining } = store()
    const id = SessionId('session-1')
    const initial = await draining.upsertActivity(activity('before'))
    const active = createAcpSidecar({ root })
    sidecars.push(active)
    const remote = new AcpRemoteService(new Context(), {
      registry: { agents: () => new Map(), probeCacheFor: () => undefined },
      activityAccess: (session) => session === id,
      activityTimeline: {
        snapshot: () => active.activitySnapshot(id),
        page: (_, after, limit) => active.activityPage(id, after, limit),
        summaryPage: (_, after, limit, filter, through) =>
          active.activitySummaryPage!(id, after, limit, filter, through),
        head: () => active.activityHead(id),
        subscribe: (_, filter, listener) => active.subscribeActivity(id, filter ?? {}, listener),
      },
    })
    const abort = new AbortController()
    const deadline = setTimeout(() => abort.abort(), 4000)
    const stream = remote.activityFollow(id, { limit: 1 }, abort.signal)[Symbol.asyncIterator]()
    try {
      expect((await stream.next()).value).toMatchObject({ type: 'opened', cursor: initial.revisionSeq })
      const pending = stream.next()
      const external = await draining.upsertActivity(activity('external'))
      expect((await pending).value).toMatchObject({ type: 'entry', activity: external })
      const completed = await draining.upsertActivity(activity('external', undefined, { status: 'completed' }))
      const last = await draining.upsertActivity(activity('last'))
      const local = await active.upsertActivity(activity('local'))
      for (const expected of [completed, last, local]) {
        expect((await stream.next()).value).toMatchObject({ type: 'entry', activity: expected })
      }
      const idleRead = stream.next()
      abort.abort()
      expect((await idleRead).done).toBe(true)
    } finally {
      clearTimeout(deadline)
      abort.abort()
      await stream.return?.()
    }
  })

  it('keeps full display content beyond audit limits after reopening', async () => {
    const { root, sidecar } = store()
    const text = 'same line\n'.repeat(6000)
    const display = { diffs: [{ path: '/workspace/a.ts', oldText: text + 'old', newText: text + 'new' }] }
    await sidecar.upsertActivity({ ...activity('diff:full'), kind: 'diff', display, rawDetail: 'x'.repeat(20000) })
    await sidecar.dispose()
    const reopened = createAcpSidecar({ root })
    sidecars.push(reopened)
    const [row] = await reopened.activitySnapshot(SessionId('session-1'))
    expect(row!.display).toEqual(display)
    expect(row!.rawDetail!.length).toBeLessThan(20000)
  })

  it('omits an oversized display atomically and lets plan updates reopen completed plans', async () => {
    const { sidecar } = store()
    const huge = 'x'.repeat(2 * 1024 * 1024)
    const row = await sidecar.upsertActivity({
      ...activity('diff:huge'),
      display: { diffs: [{ path: 'a', oldText: null, newText: huge }] },
    })
    expect(row.display).toEqual({ unavailable: 'too-large' })
    await sidecar.upsertActivity({ ...activity('plan'), kind: 'plan', status: 'completed' })
    await expect(
      sidecar.upsertActivity({ ...activity('plan'), kind: 'plan', status: 'running' }),
    ).resolves.toMatchObject({ status: 'running' })
  })
  it('preserves the first content boundary through patches, reopening, and legacy rows', async () => {
    const { root, sidecar } = store()
    await sidecar.upsertActivity(activity('tool:ordered', undefined, { contentIndex: 2 }))
    await sidecar.upsertActivity(activity('tool:ordered', undefined, { contentIndex: 9, status: 'completed' }))
    await sidecar.upsertActivity(activity('tool:legacy'))
    await sidecar.upsertActivity(activity('tool:legacy', undefined, { contentIndex: 3, status: 'completed' }))
    await sidecar.dispose()
    const reopened = createAcpSidecar({ root })
    sidecars.push(reopened)
    const rows = await reopened.activitySnapshot(SessionId('session-1'), 20)
    expect(rows.find((row) => row.activityId === 'tool:ordered')?.contentIndex).toBe(2)
    expect(rows.find((row) => row.activityId === 'tool:legacy')).not.toHaveProperty('contentIndex')
    await expect(reopened.upsertActivity(activity('bad', undefined, { contentIndex: -1 }))).rejects.toThrow(
      'content index',
    )
  })

  it('benchmarks 1000 current activities across 10000 durable revisions', async () => {
    const { sidecar } = store()
    const started = performance.now()
    const marks: number[] = []
    for (let revision = 0; revision < 10_000; revision += 1) {
      const activityId = `bench:${String(revision % 1_000)}`
      await sidecar.upsertActivity(
        activity(activityId, 1_700_000_000_000 + revision, {
          promptAnchorMessageId: `bench-anchor-${String(revision % 5)}`,
          activitySeq: revision < 1_000 ? revision + 1 : undefined,
          status: revision % 10 === 9 ? 'completed' : 'running',
        }),
      )
      if ((revision + 1) % 1_000 === 0) marks.push(performance.now() - started)
    }
    const snapshots = await Promise.all(
      Array.from({ length: 5 }, (_, anchor) =>
        sidecar.activitySnapshot(SessionId('session-1'), 200, {
          promptAnchorMessageId: `bench-anchor-${String(anchor)}`,
        }),
      ),
    )
    const elapsedMs = performance.now() - started
    console.info(`[activity-benchmark] 1000 activities / 10000 revisions: ${elapsedMs.toFixed(1)}ms`)
    expect(snapshots.flat()).toHaveLength(1_000)
    expect(await sidecar.activityHead(SessionId('session-1'))).toBe(10_000)
    // Compare equivalent update batches to catch accidental growth without
    // turning shared-runner wall-clock time into a machine-specific contract.
    const firstUpdateBatch = (marks[1] ?? 0) - (marks[0] ?? 0)
    const lastUpdateBatch = (marks[9] ?? 0) - (marks[8] ?? 0)
    expect(firstUpdateBatch).toBeGreaterThan(0)
    expect(lastUpdateBatch).toBeLessThan(firstUpdateBatch * 5)
  }, 45_000)

  it('assigns a durable monotonic sequence and upserts an activity in place', async () => {
    const { sidecar } = store()
    const first = await sidecar.upsertActivity(activity('tool:1'))
    const update = await sidecar.upsertActivity(
      activity('tool:1', first.time + 1, { status: 'completed', presentation: 'Command completed' }),
    )
    const second = await sidecar.upsertActivity(
      activity('tool:2', first.time + 2, { kind: 'terminal', presentation: 'Terminal activity' }),
    )
    expect(update.activitySeq).toBe(first.activitySeq)
    expect(update.revisionSeq).toBe(secondRevision(first))
    expect(second.activitySeq).toBe(first.activitySeq + 1)
    expect(await sidecar.activityHead(SessionId('session-1'))).toBe(3)
    expect(
      (await sidecar.activitySnapshot(SessionId('session-1'))).map((item) => [item.activityId, item.status]),
    ).toEqual([
      ['tool:1', 'completed'],
      ['tool:2', 'running'],
    ])
  })

  it('returns a terminal revision after an opening cursor without moving the activity', async () => {
    const { sidecar } = store()
    const first = await sidecar.upsertActivity(activity('tool:cursor'))
    const cursor = await sidecar.activityHead(SessionId('session-1'))
    const updated = await sidecar.upsertActivity(
      activity('tool:cursor', first.time + 1, { status: 'completed', presentation: 'Finished' }),
    )
    expect(updated.activitySeq).toBe(first.activitySeq)
    expect(updated.revisionSeq).toBeGreaterThan(cursor)
    expect(
      (await sidecar.activityPage(SessionId('session-1'), cursor)).map((item) => [
        item.activityId,
        item.status,
        item.activitySeq,
      ]),
    ).toEqual([['tool:cursor', 'completed', first.activitySeq]])
  })

  it('keeps every mutation in the revision stream while snapshot exposes latest rows', async () => {
    const { sidecar } = store()
    const a = await sidecar.upsertActivity(activity('a'))
    await sidecar.upsertActivity(activity('b', a.time + 1, { presentation: 'Second activity' }))
    const aDone = await sidecar.upsertActivity(
      activity('a', a.time + 2, { status: 'completed', presentation: 'First activity complete' }),
    )
    expect(
      (await sidecar.activityPage(SessionId('session-1'), 0, 2)).map((row) => [row.activityId, row.revisionSeq]),
    ).toEqual([
      ['a', 1],
      ['b', 2],
    ])
    expect(
      (await sidecar.activityPage(SessionId('session-1'), 2, 2)).map((row) => [
        row.activityId,
        row.revisionSeq,
        row.status,
      ]),
    ).toEqual([['a', aDone.revisionSeq, 'completed']])
    expect(
      (await sidecar.activitySnapshot(SessionId('session-1'))).map((row) => [
        row.activityId,
        row.activitySeq,
        row.status,
      ]),
    ).toEqual([
      ['a', 1, 'completed'],
      ['b', 2, 'running'],
    ])
  })

  it('rejects immutable identity changes and terminal regressions', async () => {
    const { sidecar } = store()
    await sidecar.upsertActivity(activity('fixed'))
    await expect(sidecar.upsertActivity(activity('fixed', 1_700_000_000_001, { kind: 'diff' }))).rejects.toThrow(
      'ACP_ACTIVITY_IMMUTABLE',
    )
    await sidecar.upsertActivity(activity('fixed', 1_700_000_000_002, { status: 'completed' }))
    await expect(sidecar.upsertActivity(activity('fixed', 1_700_000_000_003, { status: 'running' }))).rejects.toThrow(
      'ACP_ACTIVITY_STATE',
    )
  })

  it('supports opening snapshots and after-sequence pagination', async () => {
    const { sidecar } = store()
    await sidecar.upsertActivity(activity('one'))
    await sidecar.upsertActivity(activity('two', 1_700_000_000_001))
    await sidecar.upsertActivity(activity('three', 1_700_000_000_002))
    expect((await sidecar.activitySnapshot(SessionId('session-1'), 2)).map((item) => item.activityId)).toEqual([
      'one',
      'two',
    ])
    expect((await sidecar.activityPage(SessionId('session-1'), 1, 10)).map((item) => item.activityId)).toEqual([
      'two',
      'three',
    ])
  })

  it('serializes concurrent activity inserts and updates without sequence collisions', async () => {
    const { sidecar } = store()
    await Promise.all([
      sidecar.upsertActivity(activity('parallel-a')),
      sidecar.upsertActivity(activity('parallel-b', 1_700_000_000_001)),
    ])
    const rows = await Promise.all([
      sidecar.upsertActivity(activity('parallel-a', 1_700_000_000_002, { status: 'completed' })),
      sidecar.upsertActivity(activity('parallel-b', 1_700_000_000_003, { status: 'failed' })),
    ])
    expect(new Set(rows.map((row) => row.revisionSeq)).size).toBe(2)
    expect((await sidecar.activitySnapshot(SessionId('session-1'))).map((row) => row.activitySeq)).toEqual([1, 2])
  })

  it('survives a cold reopen', async () => {
    const { root, sidecar } = store()
    await sidecar.upsertActivity(activity('cold'))
    await sidecar.dispose()
    const reopened = createAcpSidecar({ root })
    expect((await reopened.activitySnapshot(SessionId('session-1'))).map((item) => item.activityId)).toEqual(['cold'])
    expect(await reopened.activityHead(SessionId('session-1'))).toBe(1)
    await reopened.dispose()
  })

  it('proves durable ownership for cold reads and denies missing or unrelated sessions', async () => {
    const { root, sidecar } = store()
    expect(await sidecar.hasDurableActivityOwner(SessionId('session-1'))).toBe(false)
    await sidecar.append(SessionId('bound-parent'), {
      kind: 'binding',
      time: 1,
      data: {
        provider: 'acp-codex',
        agentSessionId: 'agent-1',
        profileId: 'codex',
        canonicalCwd: '/tmp/work',
        launchFingerprint: { command: 'codex-acp', args: [], envKeys: [] },
        agent: { name: 'codex-acp', version: '1.0.0' },
        protocolVersion: 1,
        capabilityHash: 'cap',
        configHash: 'config',
        generation: 1,
        bindingEpoch: 1,
        committedPromptOrdinal: 0,
        historyBaseSeq: 0,
        establishedAt: 1,
        dshCommittedSeq: 0,
      },
    })
    expect(await sidecar.hasDurableActivityOwner(SessionId('bound-parent'))).toBe(true)
    await sidecar.upsertActivity(activity('owner-proof'))
    expect(await sidecar.hasDurableActivityOwner(SessionId('session-1'))).toBe(true)
    expect(await sidecar.hasDurableActivityOwner(SessionId('random-session'))).toBe(false)
    await sidecar.dispose()

    const reopened = createAcpSidecar({ root })
    expect(await reopened.hasDurableActivityOwner(SessionId('session-1'))).toBe(true)
    expect(await reopened.hasDurableActivityOwner(SessionId('random-session'))).toBe(false)
    await reopened.dispose()
  })

  it('bounds presentation and raw detail without allowing unbounded rows', async () => {
    const { sidecar } = store()
    const saved = await sidecar.upsertActivity(
      activity('bounded', undefined, {
        presentation: 'x'.repeat(10_000),
        rawDetail: 'y'.repeat(100_000),
        rawDetailRef: 'z'.repeat(1_000),
      }),
    )
    expect(saved.presentation.length).toBeLessThanOrEqual(2_048)
    expect(saved.rawDetail?.length).toBeLessThanOrEqual(16_384)
    expect(saved.rawDetailRef?.length).toBeLessThanOrEqual(512)
  })

  it('redacts sensitive JSON fields and leaves a truncation marker', async () => {
    const { sidecar } = store()
    const saved = await sidecar.upsertActivity(
      activity('redacted', undefined, {
        rawDetail: JSON.stringify({ apiKey: 'do-not-store', output: 'x'.repeat(30_000) }),
      }),
    )
    expect(saved.rawDetail).not.toContain('do-not-store')
    expect(saved.rawDetail).toContain('[truncated]')
    const nested = await sidecar.upsertActivity(
      activity('nested', undefined, { rawDetail: JSON.stringify({ output: 'Bearer nested-secret-value' }) }),
    )
    expect(nested.rawDetail).toContain('Bearer <redacted>')
    const plain = await sidecar.upsertActivity(
      activity('plain', undefined, {
        rawDetail: 'authorization: Bearer plain-secret-value sk-abcdefghijklmnopqrstuvwxyz123456',
      }),
    )
    expect(plain.rawDetail).not.toContain('plain-secret-value')
    expect(plain.rawDetail).not.toContain('sk-abcdefghijklmnopqrstuvwxyz123456')
  })

  it('protects structured HTTP credentials at activity capture, persistence and historical detail reads', async () => {
    const { root, sidecar } = store()
    const rawInput = {
      headers: [['X-Api-Key', 'private-fixture']],
      'password=private-fixture': 'value-fixture',
      file_path: 'README',
    }
    const tool = { toolKind: 'read', rawInput }
    const raw = JSON.stringify(tool)
    const incomplete = '{"rawInput":{"headers":[{"value":"private-fixture"… [truncated]'
    const clippedOutput = raw.slice(0, -1) + ',"rawOutput":"private-fixture… [truncated]'
    expect(activityRawDetail(tool)).not.toContain('private-fixture')
    for (const id of ['new', 'complete', 'incomplete', 'clipped-output'])
      await sidecar.upsertActivity(activity(id, undefined, { rawDetail: raw }))
    await sidecar.dispose()

    const db = new DatabaseSync(path.join(root, ACP_SIDECAR_DB_FILENAME))
    try {
      const saved = db.prepare('SELECT raw_detail FROM activity_journal WHERE activity_id = ?').get('new')
      expect(saved?.raw_detail).toBe(activityRawDetail(tool))
      const update = db.prepare('UPDATE activity_journal SET raw_detail = ? WHERE activity_id = ?')
      update.run(raw, 'complete')
      update.run(incomplete, 'incomplete')
      update.run(clippedOutput, 'clipped-output')
    } finally {
      db.close()
    }
    const reopened = createAcpSidecar({ root })
    sidecars.push(reopened)
    const rows = await reopened.activitySnapshot(SessionId('session-1'))
    expect(rows).toHaveLength(4)
    for (const row of rows) {
      expect(row.rawDetail).not.toContain('private-fixture')
      if (row.activityId !== 'incomplete') expect(row.rawDetail).toContain('README')
      if (row.activityId === 'clipped-output' || row.activityId === 'incomplete')
        expect(row.rawDetail).toContain('[truncated]')
    }
  })

  it('filters snapshots, revisions, and heads by owner and prompt anchor', async () => {
    const { sidecar } = store()
    await sidecar.upsertActivity(
      activity('parent', undefined, { ownerDshSessionId: 'parent', promptAnchorMessageId: 'p-1' }),
    )
    await sidecar.upsertActivity(
      activity('child', 1_700_000_000_001, { ownerDshSessionId: 'child', promptAnchorMessageId: 'c-1' }),
    )
    expect(
      (
        await sidecar.activitySnapshot(SessionId('session-1'), 100, {
          ownerDshSessionId: 'child',
          promptAnchorMessageId: 'c-1',
        })
      ).map((row) => row.activityId),
    ).toEqual(['child'])
    expect(
      (await sidecar.activityPage(SessionId('session-1'), 0, 100, { ownerDshSessionId: 'parent' })).map(
        (row) => row.activityId,
      ),
    ).toEqual(['parent'])
    expect(await sidecar.activityHead(SessionId('session-1'), { promptAnchorMessageId: 'missing' })).toBe(0)
  })

  it('notifies subscribers only after a durable commit and honors the filter', async () => {
    const { sidecar } = store()
    const received: number[] = []
    const dispose = sidecar.subscribeActivity(
      SessionId('session-1'),
      { ownerDshSessionId: 'session-1', promptAnchorMessageId: 'wanted' },
      (row) => {
        received.push(row.revisionSeq)
        expect(row.activityId).toBe('wanted')
      },
    )
    await sidecar.upsertActivity(activity('other', undefined, { promptAnchorMessageId: 'other' }))
    const wanted = await sidecar.upsertActivity(
      activity('wanted', 1_700_000_000_001, { promptAnchorMessageId: 'wanted' }),
    )
    expect(received).toEqual([wanted.revisionSeq])
    expect((await sidecar.activityPage(SessionId('session-1'), 0)).map((row) => row.revisionSeq)).toEqual([1, 2])
    dispose()
    await sidecar.upsertActivity(
      activity('wanted', 1_700_000_000_002, { promptAnchorMessageId: 'wanted', status: 'completed' }),
    )
    expect(received).toEqual([wanted.revisionSeq])
  })

  it('deduplicates and compresses display/raw payloads losslessly while keeping summary and detail parity', async () => {
    const { root, sidecar } = store()
    const bigOld = 'before-line-content\n'.repeat(1_200)
    const bigNew = 'after-line-content\n'.repeat(1_200)
    const sharedDisplay = { diffs: [{ path: '/work/demo.ts', oldText: bigOld, newText: bigNew }] }
    const largeRaw = JSON.stringify({ toolKind: 'edit', output: 'raw-chunk-'.repeat(600) })

    const parent = await sidecar.upsertActivity(
      activity('tool:1', 1_700_000_000_001, {
        kind: 'tool',
        status: 'completed',
        display: sharedDisplay,
        rawDetail: largeRaw,
      }),
    )
    const child = await sidecar.upsertActivity(
      activity('part:1:0:diff', 1_700_000_000_002, {
        kind: 'diff',
        status: 'completed',
        display: sharedDisplay,
        rawDetail: largeRaw,
      }),
    )
    const exactInlineBoundary = await sidecar.upsertActivity(
      activity('boundary-inline', 1_700_000_000_003, {
        kind: 'other',
        status: 'completed',
        rawDetail: 'x'.repeat(16_382),
      }),
    )
    const exactDeferredBoundary = await sidecar.upsertActivity(
      activity('boundary-deferred', 1_700_000_000_004, {
        kind: 'other',
        status: 'completed',
        rawDetail: 'y'.repeat(16_383),
      }),
    )

    // Identical display and identical raw across tool + diff share only 2 compressed payload rows.
    const stats = sidecar.activityStorageStats!()
    expect(stats.journalRows).toBe(4)
    expect(stats.payloadRows).toBe(4) // 1 shared display + 1 shared raw + 2 unique boundary raws
    expect(stats.inlineDisplayBytes).toBe(0)
    expect(stats.payloadBytes).toBeLessThan(20_000)

    const summaries = await sidecar.activitySummarySnapshot!(SessionId('session-1'), 100)
    expect(summaries.find((r) => r.activityId === parent.activityId)).toMatchObject({
      detailDeferred: true,
      detailPaths: ['/work/demo.ts'],
      rawDetail: largeRaw,
    })
    expect(summaries.find((r) => r.activityId === parent.activityId)?.display).toBeUndefined()
    expect(summaries.find((r) => r.activityId === child.activityId)).toMatchObject({
      detailDeferred: true,
      detailPaths: ['/work/demo.ts'],
    })
    // Boundary parity: display absent => displaySize = 2; 2 + 16382 <= 16384 inline, 2 + 16383 > 16384 deferred.
    expect(summaries.find((r) => r.activityId === exactInlineBoundary.activityId)?.detailDeferred).toBeUndefined()
    expect(summaries.find((r) => r.activityId === exactDeferredBoundary.activityId)).toMatchObject({
      detailDeferred: true,
      rawDetail: 'y'.repeat(16_383),
    })

    // Exact historical revision detail restores full lossless display and raw.
    const fullRev1 = await sidecar.activityDetailAtRevision!(SessionId('session-1'), parent.revisionSeq)
    expect(fullRev1?.display).toEqual(sharedDisplay)
    expect(fullRev1?.rawDetail).toBe(largeRaw)

    // Opening snapshot covers > 200 distinct activities without page truncation.
    for (let i = 0; i < 210; i += 1) {
      await sidecar.upsertActivity(
        activity(`bulk-${String(i)}`, 1_700_000_000_100 + i, { status: 'completed', presentation: `bulk ${String(i)}` }),
      )
    }
    const head = await sidecar.activityHead(SessionId('session-1'))
    const opened = await sidecar.activityOpeningSnapshot!(SessionId('session-1'), head)
    expect(opened).toHaveLength(214)

    await sidecar.dispose()
    // Reopen and verify dual-read after injecting a legacy inline display row + migrating it.
    const db = new DatabaseSync(path.join(root, ACP_SIDECAR_DB_FILENAME))
    try {
      db.prepare(
        `INSERT INTO activity_journal (
          dsh_session_id, activity_id, owner_dsh_session_id, prompt_anchor_message_id,
          activity_seq, revision_seq, time, kind, status, presentation, display_detail, raw_detail
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      ).run(
        'session-1',
        'legacy-inline-1',
        'session-1',
        'user-1',
        215,
        head + 1,
        1_700_000_001_000,
        'diff',
        'completed',
        'Legacy inline diff',
        JSON.stringify(sharedDisplay),
        largeRaw,
      )
    } finally {
      db.close()
    }
    const reopened = createAcpSidecar({ root })
    sidecars.push(reopened)
    const legacyBefore = await reopened.activitySummaryPage!(SessionId('session-1'), head, 10)
    expect(legacyBefore[0]).toMatchObject({
      activityId: 'legacy-inline-1',
      detailDeferred: true,
      detailPaths: ['/work/demo.ts'],
    })
    const mig = reopened.migrateActivityPayloads!({ batchSize: 50 })
    expect(mig.migratedRows).toBeGreaterThanOrEqual(1)
    expect(mig.remainingLegacyRows).toBe(0)
    const legacyAfter = await reopened.activityDetailAtRevision!(SessionId('session-1'), head + 1)
    expect(legacyAfter?.display).toEqual(sharedDisplay)
    expect(legacyAfter?.rawDetail).toBe(largeRaw)
  })

  it('does not leak previous rawDetail or rawDetailRef onto live updates that omit them', async () => {
    const { sidecar } = store()
    const received: Array<{ revisionSeq: number; rawDetail?: string; rawDetailRef?: string }> = []
    sidecar.subscribeActivity(SessionId('session-1'), {}, (row) => {
      received.push({
        revisionSeq: row.revisionSeq,
        ...(row.rawDetail === undefined ? {} : { rawDetail: row.rawDetail }),
        ...(row.rawDetailRef === undefined ? {} : { rawDetailRef: row.rawDetailRef }),
      })
    })
    await sidecar.upsertActivity(
      activity('act-clear-raw', 1_700_000_000_001, {
        status: 'running',
        rawDetail: 'initial raw',
        rawDetailRef: 'ref-1',
      }),
    )
    const updated = await sidecar.upsertActivity(
      activity('act-clear-raw', 1_700_000_000_002, {
        status: 'completed',
      }),
    )
    expect(updated.rawDetail).toBeUndefined()
    expect(updated.rawDetailRef).toBeUndefined()
    expect(received[1]).toEqual({ revisionSeq: 2 })
    const reread = await sidecar.activityDetailAtRevision!(SessionId('session-1'), 2)
    expect(reread?.rawDetail).toBeUndefined()
    expect(reread?.rawDetailRef).toBeUndefined()
  })

  it('enforces bounded payload budget by expiring oldest sessions while preserving contiguous revisions and detailPaths', async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-acp-budget-'))
    roots.push(root)
    let clock = 1_700_000_000_000
    const sidecar = createAcpSidecar({
      root,
      now: () => clock,
      activityMaxPayloadBytes: 2_500,
      activityProtectRecentMs: 10_000,
      activityMaintenanceEveryWrites: 1_000,
    })
    sidecars.push(sidecar)

    const makeUniqueDisplay = (seed: number) => ({
      diffs: [
        {
          path: `/work/file-${String(seed)}.ts`,
          oldText: Array.from({ length: 120 }, (_, i) => `old-${String(seed)}-${String(i)}-${String((i * 7919) % 997)}`).join('\n'),
          newText: Array.from({ length: 120 }, (_, i) => `new-${String(seed)}-${String(i)}-${String((i * 6151) % 991)}`).join('\n'),
        },
      ],
    })

    // Write an old session and a recent protected session.
    await sidecar.upsertActivity({
      ...activity('old-1', clock, {
        dshSessionId: 'session-old',
        ownerDshSessionId: 'session-old',
        status: 'running',
        display: makeUniqueDisplay(1),
      }),
    })
    await sidecar.upsertActivity({
      ...activity('old-1', clock + 1, {
        dshSessionId: 'session-old',
        ownerDshSessionId: 'session-old',
        status: 'completed',
        display: makeUniqueDisplay(2),
      }),
    })

    clock += 60_000 // Advance beyond protectRecentMs
    await sidecar.upsertActivity({
      ...activity('new-1', clock, {
        dshSessionId: 'session-new',
        ownerDshSessionId: 'session-new',
        status: 'completed',
        display: makeUniqueDisplay(3),
      }),
    })

    const result = sidecar.enforceActivityStorageBudget!({ protectSessionId: 'session-new' })
    expect(result.trimmedSessions).toBe(1)
    expect(result.evictedDisplayRows).toBe(2)
    expect(result.removedPayloads).toBeGreaterThanOrEqual(2)
    expect(result.bytesAfter).toBeLessThan(result.bytesBefore)

    // Contiguous revision_seq 1..2 on session-old is strictly preserved, with graceful unavailable display.
    const oldPages = await sidecar.activityPage(SessionId('session-old'), 0, 10)
    expect(oldPages.map((r) => r.revisionSeq)).toEqual([1, 2])
    expect(oldPages[0]?.display).toEqual({ unavailable: 'too-large' })
    expect(oldPages[1]?.display).toEqual({ unavailable: 'too-large' })

    // Protected recent session retains its complete lossless display.
    const recentFull = await sidecar.activityDetailAtRevision!(SessionId('session-new'), 1)
    expect(recentFull?.display?.diffs?.[0]?.path).toBe('/work/file-3.ts')
  })

  it('lists all delegated legacy child projection links beyond the first 200 activities', async () => {
    const { sidecar } = store()
    for (let i = 0; i < 205; i += 1) {
      await sidecar.upsertActivity(activity(`tool-${String(i)}`, 1_700_000_000_000 + i, { status: 'completed' }))
    }
    const rawDelegated = JSON.stringify({
      childConversationId: '11111111-2222-3333-4444-555555555555',
      projectedChildSessionId: 'session-projected-child-206',
      note: 'x'.repeat(1_200),
    })
    await sidecar.upsertActivity(
      activity('anchor:delegated-record:11111111-2222-3333-4444-555555555555', 1_700_000_001_000, {
        kind: 'delegated',
        status: 'completed',
        rawDetail: rawDelegated,
      }),
    )
    const links = await sidecar.listLegacyProjectedChildLinks!(SessionId('session-1'))
    expect(links).toHaveLength(1)
    expect(JSON.parse(links[0]!.rawDetail)).toMatchObject({
      projectedChildSessionId: 'session-projected-child-206',
    })
  })
})

describe('ACP client activity journal cursor', () => {
  const row = (revisionSeq: number, activityId = 'tool-1', status: 'running' | 'completed' = 'running') => ({
    dshSessionId: 'session-1',
    ownerDshSessionId: 'session-1',
    promptAnchorMessageId: 'user-1',
    activityId,
    activitySeq: activityId === 'tool-1' ? 1 : 2,
    revisionSeq,
    time: revisionSeq,
    kind: 'tool' as const,
    status,
    presentation: activityId,
  })

  it('keeps opening state and applies contiguous reconnect revisions', () => {
    const store = new AcpActivityJournalStore()
    store.replace(2, [row(2, 'tool-1', 'running')])
    store.append(row(3, 'tool-1', 'completed'))
    store.append(row(4, 'tool-2'))
    expect(store.values('session-1', 'user-1')).toMatchObject([
      { activityId: 'tool-1', revisionSeq: 3, status: 'completed' },
      { activityId: 'tool-2', revisionSeq: 4, status: 'running' },
    ])
  })

  it('rejects a filtered/non-contiguous page so the caller must repair from its cursor', () => {
    const store = new AcpActivityJournalStore()
    store.replace(2, [])
    expect(() => store.append(row(4))).toThrow('journal gap')
  })
})

function secondRevision(first: { revisionSeq: number }): number {
  return first.revisionSeq + 1
}
