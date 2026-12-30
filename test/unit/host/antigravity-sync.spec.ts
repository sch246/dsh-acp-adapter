import { appendFile, mkdir, mkdtemp, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AntigravityLiveSubagentWriter } from '../../../src/host/subagent/antigravity-live-writer.ts'
import { AntigravityMainTranscriptSync } from '../../../src/host/subagent/antigravity-main-sync.ts'
import { AntigravitySubagentTracker, SafeJsonlTailer } from '../../../src/host/subagent/antigravity-watcher.ts'
import { createAcpSidecar } from '../../../src/persistence/sidecar.ts'
import { resolveAgyTranscriptPath } from '../../../src/runtime/process/agy-transcript-path.ts'

const tempDirs: string[] = []

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map((d) => rm(d, { recursive: true, force: true })))
})

describe('AntigravityLiveSubagentWriter sessionController fault visibility', () => {
  it('queries ctx.get(sessionController, false), logs failures, and reverts local state for retry', () => {
    const getSpy = vi.fn()
    const warnings: string[] = []
    let failNext = true
    const setExternalObservedRunning = vi.fn((_id, _running) => {
      if (failNext) {
        failNext = false
        throw new Error('controller boom')
      }
    })
    getSpy.mockReturnValue({ setExternalObservedRunning })

    const writer = new AntigravityLiveSubagentWriter({
      ctx: { get: getSpy },
      sidecar: {} as never,
      persistence: {} as never,
      sessions: {
        get: () => undefined,
        prepare: () => {
          throw new Error('unused')
        },
        enter: () => () => undefined,
        announce: () => undefined,
        flush: async () => undefined,
      },
      log: { warn: (msg) => warnings.push(msg) },
    })

    writer.setExternalRunning('session-child-1', true)
    expect(getSpy).toHaveBeenCalledWith('sessionController', false)
    expect(warnings.some((w) => w.includes('controller boom'))).toBe(true)

    // Because local running state was reverted on failure, retrying true invokes controller again.
    writer.setExternalRunning('session-child-1', true)
    expect(setExternalObservedRunning).toHaveBeenCalledTimes(2)
  })

  it('does not commit local running state when ctx.get(sessionController, false) throws', () => {
    const warnings: string[] = []
    let failGet = true
    const setExternalObservedRunning = vi.fn()
    const getSpy = vi.fn(() => {
      if (failGet) {
        failGet = false
        throw new Error('service lookup boom')
      }
      return { setExternalObservedRunning }
    })

    const writer = new AntigravityLiveSubagentWriter({
      ctx: { get: getSpy },
      sidecar: {} as never,
      persistence: {} as never,
      sessions: {
        get: () => undefined,
        prepare: () => {
          throw new Error('unused')
        },
        enter: () => () => undefined,
        announce: () => undefined,
        flush: async () => undefined,
      },
      log: { warn: (msg) => warnings.push(msg) },
    })

    writer.setExternalRunning('session-child-2', true)
    expect(warnings.some((w) => w.includes('service lookup boom'))).toBe(true)
    expect(setExternalObservedRunning).not.toHaveBeenCalled()

    // Local state stayed false after failed lookup, so retrying true calls controller normally.
    writer.setExternalRunning('session-child-2', true)
    expect(setExternalObservedRunning).toHaveBeenCalledWith('session-child-2', true)

    // Subsequent false must also propagate (not short-circuited by stale local state).
    writer.setExternalRunning('session-child-2', false)
    expect(setExternalObservedRunning).toHaveBeenCalledWith('session-child-2', false)
  })
})

describe('SafeJsonlTailer', () => {
  it('reassembles split UTF-8 characters and warns while skipping corrupt JSONL lines', async () => {
    const dir = await makeTempDir('dsh-agy-tailer-')
    const filePath = join(dir, 'transcript.jsonl')
    const warnings: string[] = []
    const tailer = new SafeJsonlTailer(filePath, undefined, (msg) => warnings.push(msg))

    const line1 = Buffer.from(JSON.stringify({ step_index: 0, type: 'USER_INPUT', content: '你好世界' }) + '\n', 'utf8')
    // Split inside a 3-byte UTF-8 character.
    const splitAt = line1.indexOf(Buffer.from('世', 'utf8')) + 1
    await writeFile(filePath, line1.subarray(0, splitAt))
    expect(tailer.poll()).toMatchObject({ changed: false, records: [] })

    await appendFile(filePath, line1.subarray(splitAt))
    await appendFile(filePath, '{not valid json\n')
    await appendFile(filePath, JSON.stringify({ step_index: 1, type: 'PLANNER_RESPONSE', status: 'DONE', content: 'ok' }) + '\n')

    const second = tailer.poll()
    expect(second.changed).toBe(true)
    expect(second.records).toHaveLength(2)
    expect(second.records[0]?.obj).toMatchObject({ step_index: 0, content: '你好世界' })
    expect(second.records[1]?.obj).toMatchObject({ step_index: 1, content: 'ok' })
    expect(warnings.some((w) => w.includes('malformed JSONL line'))).toBe(true)
  })

  it('deduplicates repeated identical non-ENOENT stat errors and re-alerts after recovery', async () => {
    const dir = await makeTempDir('dsh-agy-tailer-dedupe-')
    const blockerFile = join(dir, 'not-a-dir')
    await writeFile(blockerFile, 'file')
    const badPath = join(blockerFile, 'transcript.jsonl')
    const warnings: string[] = []
    const tailer = new SafeJsonlTailer(badPath, undefined, (msg) => warnings.push(msg))

    expect(tailer.hasFileChanged()).toBe(false)
    expect(tailer.hasFileChanged()).toBe(false)
    expect(tailer.poll()).toMatchObject({ changed: false, records: [] })
    expect(warnings.filter((w) => w.includes('failed to stat transcript'))).toHaveLength(1)

    // Replace blocker file with a real directory + transcript file -> clears error state.
    await rm(blockerFile, { force: true })
    const { mkdir } = await import('node:fs/promises')
    await mkdir(blockerFile, { recursive: true })
    await writeFile(badPath, JSON.stringify({ step_index: 0, type: 'USER_INPUT', content: 'ok' }) + '\n')
    expect(tailer.hasFileChanged()).toBe(true)
    expect(tailer.poll().changed).toBe(true)

    // Reintroducing the same ENOTDIR failure must warn again.
    await rm(blockerFile, { recursive: true, force: true })
    await writeFile(blockerFile, 'file')
    expect(tailer.hasFileChanged()).toBe(false)
    expect(warnings.filter((w) => w.includes('failed to stat transcript'))).toHaveLength(2)
  })

  it('evicts cached records while retaining file stat and reloads complete history on subsequent edits', async () => {
    const dir = await makeTempDir('dsh-agy-tailer-evict-')
    const filePath = join(dir, 'transcript.jsonl')
    const fullPath = join(dir, 'transcript_full.jsonl')
    await writeFile(
      filePath,
      JSON.stringify({ step_index: 0, type: 'USER_INPUT', content: 'short', truncated_fields: ['content'] }) + '\n',
      'utf8',
    )
    await writeFile(fullPath, JSON.stringify({ step_index: 0, type: 'USER_INPUT', content: 'full-body' }) + '\n', 'utf8')

    const tailer = new SafeJsonlTailer(filePath, fullPath)
    const first = tailer.poll()
    expect(first.changed).toBe(true)
    expect(first.records[0]?.obj).toMatchObject({ content: 'full-body' })
    expect(tailer.hasCachedRecords()).toBe(true)
    expect(tailer.hasFileChanged()).toBe(false)

    // Evicting memory drops cached records while keeping file stat so unchanged files do not re-poll.
    tailer.evictMemoryCache()
    expect(tailer.hasCachedRecords()).toBe(false)
    expect(tailer.hasFileChanged()).toBe(false)

    // Appending a new step triggers hasFileChanged() and reloads complete history from offset 0.
    await appendFile(
      filePath,
      JSON.stringify({ step_index: 1, type: 'PLANNER_RESPONSE', status: 'DONE', content: 'reply' }) + '\n',
      'utf8',
    )
    expect(tailer.hasFileChanged()).toBe(true)
    const reloaded = tailer.poll()
    expect(reloaded.changed).toBe(true)
    expect(reloaded.records).toHaveLength(2)
    expect(reloaded.records[0]?.obj).toMatchObject({ step_index: 0, content: 'full-body' })
    expect(reloaded.records[1]?.obj).toMatchObject({ step_index: 1, content: 'reply' })

    // Priming stat on a cold tailer avoids reading until the file actually mutates.
    const st = await stat(filePath)
    const cold = new SafeJsonlTailer(filePath, fullPath)
    cold.primeObservedStat({ inode: st.ino, size: st.size, mtimeMs: st.mtimeMs })
    expect(cold.hasCachedRecords()).toBe(false)
    expect(cold.hasFileChanged()).toBe(false)
  })
})

describe('AntigravityMainTranscriptSync', () => {
  it('projects CHECKPOINT and external turn idempotently and logs watermark persistence errors', async () => {
    const brainRoot = await makeTempDir('dsh-agy-brain-')
    const acpId = '11111111-2222-3333-4444-555555555555'
    const dshId = 'dsh-main-1'
    const transcriptPath = resolveAgyTranscriptPath(acpId, brainRoot)!
    const { mkdir } = await import('node:fs/promises')
    const { dirname } = await import('node:path')
    await mkdir(dirname(transcriptPath), { recursive: true })

    const lines = [
      { step_index: 1, type: 'CHECKPOINT', status: 'DONE', content: 'summary compacted' },
      { step_index: 2, type: 'USER_INPUT', status: 'DONE', content: 'external prompt' },
      {
        step_index: 3,
        type: 'PLANNER_RESPONSE',
        status: 'DONE',
        content: 'calling tool',
        tool_calls: [{ name: 'read_file', args: { Path: '"/tmp/a.txt"' } }],
      },
      { step_index: 4, type: 'GENERIC', status: 'DONE', content: 'Created At: 2026-01-01\nfile body' },
      { step_index: 5, type: 'PLANNER_RESPONSE', status: 'DONE', content: 'done reply' },
    ]
    await writeFile(transcriptPath, lines.map((l) => JSON.stringify(l)).join('\n') + '\n', 'utf8')

    const events: Array<{ type: string; seq: number; data: unknown }> = []
    const fakeSession = {
      append(type: string, data: unknown) {
        events.push({ type, seq: events.length, data })
      },
      snapshotEvents() {
        return events
      },
    }
    const flush = vi.fn(async () => undefined)
    const logs: string[] = []
    const watermarkErr = new Error('disk full')
    const sidecar = {
      readAgyMainSyncState: () => undefined,
      writeAgyMainSyncState: () => {
        throw watermarkErr
      },
    }

    const sync = new AntigravityMainTranscriptSync({
      sidecar: sidecar as never,
      sessions: { get: () => fakeSession as never, flush },
      brainRoot,
      profileId: 'antigravity',
      log: (msg) => logs.push(msg),
    })

    const first = await sync.syncSession(dshId, acpId, { syncFromStart: true })
    expect(first).toEqual({ checkpoints: 1, externalTurns: 1, watermark: 5 })
    expect(flush).toHaveBeenCalledTimes(1)
    expect(events.some((e) => e.type === 'tool/call')).toBe(true)
    expect(events.some((e) => e.type === 'tool/result')).toBe(true)
    expect(logs.some((m) => m.includes('disk full'))).toBe(true)

    // Re-running sync must be idempotent even after watermark persistence threw (in-memory watermark + seenIds guard).
    const second = await sync.syncSession(dshId, acpId, { syncFromStart: true })
    expect(second).toEqual({ checkpoints: 0, externalTurns: 0, watermark: 5 })
    expect(flush).toHaveBeenCalledTimes(1)
  })

  it('skips DSH-originated prompts after restart/crash without projecting <USER_REQUEST> context blobs, while still projecting CHECKPOINT and genuine external CLI turns cleanly', async () => {
    const brainRoot = await makeTempDir('dsh-agy-brain-')
    const acpId = '22222222-3333-4444-5555-666666666666'
    const dshId = 'dsh-main-2'
    const transcriptPath = resolveAgyTranscriptPath(acpId, brainRoot)!
    const { mkdir } = await import('node:fs/promises')
    const { dirname } = await import('node:path')
    await mkdir(dirname(transcriptPath), { recursive: true })

    const lines = [
      // Case 1: DSH prompt immediately followed by compaction CHECKPOINT (no PLANNER_RESPONSE before checkpoint)
      {
        step_index: 10,
        type: 'USER_INPUT',
        status: 'DONE',
        content:
          '<USER_REQUEST>\n\nComplete current DSH model context projection. This replaces earlier DSH runtime-context and skill-catalog projections for this ACP session; it does not add tools or permissions:\n\n你好\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-27T23:01:25+08:00.\n</ADDITIONAL_METADATA>',
      },
      { step_index: 11, type: 'CHECKPOINT', status: 'DONE', content: 'compacted summary' },
      // Case 2: DSH prompt + reply already rendered natively in DSH before crash (watermark lagged behind)
      {
        step_index: 12,
        type: 'USER_INPUT',
        status: 'DONE',
        content:
          '<USER_REQUEST>\n\nCurrent DSH tools connection: MCP server dshteam_1c07a995c3937225.\n\n重启了dsh\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-27T23:39:16+08:00.\n</ADDITIONAL_METADATA>',
      },
      { step_index: 13, type: 'PLANNER_RESPONSE', status: 'DONE', content: '收到喵，已经无损恢复' },
      // Case 3: Genuine external agy CLI turn wrapped by AGY in <USER_REQUEST>...</USER_REQUEST>
      {
        step_index: 14,
        type: 'USER_INPUT',
        status: 'DONE',
        content:
          '<USER_REQUEST>\n外部终端里问的问题\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-27T23:45:00+08:00.\n</ADDITIONAL_METADATA>',
      },
      { step_index: 15, type: 'PLANNER_RESPONSE', status: 'DONE', content: '外部终端的回答' },
    ]
    await writeFile(transcriptPath, lines.map((l) => JSON.stringify(l)).join('\n') + '\n', 'utf8')

    // Pre-seed DSH session with the native turn already rendered before crash
    const events: Array<{ type: string; seq: number; data: unknown }> = [
      {
        type: 'user/message',
        seq: 1,
        data: { id: 'native-u1', role: 'user', content: [{ type: 'text', text: '重启了dsh' }], source: { kind: 'user' } },
      },
      {
        type: 'assistant/message',
        seq: 2,
        data: {
          turn: 1,
          step: 1,
          message: { id: 'native-a1', role: 'assistant', content: [{ type: 'text', text: '收到喵，已经无损恢复' }] },
        },
      },
      { type: 'turn/end', seq: 3, data: { turn: 1, reason: { kind: 'stop' } } },
    ]
    const fakeSession = {
      append(type: string, data: unknown) {
        events.push({ type, seq: events.length + 1, data })
      },
      snapshotEvents() {
        return events
      },
    }
    const flush = vi.fn(async () => undefined)
    let persistedWatermark: number | undefined
    const sidecar = {
      readAgyMainSyncState: () =>
        persistedWatermark === undefined
          ? undefined
          : { dshSessionId: dshId, acpSessionId: acpId, lastSyncedStepIndex: persistedWatermark, updatedAt: Date.now() },
      writeAgyMainSyncState: (state: { lastSyncedStepIndex: number }) => {
        persistedWatermark = state.lastSyncedStepIndex
      },
    }

    const sync = new AntigravityMainTranscriptSync({
      sidecar: sidecar as never,
      sessions: { get: () => fakeSession as never, flush },
      brainRoot,
      profileId: 'antigravity',
    })

    const res = await sync.syncSession(dshId, acpId, { syncFromStart: true })
    expect(res).toEqual({ checkpoints: 1, externalTurns: 1, watermark: 15 })

    const extUsers = events.filter(
      (e) => e.type === 'user/message' && String((e.data as { id?: string }).id ?? '').includes(':agy-ext:user:'),
    )
    expect(extUsers).toHaveLength(1)
    expect(((extUsers[0]!.data as { content: Array<{ text: string }> }).content[0]!.text)).toBe('外部终端里问的问题')

    const extAssts = events.filter(
      (e) =>
        e.type === 'assistant/message' &&
        String((e.data as { message?: { id?: string } }).message?.id ?? '').includes(':agy-ext:asst:'),
    )
    expect(extAssts).toHaveLength(1)
    expect(((extAssts[0]!.data as { message: { content: Array<{ text: string }> } }).message.content[0]!.text)).toBe(
      '外部终端的回答',
    )
  })

  it('skips polling and evicts tailer cache for sessions that are not mounted in sessionStore', async () => {
    const brainRoot = await makeTempDir('dsh-agy-main-unmounted-')
    const acpId = '33333333-4444-5555-6666-777777777777'
    const dshId = 'dsh-main-unmounted'
    const transcriptPath = resolveAgyTranscriptPath(acpId, brainRoot)!
    await mkdir(dirname(transcriptPath), { recursive: true })
    await writeFile(
      transcriptPath,
      JSON.stringify({ step_index: 1, type: 'CHECKPOINT', status: 'DONE', content: 'cp' }) + '\n',
      'utf8',
    )

    let mounted = true
    const events: Array<{ type: string; seq: number; data: unknown }> = []
    const fakeSession = {
      append(type: string, data: unknown) {
        events.push({ type, seq: events.length + 1, data })
      },
      snapshotEvents() {
        return events
      },
    }
    const sync = new AntigravityMainTranscriptSync({
      sidecar: {
        readAgyMainSyncState: () => undefined,
        writeAgyMainSyncState: () => undefined,
      } as never,
      sessions: { get: () => (mounted ? (fakeSession as never) : undefined), flush: async () => undefined },
      brainRoot,
      profileId: 'antigravity',
    })

    await sync.syncSession(dshId, acpId, { syncFromStart: true })
    const watchedMap = (sync as unknown as { watched: Map<string, { tailer: SafeJsonlTailer }> }).watched
    expect(watchedMap.get(dshId)?.tailer.hasCachedRecords()).toBe(true)

    // Once session detaches from memory, pollAll evicts its tailer cache and does not re-read.
    mounted = false
    await sync.pollAll()
    expect(watchedMap.get(dshId)?.tailer.hasCachedRecords()).toBe(false)
    sync.dispose()
  })
})

describe('AntigravitySubagentTracker cold bootstrap checkpoint', () => {
  it('skips re-reading settled historical child transcripts whose file stat matches persisted checkpoint', async () => {
    const brainRoot = await makeTempDir('dsh-agy-cold-brain-')
    const sidecarRoot = await makeTempDir('dsh-agy-cold-sidecar-')
    const vendorId = '44444444-5555-6666-7777-888888888888'
    const transcriptPath = resolveAgyTranscriptPath(vendorId, brainRoot)!
    await mkdir(dirname(transcriptPath), { recursive: true })
    await writeFile(
      transcriptPath,
      JSON.stringify({ step_index: 0, type: 'USER_INPUT', content: 'done' }) + '\n',
      'utf8',
    )
    const st = await stat(transcriptPath)
    const sidecar = createAcpSidecar({ root: sidecarRoot })
    try {
      sidecar.upsertLiveSubagentChild({
        vendorChildId: vendorId,
        dshChildSessionId: 'session-cold-child-1',
        parentDshSessionId: 'session-cold-parent-1',
        rootAcpSessionId: '55555555-6666-7777-8888-999999999999',
        profileId: 'antigravity',
        profileKind: 'antigravity',
        label: 'Cold Child',
        transcriptPath,
        state: {
          committedStepIndex: 0,
          turn: 1,
          step: 1,
          turnOpen: false,
          stepOpen: false,
          pendingCalls: [],
          adoptedLegacyPrefix: false,
          catalogPublished: true,
          lastActiveAt: Date.now() - 3_600_000,
          lastStepErrored: false,
          syncedFileInode: st.ino,
          syncedFileSize: st.size,
          syncedFileMtimeMs: Math.trunc(st.mtimeMs),
        },
      })
      const syncSteps = vi.fn(async () => ({ appended: 0, turnOpen: false, running: false }))
      const tracker = new AntigravitySubagentTracker({
        sidecar,
        profileId: 'antigravity',
        liveWriter: { syncSteps } as never,
        brainRoot,
      })
      await tracker.bootstrapFromSidecar()
      expect(syncSteps).not.toHaveBeenCalled()
      tracker.dispose()
    } finally {
      await sidecar.dispose()
    }
  })
})
