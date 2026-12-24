import { appendFile, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AntigravityLiveSubagentWriter } from '../../../src/host/subagent/antigravity-live-writer.ts'
import { AntigravityMainTranscriptSync } from '../../../src/host/subagent/antigravity-main-sync.ts'
import { SafeJsonlTailer } from '../../../src/host/subagent/antigravity-watcher.ts'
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
})
