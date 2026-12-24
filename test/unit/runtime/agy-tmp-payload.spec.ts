import { mkdtemp, readFile, rm, stat, utimes, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { AgySessionPayloadStore, pruneAgyPayloadDir } from '../../../src/runtime/session/agy-tmp-payload.ts'
import {
  resolveAgyFullTranscriptPath,
  resolveAgyTranscriptPath,
} from '../../../src/runtime/process/agy-transcript-path.ts'

const tempDirs: string[] = []

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map((d) => rm(d, { recursive: true, force: true })))
})

describe('agy-transcript-path', () => {
  it('resolves valid UUID transcript paths under the supplied brain root and rejects invalid ids', () => {
    const id = '12345678-1234-1234-1234-123456789abc'
    expect(resolveAgyTranscriptPath(id, '/tmp/brain')).toBe(
      '/tmp/brain/12345678-1234-1234-1234-123456789abc/.system_generated/logs/transcript.jsonl',
    )
    expect(resolveAgyFullTranscriptPath(id, '/tmp/brain')).toBe(
      '/tmp/brain/12345678-1234-1234-1234-123456789abc/.system_generated/logs/transcript_full.jsonl',
    )
    expect(resolveAgyTranscriptPath('../escape', '/tmp/brain')).toBeUndefined()
    expect(resolveAgyFullTranscriptPath('not-a-uuid', '/tmp/brain')).toBeUndefined()
  })
})

describe('AgySessionPayloadStore & pruneAgyPayloadDir', () => {
  it('passes short prompts inline and externalizes oversized UTF-8 text and steer images', async () => {
    const baseDir = await makeTempDir('dsh-agy-payload-test-')
    const store = new AgySessionPayloadStore({
      baseDir,
      promptByteLimit: 120,
      steerByteLimit: 80,
      deleteOnClose: true,
    })

    const short = await store.externalizePromptBlocks([{ type: 'text', text: 'hello world' }])
    expect(short.externalizedFiles).toEqual([])
    expect(short.blocks).toEqual([{ type: 'text', text: 'hello world' }])

    const bigText = '你好世界-'.repeat(40)
    const externalized = await store.externalizePromptBlocks([{ type: 'text', text: bigText }])
    expect(externalized.externalizedFiles).toHaveLength(1)
    const savedPath = externalized.externalizedFiles[0]!
    expect(await readFile(savedPath, 'utf8')).toBe(bigText)
    expect(externalized.blocks[0]).toMatchObject({ type: 'text' })
    expect((externalized.blocks[0] as { text: string }).text).toContain(savedPath)

    const imgBytes = Buffer.from('fake-png-bytes')
    const steer = await store.formatSteerPayload([
      { type: 'text', text: '看这张图' },
      { type: 'image', mimeType: 'image/png', data: imgBytes.toString('base64') },
    ])
    expect(steer.externalizedFiles).toHaveLength(1)
    expect(steer.items).toHaveLength(1)
    expect(steer.items[0]).toMatchObject({ kind: 'steer-image', mimeType: 'image/png', bytes: imgBytes.byteLength })
    expect(steer.text).toContain('read_file')

    await store.close()
    await expect(stat(savedPath)).rejects.toThrow()
  })

  it('prunes expired and over-budget files and reports non-ENOENT directory errors via onWarn', async () => {
    const baseDir = await makeTempDir('dsh-agy-prune-test-')
    const now = 1_000_000
    const oldFile = join(baseDir, 'agy-io-old.txt')
    const new1 = join(baseDir, 'agy-io-new1.txt')
    const new2 = join(baseDir, 'agy-io-new2.txt')
    await writeFile(oldFile, 'old')
    await writeFile(new1, '1111')
    await writeFile(new2, '2222')
    await utimes(oldFile, new Date(now - 20_000), new Date(now - 20_000))
    await utimes(new1, new Date(now - 2_000), new Date(now - 2_000))
    await utimes(new2, new Date(now - 1_000), new Date(now - 1_000))

    await pruneAgyPayloadDir({
      baseDir,
      ttlMs: 5_000,
      maxFiles: 1,
      maxTotalBytes: 1024,
      now: () => now,
      force: true,
    })

    await expect(stat(oldFile)).rejects.toThrow()
    await expect(stat(new1)).rejects.toThrow()
    expect((await stat(new2)).isFile()).toBe(true)

    const notADir = join(baseDir, 'not-a-dir')
    await writeFile(notADir, 'x')
    const warnings: string[] = []
    await pruneAgyPayloadDir({
      baseDir: notADir,
      force: true,
      onWarn: (msg) => warnings.push(msg),
    })
    expect(warnings.some((w) => w.includes('failed to read AGY payload dir'))).toBe(true)
  })
})
