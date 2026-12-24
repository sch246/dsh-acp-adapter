/**
 * TTL-managed `/tmp` payload externalizer for Antigravity (`agy`).
 *
 * Avoids AGY's ~192KB UTF-8 truncation boundary without resorting to multi-chunk
 * `injectSteps`, and externalizes mid-turn steered images to local files so AGY
 * can inspect them natively via `read_file`.
 *
 * Files live in a shared TTL directory (`/tmp/dsh-agy-io` by default, 6h TTL)
 * rather than being deleted on session close, so `session/resume` after idle
 * eviction or process restart can still read previously offloaded paths.
 */
import { randomBytes } from 'node:crypto'
import { mkdir, readdir, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import type * as acp from '@agentclientprotocol/sdk'

type AcpContentBlock = acp.ContentBlock

/** Conservative UTF-8 byte cap for inline prompt text (leaves ~42KB headroom below AGY's ~192KB truncation). */
export const AGY_PROMPT_SAFE_UTF8_BYTES = 150 * 1024
/** Conservative UTF-8 byte cap for a single inline Hook steer message (`systemMessage` / `Stop.reason`). */
export const AGY_STEER_SAFE_UTF8_BYTES = 120 * 1024
export const DEFAULT_AGY_PAYLOAD_TTL_MS = 6 * 60 * 60 * 1000
export const DEFAULT_AGY_PAYLOAD_MAX_FILES = 200
export const DEFAULT_AGY_PAYLOAD_MAX_TOTAL_BYTES = 256 * 1024 * 1024
const DEFAULT_PRUNE_INTERVAL_MS = 60_000
const PREVIEW_CHARS = 400
const MANAGED_FILE_PREFIX = 'agy-io-'

const MIME_TO_EXT: Readonly<Record<string, string>> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/jpg': 'jpg',
  'image/webp': 'webp',
  'image/gif': 'gif',
  'image/bmp': 'bmp',
  'image/svg+xml': 'svg',
  'image/heic': 'heic',
  'image/heif': 'heif',
}

const lastPruneAtByDir = new Map<string, number>()

export interface AgyPayloadExternalizedItem {
  readonly kind: 'prompt-text' | 'steer-text' | 'steer-image'
  readonly filePath: string
  readonly bytes: number
  readonly lines?: number
  readonly mimeType?: string
}

export type ExternalizedPayloadItem = AgyPayloadExternalizedItem

export interface PruneAgyPayloadDirOptions {
  readonly baseDir?: string | undefined
  readonly ttlMs?: number | undefined
  readonly maxFiles?: number | undefined
  readonly maxTotalBytes?: number | undefined
  readonly now?: (() => number) | undefined
  readonly force?: boolean | undefined
  readonly onWarn?: ((message: string) => void) | undefined
}

export interface AgySessionPayloadStoreOptions {
  readonly promptByteLimit?: number | undefined
  readonly steerByteLimit?: number | undefined
  readonly baseDir?: string | undefined
  readonly ttlMs?: number | undefined
  readonly maxFiles?: number | undefined
  readonly maxTotalBytes?: number | undefined
  readonly now?: (() => number) | undefined
  readonly deleteOnClose?: boolean | undefined
  readonly onWarn?: ((message: string) => void) | undefined
}

function isEnoentError(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && (error as { code?: unknown }).code === 'ENOENT'
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export type AgyPayloadStoreOptions = AgySessionPayloadStoreOptions

function extForMimeType(mimeType: unknown): string {
  if (typeof mimeType !== 'string') return 'bin'
  const normalized = mimeType.toLowerCase().split(';')[0]!.trim()
  return MIME_TO_EXT[normalized] ?? 'bin'
}

function previewText(text: string, maxChars = PREVIEW_CHARS): string {
  const trimmed = text.trim()
  if (trimmed.length <= maxChars) return trimmed
  return `${trimmed.slice(0, maxChars)}…`
}

export function resolveAgyPayloadDir(overrideDir?: string): string {
  const explicit =
    typeof overrideDir === 'string' && overrideDir.trim().length > 0
      ? overrideDir.trim()
      : process.env.DSH_ACP_AGY_PAYLOAD_DIR?.trim()
  if (explicit) return resolve(explicit)
  return join(tmpdir(), 'dsh-agy-io')
}

export async function pruneAgyPayloadDir(options: PruneAgyPayloadDirOptions = {}): Promise<void> {
  const dir = resolveAgyPayloadDir(options.baseDir)
  const nowMs = typeof options.now === 'function' ? options.now() : Date.now()
  const force = options.force === true
  const prev = lastPruneAtByDir.get(dir) ?? 0
  if (!force && nowMs - prev < DEFAULT_PRUNE_INTERVAL_MS) return
  lastPruneAtByDir.set(dir, nowMs)

  const ttlMs = options.ttlMs ?? DEFAULT_AGY_PAYLOAD_TTL_MS
  const maxFiles = options.maxFiles ?? DEFAULT_AGY_PAYLOAD_MAX_FILES
  const maxTotalBytes = options.maxTotalBytes ?? DEFAULT_AGY_PAYLOAD_MAX_TOTAL_BYTES

  let names: string[]
  try {
    names = await readdir(dir)
  } catch (error) {
    if (!isEnoentError(error)) {
      options.onWarn?.(`dsh-acp: failed to read AGY payload dir ${dir}: ${errorText(error)}`)
    }
    return
  }

  const entries: Array<{ path: string; mtimeMs: number; size: number }> = []
  for (const name of names) {
    if (!name.startsWith(MANAGED_FILE_PREFIX)) continue
    const fullPath = join(dir, name)
    try {
      const st = await stat(fullPath)
      if (!st.isFile()) continue
      entries.push({ path: fullPath, mtimeMs: st.mtimeMs, size: st.size })
    } catch (error) {
      // Disappeared concurrently is expected during pruning; report other I/O errors.
      if (!isEnoentError(error)) {
        options.onWarn?.(`dsh-acp: failed to stat AGY payload file ${fullPath}: ${errorText(error)}`)
      }
    }
  }

  const kept: Array<{ path: string; mtimeMs: number; size: number }> = []
  for (const entry of entries) {
    if (ttlMs >= 0 && nowMs - entry.mtimeMs > ttlMs) {
      await rm(entry.path, { force: true }).catch((error: unknown) => {
        options.onWarn?.(`dsh-acp: failed to remove expired AGY payload file ${entry.path}: ${errorText(error)}`)
      })
      continue
    }
    kept.push(entry)
  }

  // Evict oldest files first if count or total byte budget is exceeded.
  kept.sort((a, b) => b.mtimeMs - a.mtimeMs)
  let totalBytes = 0
  for (let i = 0; i < kept.length; i += 1) {
    const entry = kept[i]!
    if (i >= maxFiles || totalBytes + entry.size > maxTotalBytes) {
      await rm(entry.path, { force: true }).catch((error: unknown) => {
        options.onWarn?.(`dsh-acp: failed to evict AGY payload file ${entry.path}: ${errorText(error)}`)
      })
      continue
    }
    totalBytes += entry.size
  }
}

export class AgySessionPayloadStore {
  private rootDir: string | undefined
  private creating: Promise<string> | undefined
  private seq = 0
  closed = false
  private readonly promptByteLimit: number
  private readonly steerByteLimit: number
  private readonly baseDir: string | undefined
  private readonly ttlMs: number
  private readonly maxFiles: number
  private readonly maxTotalBytes: number
  private readonly now: (() => number) | undefined
  private readonly deleteOnClose: boolean
  private readonly onWarn: ((message: string) => void) | undefined
  private readonly writtenFiles: string[] = []

  constructor(options: AgySessionPayloadStoreOptions = {}) {
    this.promptByteLimit = options.promptByteLimit ?? AGY_PROMPT_SAFE_UTF8_BYTES
    this.steerByteLimit = options.steerByteLimit ?? AGY_STEER_SAFE_UTF8_BYTES
    this.baseDir = options.baseDir
    this.ttlMs = options.ttlMs ?? DEFAULT_AGY_PAYLOAD_TTL_MS
    this.maxFiles = options.maxFiles ?? DEFAULT_AGY_PAYLOAD_MAX_FILES
    this.maxTotalBytes = options.maxTotalBytes ?? DEFAULT_AGY_PAYLOAD_MAX_TOTAL_BYTES
    this.now = options.now
    this.deleteOnClose = options.deleteOnClose === true
    this.onWarn = options.onWarn
  }

  async ensureDir(): Promise<string> {
    if (this.closed) throw new Error('ACP_AGY_PAYLOAD_STORE_CLOSED')
    if (this.rootDir !== undefined) return this.rootDir
    const target = resolveAgyPayloadDir(this.baseDir)
    this.creating ??= mkdir(target, { recursive: true, mode: 0o700 }).then(() => {
      this.rootDir = target
      return target
    })
    return await this.creating
  }

  private uniqueName(prefix: string, ext: string): string {
    this.seq += 1
    const ts = typeof this.now === 'function' ? this.now() : Date.now()
    const nonce = randomBytes(4).toString('hex')
    return `${MANAGED_FILE_PREFIX}${prefix}-${String(ts)}-${String(this.seq)}-${nonce}.${ext}`
  }

  private schedulePrune(): void {
    void pruneAgyPayloadDir({
      baseDir: this.baseDir,
      ttlMs: this.ttlMs,
      maxFiles: this.maxFiles,
      maxTotalBytes: this.maxTotalBytes,
      now: this.now,
      onWarn: this.onWarn,
    }).catch((error: unknown) => {
      this.onWarn?.(`dsh-acp: AGY payload prune failed: ${errorText(error)}`)
    })
  }

  async writeTextFile(prefix: string, text: string): Promise<string> {
    const dir = await this.ensureDir()
    const filePath = join(dir, this.uniqueName(prefix, 'txt'))
    await writeFile(filePath, text, { encoding: 'utf8', mode: 0o600 })
    this.writtenFiles.push(filePath)
    this.schedulePrune()
    return filePath
  }

  async writeBase64Image(
    prefix: string,
    base64Data: string,
    mimeType?: string,
  ): Promise<{ filePath: string; bytes: number; mimeType: string }> {
    const dir = await this.ensureDir()
    const ext = extForMimeType(mimeType)
    const filePath = join(dir, this.uniqueName(prefix, ext))
    const buffer = Buffer.from(base64Data, 'base64')
    await writeFile(filePath, buffer, { mode: 0o600 })
    this.writtenFiles.push(filePath)
    this.schedulePrune()
    return { filePath, bytes: buffer.byteLength, mimeType: mimeType || 'image/png' }
  }

  /**
   * Externalize oversized text blocks in a `session/prompt` payload when the
   * total UTF-8 size across text blocks exceeds `promptByteLimit`.
   * Short prompts pass through unchanged without touching `/tmp`.
   */
  async externalizePromptBlocks(blocks: readonly AcpContentBlock[]): Promise<{
    blocks: AcpContentBlock[]
    externalizedFiles: string[]
    items: AgyPayloadExternalizedItem[]
  }> {
    if (!Array.isArray(blocks) || blocks.length === 0) {
      return { blocks: [...blocks], externalizedFiles: [], items: [] }
    }
    let totalBytes = 0
    const textMeta = blocks.map((block, index) => {
      if (block?.type === 'text' && typeof block.text === 'string') {
        const bytes = Buffer.byteLength(block.text, 'utf8')
        totalBytes += bytes
        return { index, bytes }
      }
      return { index, bytes: 0 }
    })
    if (totalBytes <= this.promptByteLimit) {
      return { blocks: [...blocks], externalizedFiles: [], items: [] }
    }

    // Externalize largest text blocks first until remaining inline text fits comfortably.
    const sorted = [...textMeta]
      .filter((item) => item.bytes > 0)
      .sort((a, b) => b.bytes - a.bytes)
    const toExternalize = new Set<number>()
    let remainingBytes = totalBytes
    for (const item of sorted) {
      if (remainingBytes <= this.promptByteLimit) break
      toExternalize.add(item.index)
      // Each replacement notice is ~500 bytes.
      remainingBytes = Math.max(0, remainingBytes - item.bytes + 600)
    }

    const out: AcpContentBlock[] = []
    const externalizedFiles: string[] = []
    const items: AgyPayloadExternalizedItem[] = []
    for (let i = 0; i < blocks.length; i += 1) {
      const block = blocks[i]!
      if (!toExternalize.has(i) || block?.type !== 'text' || typeof block.text !== 'string') {
        out.push(block)
        continue
      }
      const rawText = block.text
      const bytes = Buffer.byteLength(rawText, 'utf8')
      const lines = rawText.split('\n').length
      const filePath = await this.writeTextFile(`prompt-${String(i)}`, rawText)
      externalizedFiles.push(filePath)
      items.push({ kind: 'prompt-text', filePath, bytes, lines })
      out.push({
        type: 'text',
        text: [
          `[DSH 长文本已安全落盘以避免 ~192KB 截断]`,
          `- 路径: ${filePath}`,
          `- 大小: ${bytes} UTF-8 字节 (${lines} 行)`,
          `- 读取方式: 请直接调用 read_file 读取上述绝对路径获取完整原文。`,
          `- 开头预览:\n${previewText(rawText)}`,
        ].join('\n'),
      })
    }
    return { blocks: out, externalizedFiles, items }
  }

  /**
   * Convert mid-turn steer ACP blocks (text + optional base64 images) into one
   * compact, UTF-8-safe text payload suitable for `PreInvocation.systemMessage`
   * or `Stop.reason`. Any image is saved to `/tmp`; oversized text is also saved
   * to `/tmp` with a short summary + path for `read_file`.
   */
  async formatSteerPayload(blocks: readonly AcpContentBlock[]): Promise<{
    text: string
    externalizedFiles: string[]
    items: AgyPayloadExternalizedItem[]
  }> {
    const textParts: string[] = []
    const imageNotices: string[] = []
    const externalizedFiles: string[] = []
    const items: AgyPayloadExternalizedItem[] = []

    for (let i = 0; i < blocks.length; i += 1) {
      const block = blocks[i]
      if (!block || typeof block !== 'object') continue
      if (block.type === 'text' && typeof block.text === 'string') {
        if (block.text.length > 0) textParts.push(block.text)
        continue
      }
      if (block.type === 'image' && typeof block.data === 'string') {
        const saved = await this.writeBase64Image(`steer-img-${String(i)}`, block.data, block.mimeType)
        externalizedFiles.push(saved.filePath)
        items.push({
          kind: 'steer-image',
          filePath: saved.filePath,
          bytes: saved.bytes,
          mimeType: saved.mimeType,
        })
        imageNotices.push(
          `[附带图片 #${String(imageNotices.length + 1)}: ${saved.filePath} (${saved.mimeType}, ${String(saved.bytes)} bytes) — 请调用 read_file 查看]`,
        )
        continue
      }
    }

    const combinedText = textParts.join('\n\n').trim()
    const combinedBytes = Buffer.byteLength(combinedText, 'utf8')
    let body: string
    if (combinedBytes > this.steerByteLimit) {
      const filePath = await this.writeTextFile('steer-text', combinedText)
      externalizedFiles.push(filePath)
      const lines = combinedText.split('\n').length
      items.push({ kind: 'steer-text', filePath, bytes: combinedBytes, lines })
      body = [
        `[用户中途插话内容较长，已安全落盘以避免截断]`,
        `- 路径: ${filePath}`,
        `- 大小: ${combinedBytes} UTF-8 字节 (${lines} 行)`,
        `- 请调用 read_file 读取完整插话内容后再继续。`,
        `- 开头预览:\n${previewText(combinedText)}`,
      ].join('\n')
    } else {
      body = combinedText
    }

    const sections = ['[用户中途插话 / Mid-Turn Steer]', ...(body.length > 0 ? [body] : []), ...imageNotices]
    return {
      text: sections.join('\n\n'),
      externalizedFiles,
      items,
    }
  }

  async close(): Promise<void> {
    this.closed = true
    this.rootDir = undefined
    this.creating = undefined
    if (this.deleteOnClose && this.writtenFiles.length > 0) {
      const files = this.writtenFiles.splice(0)
      await Promise.all(
        files.map((filePath) =>
          rm(filePath, { force: true }).catch((error: unknown) => {
            this.onWarn?.(`dsh-acp: failed to delete AGY payload file on close ${filePath}: ${errorText(error)}`)
          }),
        ),
      )
    }
  }
}
