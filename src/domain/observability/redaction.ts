import { createSensitiveFieldMatcher, redactSecretText } from '../../contract/redaction.ts'

export { createSensitiveFieldMatcher, isSensitiveActivityField, redactSecretText } from '../../contract/redaction.ts'

/** Redact an activity's structured payload before it is flattened or clipped for display. */
export function redactActivityValue(input: unknown, maxStringChars = Infinity): unknown {
  const sensitive = createSensitiveFieldMatcher()
  // A tool result may repeat the same text in rawOutput and its ACP content atom.
  // Share only pure text scrubbing within this traversal, never field decisions.
  const texts = new Map<string, string>()
  function redact(value: unknown, depth: number): unknown {
    if (depth > 5) return '[nested value omitted]'
    if (typeof value === 'string') {
      const cached = texts.get(value)
      if (cached !== undefined) return cached
      const text = redactSecretText(value)
      const result = text.length > maxStringChars ? `${text.slice(0, maxStringChars)}… [truncated]` : text
      texts.set(value, result)
      return result
    }
    if (Array.isArray(value)) {
      return value
        .slice(0, 64)
        .map((item, i) => (sensitive(String(i), item, value) ? '[redacted]' : redact(item, depth + 1)))
    }
    if (value === null || typeof value !== 'object') return value
    const result: Record<string, unknown> = Object.create(null)
    for (const [key, item] of Object.entries(value).slice(0, 128)) {
      if (redactSecretText(key) !== key) continue
      result[key] = sensitive(key, item, value) ? '[redacted]' : redact(item, depth + 1)
    }
    return result
  }
  return redact(input, 0)
}
