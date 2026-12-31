import type { AcpActivityView } from './remote.ts'

type Identity = Pick<
  AcpActivityView,
  'dshSessionId' | 'ownerDshSessionId' | 'promptAnchorMessageId' | 'activityId' | 'kind'
>

export function sameActivityOwner(left: Identity, right: Identity): boolean {
  return (
    left.dshSessionId === right.dshSessionId &&
    left.ownerDshSessionId === right.ownerDshSessionId &&
    left.promptAnchorMessageId === right.promptAnchorMessageId
  )
}

function toolCallIdOfRoot(row: Identity): string | undefined {
  const anchoredPrefix = `${row.promptAnchorMessageId}:tool:`
  if (row.activityId.startsWith(anchoredPrefix)) return row.activityId.slice(anchoredPrefix.length)
  if (row.activityId.startsWith('tool:')) return row.activityId.slice('tool:'.length)
  return undefined
}

export function toolContentIdentity(row: Identity): { readonly toolCallId: string } | undefined {
  const anchoredPrefix = `${row.promptAnchorMessageId}:`
  const relativeId = row.activityId.startsWith(anchoredPrefix)
    ? row.activityId.slice(anchoredPrefix.length)
    : row.activityId
  const contentPrefix = relativeId.startsWith('part:') ? 'part:' : relativeId.startsWith('tool:') ? 'tool:' : undefined
  if (contentPrefix === undefined) return undefined
  const match = /^([\s\S]*):(0|[1-9]\d*):(diff|terminal|resource|content)$/.exec(relativeId.slice(contentPrefix.length))
  if (match === null) return undefined
  const expectedKind =
    match[3] === 'diff' ? 'diff' : match[3] === 'terminal' ? 'terminal' : match[3] === 'resource' ? 'resource' : 'other'
  return row.kind === expectedKind ? { toolCallId: match[1]! } : undefined
}

/** Both the opening snapshot and Chat must agree which assets have a root in this view. */
export function foldedToolContent(rows: readonly Identity[]): (row: Identity) => boolean {
  const roots = new Map<string, Identity[]>()
  for (const row of rows) {
    if (row.kind !== 'tool') continue
    const id = toolCallIdOfRoot(row)
    if (id === undefined) continue
    const owners = roots.get(id)
    if (owners === undefined) roots.set(id, [row])
    else owners.push(row)
  }
  return (row) => {
    const content = row.kind === 'tool' ? undefined : toolContentIdentity(row)
    return content !== undefined && roots.get(content.toolCallId)?.some((root) => sameActivityOwner(root, row)) === true
  }
}
