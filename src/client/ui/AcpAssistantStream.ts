import {
  createContext,
  createElement as h,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react'
import type { ComponentType, ReactNode } from 'react'
import type { Context } from '@deepseek-ai/cordis'
import type { ObservableSnapshot } from '@deepseek-ai/dsh-client-store'
import type { StoredEntry, PropsRenderFactories } from '@deepseek-ai/dsh-client-ui-slots'
import type {
  ChatSnapshot,
  ChatViewSlotProps,
  ChatNodeViewProps,
  ChatConversationViewNode,
} from '@deepseek-ai/dsh-client-ui-chat/client'
import type {
  ConversationGroupDefinition,
  ConversationViewDefinition,
  ConversationGroupData,
  GroupSnapshot,
  GroupKey,
} from '@deepseek-ai/dsh-client-ui-conversation/client'
import {
  ActivityRow,
  detailValue,
  isAgySubagentLiveRow,
  visibleActivityRows,
  activityJournalSessionId,
  renderNativeActivityTool,
} from './AcpActivityNode.ts'
import type { ActivityNodeProps, ActivityPresentationRow } from './AcpActivityNode.ts'
import type { AcpActivityView } from '../data/acp-remote.ts'
import type { AcpActivityJournalHub } from '../data/activity-journal.ts'
import { mountNativeEntry, type EntryProps } from './native-tool-renderer.ts'
import { nativeHeaderViewRegistration, ownsNativeHeaderViews } from './native-header-views.ts'
import type { AcpAuditViewVisibility } from './audit-view-visibility.ts'
export { uniqueViewTabs } from './native-header-views.ts'
import { ActivityAnchorSubscriptions } from './activity-anchor-subscriptions.ts'
import {
  activityData,
  activityWindowKey,
  normalizeAcpChatNodes,
  type ActivityWindow,
  type AcpNormalizationCacheEntry,
} from './acp-chat-normalization.ts'
export { activityBoundaries, finalAnswerStart } from './acp-chat-normalization.ts'

type Dependencies = Pick<
  ActivityNodeProps,
  'journalHub' | 't' | 'onOpenProjectedChild' | 'onOpenSwarmBoard' | 'jsonStringWrapping'
> & {
  readonly forkAt?: (sessionId: string, seq: number) => void
  readonly auditVisibility?: AcpAuditViewVisibility
}
type NativeChatProps = ChatViewSlotProps & PropsRenderFactories

class SnapshotSource<T> {
  private value: T
  private listeners = new Set<() => void>()

  constructor(value: T) {
    this.value = value
  }

  readonly getSnapshot = (): T => this.value
  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  set(value: T): boolean {
    if (Object.is(this.value, value)) return false
    this.value = value
    return true
  }

  publish(): void {
    for (const listener of this.listeners) listener()
  }
}

export interface ChatProjection {
  readonly view: ConversationViewDefinition<ChatConversationViewNode, ChatSnapshot>
  readonly group: ConversationGroupDefinition | undefined
  readonly builder: ReturnType<ConversationViewDefinition<ChatConversationViewNode, ChatSnapshot>['create']>
  readonly chatSource: SnapshotSource<ChatSnapshot>
  readonly groupRevision: SnapshotSource<number>
  readonly snapshots: Map<GroupKey, GroupSnapshot<ConversationGroupData<'chat'>>>
  readonly groupSources: Map<GroupKey, SnapshotSource<GroupSnapshot<ConversationGroupData<'chat'>> | undefined>>
  groupedView: {
    readonly entries: readonly unknown[]
    groupSource(key: GroupKey): SnapshotSource<GroupSnapshot<ConversationGroupData<'chat'>> | undefined>
  }
  initial: boolean
  groupState: unknown
  groupedEntries: readonly unknown[] | undefined
  nodes: Map<string, ChatConversationViewNode>
  timeline: ChatSnapshot['timeline'] | undefined
  dirtySources: Set<SnapshotSource<unknown>>
  normalizationCache: Map<string, AcpNormalizationCacheEntry>
}

function groupSource(projection: ChatProjection, key: GroupKey) {
  let source = projection.groupSources.get(key)
  if (source === undefined) {
    source = new SnapshotSource(projection.snapshots.get(key))
    projection.groupSources.set(key, source)
  }
  return source
}

function constantSource<T>(value: T): ObservableSnapshot<T> {
  return { getSnapshot: () => value, subscribe: () => () => {} }
}

const emptyChatSource = constantSource(null as unknown as ChatSnapshot)
const emptyNodeSource = constantSource<ChatConversationViewNode | undefined>(undefined)
const emptyProcessSource = constantSource<unknown>(undefined)
const emptyBottomSource = constantSource(false)
const emptyGroupSource = constantSource<GroupSnapshot<ConversationGroupData<'chat'>> | undefined>(undefined)
const emptyGroupRevisionSource = constantSource(0)

interface ProjectionBinding {
  readonly projectionRef: { readonly current: ChatProjection | undefined }
  readonly projectionModeSource: ObservableSnapshot<number>
}

// One binding per rendered Chat view, including two viewports of the same Session.
// Native flow entries inject their own sources, so root prop overrides alone do
// not reach their keyed rows. Context crosses the complete native slot tree.
const ProjectionContext = createContext<ProjectionBinding | undefined>(undefined)
const emptyProjectionBinding: ProjectionBinding = {
  projectionRef: { current: undefined },
  projectionModeSource: emptyGroupRevisionSource,
}

export interface ChatProjectionChange {
  readonly nodes: ChatConversationViewNode[]
  readonly upserts: ChatConversationViewNode[]
  readonly replace: boolean
  readonly changed: boolean
  readonly timeline: ChatSnapshot['timeline']
  readonly normalizationCache: Map<string, AcpNormalizationCacheEntry>
}

export function createChatProjection(
  view: ConversationViewDefinition,
  group: ConversationGroupDefinition | undefined,
): ChatProjection {
  const typedView = view as ConversationViewDefinition<ChatConversationViewNode, ChatSnapshot>
  const builder = typedView.create()
  const projection: ChatProjection = {
    view: typedView,
    group,
    builder,
    chatSource: new SnapshotSource(builder.empty),
    groupRevision: new SnapshotSource(0),
    snapshots: new Map(),
    groupSources: new Map(),
    groupedView: undefined as never,
    initial: true,
    groupState: group?.create(),
    groupedEntries: undefined,
    nodes: new Map(),
    timeline: undefined,
    dirtySources: new Set(),
    normalizationCache: new Map(),
  }
  projection.groupedView = {
    get entries() {
      return projection.groupedEntries ?? []
    },
    groupSource: (key) => groupSource(projection, key),
  }
  return projection
}

/** Render-phase work is pure; builder and group mutation happens after commit. */
export function stageChatProjection(
  projection: ChatProjection,
  original: ChatSnapshot,
  windows: ReadonlyMap<string, ActivityWindow>,
  fallbackSessionId?: string,
): ChatProjectionChange {
  const normalizationCache = new Map(projection.normalizationCache)
  const nodes = [
    ...normalizeAcpChatNodes(original.nodes.values(), windows, normalizationCache, projection.nodes, fallbackSessionId),
  ]
  const nextNodes = new Map(nodes.map((node) => [node.key, node]))
  const upserts = nodes.filter((node) => projection.nodes.get(node.key) !== node)
  const removed = [...projection.nodes.keys()].some((key) => !nextNodes.has(key))
  return {
    nodes,
    upserts,
    replace: projection.initial || removed,
    changed: projection.initial || removed || upserts.length > 0 || projection.timeline !== original.timeline,
    timeline: original.timeline,
    normalizationCache,
  }
}

export function commitChatProjection(projection: ChatProjection, change: ChatProjectionChange): void {
  projection.normalizationCache = change.normalizationCache
  if (!change.changed) return
  let chat: ChatSnapshot
  if (change.replace) {
    chat = projection.builder.replace({ nodes: change.nodes, timeline: change.timeline })
  } else if (change.upserts.length > 0 || projection.timeline !== change.timeline) {
    chat = projection.builder.apply({ upserts: change.upserts, timeline: change.timeline })
  } else chat = projection.chatSource.getSnapshot()
  projection.initial = false
  projection.nodes = new Map(change.nodes.map((node) => [node.key, node]))
  projection.timeline = change.timeline
  const dirty = projection.chatSource.set(chat)
  let groupsChanged = false
  const removedSourceKeys: GroupKey[] = []
  const input = projection.builder.groupInput?.()
  const state = projection.groupState
  const updatedState =
    projection.group !== undefined && input !== undefined ? projection.group.update({ state }, input) : state
  if (projection.group !== undefined && input !== undefined) {
    projection.groupState = updatedState
    const update = projection.group.buildGroups({ state: updatedState })
    if (update !== null && update !== undefined) {
      groupsChanged = true
      if (update.groups.kind === 'replace') {
        for (const key of projection.snapshots.keys()) projection.snapshots.delete(key)
        for (const snapshot of update.groups.snapshots)
          projection.snapshots.set(snapshot.key, snapshot as GroupSnapshot<ConversationGroupData<'chat'>>)
      } else {
        for (const key of update.groups.removes) projection.snapshots.delete(key)
        for (const snapshot of update.groups.upserts)
          projection.snapshots.set(snapshot.key, snapshot as GroupSnapshot<ConversationGroupData<'chat'>>)
      }
      if (update.entries !== undefined) projection.groupedEntries = update.entries
      for (const [key, source] of projection.groupSources) {
        if (source.set(projection.snapshots.get(key))) projection.dirtySources.add(source as SnapshotSource<unknown>)
        if (!projection.snapshots.has(key)) removedSourceKeys.push(key)
      }
      for (const key of projection.snapshots.keys()) groupSource(projection, key)
    }
  }
  projection.builder.publish?.()
  if (dirty) projection.chatSource.publish()
  for (const source of projection.dirtySources) source.publish()
  projection.dirtySources.clear()
  for (const key of removedSourceKeys) projection.groupSources.delete(key)
  if (groupsChanged) {
    projection.groupRevision.set(projection.groupRevision.getSnapshot() + 1)
    projection.groupRevision.publish()
  }
}

declare module '@deepseek-ai/dsh-client-ui-chat/client' {
  interface ChatNodeDataMap {
    'acp-inline-activity': ActivityPresentationRow
  }
}

function NormalizedChat({
  Native,
  props,
  ctx,
  dependencies,
}: {
  Native: ComponentType<EntryProps>
  props: NativeChatProps
  ctx: Context
  dependencies: Dependencies
}): ReactNode {
  const selectedChat = props.useChat(
    (value) => ({ nodes: value.nodes.values(), timeline: value.timeline }),
    (left, right) => left.nodes === right.nodes && left.timeline === right.timeline,
  )
  const original = useMemo(
    () => ({ nodes: { values: () => selectedChat.nodes }, timeline: selectedChat.timeline }) as ChatSnapshot,
    [selectedChat.nodes, selectedChat.timeline],
  )
  const [windows, setWindows] = useState<ReadonlyMap<string, ActivityWindow>>(new Map())
  const projectionRef = useRef<ChatProjection | undefined>(undefined)
  const projectionModeRef = useRef<SnapshotSource<number> | undefined>(undefined)
  if (projectionModeRef.current === undefined) projectionModeRef.current = new SnapshotSource(0)
  const projectionModeSource = projectionModeRef.current
  const subscriptionsRef = useRef<ActivityAnchorSubscriptions | undefined>(undefined)
  if (subscriptionsRef.current === undefined) subscriptionsRef.current = new ActivityAnchorSubscriptions()
  const subscriptions = subscriptionsRef.current
  const anchors = new Map(
    original.nodes.values().flatMap((node) => {
      const data = activityData(node)
      return data === undefined ? [] : [[activityWindowKey(data, props.sessionId), data] as const]
    }),
  )
  const signature = JSON.stringify(
    [...anchors].map(([key, data]) => [key, data.ownerDshSessionId, data.promptAnchorMessageId]),
  )
  useEffect(() => {
    const activeKeys = new Set(anchors.keys())
    setWindows((current) => {
      const next = new Map([...current].filter(([key]) => activeKeys.has(key)))
      return next.size === current.size ? current : next
    })
    subscriptions.reconcile(
      dependencies.journalHub,
      props.sessionId,
      dependencies,
      [...anchors].map(([key, data]) => ({
        key,
        ownerDshSessionId: activityJournalSessionId(data, props.sessionId),
        promptAnchorMessageId: data.promptAnchorMessageId,
      })),
      (key, handle) => {
        const rows = handle.snapshot()
        setWindows((current) => {
          const nextWindow = {
            rows: visibleActivityRows(rows),
            unavailable: !handle.ready() || handle.error() !== undefined,
          }
          const previous = current.get(key)
          if (
            previous !== undefined &&
            previous.unavailable === nextWindow.unavailable &&
            previous.rows.length === nextWindow.rows.length &&
            previous.rows.every((row, index) => row === nextWindow.rows[index])
          )
            return current
          const next = new Map([...current].filter(([activeKey]) => activeKeys.has(activeKey)))
          next.set(key, nextWindow)
          return next
        })
      },
    )
  }, [signature, props.sessionId, dependencies, subscriptions])
  useEffect(() => () => subscriptions.dispose(), [subscriptions])
  const visibleWindows = useMemo(() => new Map([...windows].filter(([key]) => anchors.has(key))), [windows, signature])
  const view = ctx.uiConversation.views.entries().find((value) => value.target === 'chat')
  const group = ctx.uiConversation.groups.forTarget('chat')
  const hasAcp =
    view !== undefined &&
    [...anchors].some(([key, data]) => {
      if (!data.historicalLookup) return true
      const window = visibleWindows.get(key)
      return window !== undefined && !window.unavailable && window.rows.length > 0
    })
  const committedProjection = projectionRef.current
  const projection = !hasAcp
    ? undefined
    : committedProjection?.view === view && committedProjection.group === group
      ? committedProjection
      : createChatProjection(view!, group)
  const change = useMemo(
    () =>
      projection === undefined ? undefined : stageChatProjection(projection, original, visibleWindows, props.sessionId),
    [projection, original, visibleWindows, props.sessionId],
  )
  useLayoutEffect(() => {
    if (projection !== undefined && change !== undefined) commitChatProjection(projection, change)
    if (projectionRef.current !== projection) {
      projectionRef.current = projection
      projectionModeSource.set(projectionModeSource.getSnapshot() + 1)
      projectionModeSource.publish()
    }
  }, [projection, change, props])
  const binding = useMemo(() => ({ projectionRef, projectionModeSource }), [])
  const adapters = useProjectedChatHooks(props, binding)
  // Native history rows memoize their flow owner, including forkAt. A journal
  // update must not replace that owner for every already committed reply.
  const forkAt = useMemo(() => {
    const fork = dependencies.forkAt
    const sessionId = props.sessionId
    return fork === undefined ? undefined : (seq: number) => fork(sessionId, seq)
  }, [dependencies.forkAt, props.sessionId])
  return h(
    ProjectionContext.Provider,
    { value: binding },
    h(Native, {
      ...props,
      ...adapters,
      ...(hasAcp && forkAt !== undefined && [...anchors.values()].some((data) => !data.historicalLookup)
        ? { forkAt }
        : {}),
    } as unknown as EntryProps),
  )
}

/** Replace only Session data hooks; native viewport behavior stays on the flow. */
function useProjectedChatHooks(props: NativeChatProps, { projectionRef, projectionModeSource }: ProjectionBinding) {
  const nativePropsRef = useRef(props)
  useLayoutEffect(() => {
    nativePropsRef.current = props
  }, [props])
  return useMemo(() => {
    const useChat = (
      selector: (snapshot: ChatSnapshot) => unknown,
      equal?: (left: unknown, right: unknown) => boolean,
    ) => {
      const native = nativePropsRef.current.useChat(
        (snapshot) => selector(projectionRef.current?.chatSource.getSnapshot() ?? snapshot),
        equal,
      )
      useSyncExternalStore(projectionModeSource.subscribe, projectionModeSource.getSnapshot)
      const current = projectionRef.current
      const source = current?.chatSource ?? emptyChatSource
      const snapshot = useSyncExternalStore(source.subscribe, source.getSnapshot)
      return current === undefined ? native : selector(snapshot)
    }
    const useConversation = (
      selector: (snapshot: unknown) => unknown,
      equal?: (left: unknown, right: unknown) => boolean,
    ) => {
      void equal
      const base = nativePropsRef.current.useConversation((snapshot: unknown) => snapshot)
      useSyncExternalStore(projectionModeSource.subscribe, projectionModeSource.getSnapshot)
      const current = projectionRef.current
      const chatSource = current?.chatSource ?? emptyChatSource
      const chatSnapshot = useSyncExternalStore(chatSource.subscribe, chatSource.getSnapshot)
      const groupRevision = current?.groupRevision ?? emptyGroupRevisionSource
      const groupsSnapshot = useSyncExternalStore(groupRevision.subscribe, groupRevision.getSnapshot)
      const conversation = useMemo(() => {
        const active = current
        const conversation = base as {
          readonly views: { get(target: 'chat'): unknown; grouped(target: string): unknown }
        }
        if (active === undefined || base == null) return base
        void chatSnapshot
        void groupsSnapshot
        return {
          ...conversation,
          views: {
            ...conversation.views,
            get: (target: string) =>
              target === 'chat' ? active.chatSource.getSnapshot() : conversation.views.get(target as 'chat'),
            grouped: (target: string) =>
              target === 'chat'
                ? active.group === undefined
                  ? undefined
                  : active.groupedView
                : conversation.views.grouped(target),
          },
        }
      }, [base, current, chatSnapshot, groupsSnapshot])
      return conversation == null ? conversation : selector(conversation)
    }
    const useChatNode = (key: string, selector?: (node: ChatConversationViewNode | undefined) => unknown) => {
      const nativeSelector =
        selector === undefined
          ? undefined
          : (node: ChatConversationViewNode | undefined) => {
              const current = projectionRef.current
              return selector(current === undefined ? node : current.chatSource.getSnapshot().nodes.get(key))
            }
      const native = nativePropsRef.current.useChatNode(key, nativeSelector as never)
      useSyncExternalStore(projectionModeSource.subscribe, projectionModeSource.getSnapshot)
      const current = projectionRef.current
      const source = current?.chatSource.getSnapshot().nodes.source(key) ?? emptyNodeSource
      const value = useSyncExternalStore(source.subscribe, source.getSnapshot)
      return current === undefined ? native : selector === undefined ? value : selector(value)
    }
    const useChatNodeProcess = (key: string, selector?: (value: unknown) => unknown) => {
      const nativeSelector =
        selector === undefined
          ? undefined
          : (value: unknown) => {
              const current = projectionRef.current
              return selector(
                current === undefined ? value : current.chatSource.getSnapshot().nodes.processSource(key).getSnapshot(),
              )
            }
      const native = nativePropsRef.current.useChatNodeProcess(key, nativeSelector as never)
      useSyncExternalStore(projectionModeSource.subscribe, projectionModeSource.getSnapshot)
      const current = projectionRef.current
      const source = current?.chatSource.getSnapshot().nodes.processSource(key) ?? emptyProcessSource
      const value = useSyncExternalStore(source.subscribe, source.getSnapshot)
      return current === undefined ? native : selector === undefined ? value : selector(value)
    }
    const useChatGroup = (key: string, selector?: (value: unknown) => unknown) => {
      const nativeSelector =
        selector === undefined
          ? undefined
          : (value: unknown) => {
              const current = projectionRef.current
              return selector(
                current === undefined ? value : current.groupedView.groupSource(key as GroupKey).getSnapshot(),
              )
            }
      const native = nativePropsRef.current.useChatGroup(key, nativeSelector as never)
      useSyncExternalStore(projectionModeSource.subscribe, projectionModeSource.getSnapshot)
      const source = projectionRef.current?.groupedView.groupSource(key as GroupKey) ?? emptyGroupSource
      const value = useSyncExternalStore(source.subscribe, source.getSnapshot)
      return projectionRef.current === undefined ? native : selector === undefined ? value : selector(value)
    }
    const useChatNodeBottom = (key: string) => {
      const native = nativePropsRef.current.useChatNodeBottom(key)
      useSyncExternalStore(projectionModeSource.subscribe, projectionModeSource.getSnapshot)
      const source = projectionRef.current?.chatSource.getSnapshot().nodes.bottomSource(key) ?? emptyBottomSource
      const value = useSyncExternalStore(source.subscribe, source.getSnapshot)
      return projectionRef.current === undefined ? native : value
    }
    return { useChat, useConversation, useChatNode, useChatNodeBottom, useChatNodeProcess, useChatGroup }
  }, [projectionRef, projectionModeSource])
}

function NormalizedChatFlow({ Native, props }: { Native: ComponentType<EntryProps>; props: EntryProps }): ReactNode {
  const binding = useContext(ProjectionContext) ?? emptyProjectionBinding
  // Subscribe at the bridge as well as in keyed hooks: the first projection is
  // committed after render, and may not change the flow's owner entries.
  useSyncExternalStore(binding.projectionModeSource.subscribe, binding.projectionModeSource.getSnapshot)
  const adapters = useProjectedChatHooks(props as unknown as NativeChatProps, binding)
  return h(Native, { ...props, ...adapters })
}

/** Shadow a native entry through the public slot API, preserving its full tree. */
function composeSlot(
  ctx: Context,
  name: string,
  select: (entry: StoredEntry) => boolean,
  wrap: (Native: ComponentType<EntryProps>, props: EntryProps) => ReactNode,
  registration?: (entry: StoredEntry) => Record<string, unknown>,
  wrapChild?: (entry: StoredEntry, Native: ComponentType<EntryProps>, props: EntryProps) => ReactNode,
): void {
  ctx.slots.inject(name as never, () => {
    let current: StoredEntry | undefined
    let release: (() => void) | undefined
    const sync = (): void => {
      const next = ctx.slots
        .entries(name as never)
        .find((entry) => entry.registrant !== 'acp-chat-normalization' && select(entry))
      if (next === current) return
      const oldRelease = release
      release = undefined
      current = next
      oldRelease?.()
      if (next !== undefined)
        release = mountNativeEntry(ctx, next, name, {
          registration: {
            priority: (next.options.priority ?? 0) - 1,
            registrant: 'acp-chat-normalization',
            ...registration?.(next),
          },
          wrap,
          ...(wrapChild === undefined ? {} : { wrapChild }),
        })
    }
    const unsubscribe = ctx.slots.subscribe(name as never, sync)
    sync()
    return () => {
      unsubscribe()
      release?.()
    }
  })
}

const AGY_LIVE_CATALOG_PREFIX = 'agy-live:'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

interface AgyLiveItem {
  readonly row: AcpActivityView
  readonly detail: Record<string, unknown>
  readonly virtualId: string
}

function foldAgyLiveItems(liveItems: readonly AgyLiveItem[]): AgyLiveItem[] {
  const byKey = new Map<string, AgyLiveItem>()
  for (const item of liveItems) {
    const cid =
      typeof item.detail.childConversationId === 'string' && item.detail.childConversationId.length > 0
        ? item.detail.childConversationId
        : undefined
    const key = cid ?? item.virtualId
    const prev = byKey.get(key)
    if (prev === undefined) {
      byKey.set(key, item)
      continue
    }
    const projectedChildSessionId =
      typeof item.detail.projectedChildSessionId === 'string'
        ? item.detail.projectedChildSessionId
        : prev.detail.projectedChildSessionId
    const role =
      typeof item.detail.role === 'string' &&
      item.detail.role.length > 0 &&
      item.detail.role !== 'Antigravity 子代理'
        ? item.detail.role
        : prev.detail.role
    const transcriptPath =
      typeof item.detail.transcriptPath === 'string' && item.detail.transcriptPath.length > 0
        ? item.detail.transcriptPath
        : prev.detail.transcriptPath
    byKey.set(key, {
      row: item.row,
      virtualId: prev.virtualId,
      detail: {
        ...item.detail,
        ...(projectedChildSessionId === undefined ? {} : { projectedChildSessionId }),
        ...(role === undefined ? {} : { role }),
        ...(transcriptPath === undefined ? {} : { transcriptPath }),
      },
    })
  }
  return [...byKey.values()]
}

function buildAgySummary(id: string, role: string, row: AcpActivityView, detail: Record<string, unknown>) {
  const running = row.status === 'running'
  const usage = isRecord(detail.usage) ? detail.usage : undefined
  const startedAt = typeof detail.startedAt === 'number' ? detail.startedAt : row.time
  const endedAt =
    typeof detail.completedAt === 'number'
      ? detail.completedAt
      : typeof detail.updatedAt === 'number'
        ? detail.updatedAt
        : Date.now()
  return {
    id,
    title: role,
    running,
    origin: 'subagent',
    projectionValues: {
      ...(usage === undefined
        ? {}
        : {
            tokenUsage: {
              uncachedInputTokens: typeof usage.inputTokens === 'number' ? usage.inputTokens : 0,
              outputTokens: typeof usage.outputTokens === 'number' ? usage.outputTokens : 0,
              cacheReadTokens: typeof usage.cacheReadTokens === 'number' ? usage.cacheReadTokens : 0,
              cacheWriteTokens: 0,
            },
          }),
      subagentTiming: running
        ? {
            settledMs: 0,
            active: {
              since: startedAt,
              through: typeof detail.updatedAt === 'number' ? detail.updatedAt : startedAt,
            },
            lastTurnCompleted: false,
          }
        : {
            settledMs: Math.max(0, endedAt - startedAt),
            lastTurnCompleted: row.status === 'completed',
          },
    },
  }
}

function mergeAgyLiveSessionsState(
  raw: Record<string, unknown>,
  sessionId: string,
  liveItems: readonly AgyLiveItem[],
): Record<string, unknown> {
  if (liveItems.length === 0) return raw
  const folded = foldAgyLiveItems(liveItems)
  const projectionsBySession = (raw.projectionsBySession as Record<string, Record<string, unknown>> | undefined) ?? {}
  const existingProj = projectionsBySession[sessionId]
  const existingValues = (existingProj?.values as Record<string, unknown> | undefined) ?? {}
  const existingEntries = Array.isArray(existingValues.subagentCatalog)
    ? (existingValues.subagentCatalog as Record<string, unknown>[])
    : []
  const existingMap = new Map(existingEntries.map((item, idx) => [String(item.id), idx]))
  const nextEntries = [...existingEntries]
  const extraById: Record<string, unknown> = {}
  const rawById = (raw.byId as Record<string, Record<string, unknown>> | undefined) ?? {}
  let mutated = false
  for (const { row, detail, virtualId } of folded) {
    const running = row.status === 'running'
    const stepCount = typeof detail.stepCount === 'number' ? detail.stepCount : 0
    const curAct =
      typeof detail.currentActivity === 'string' && detail.currentActivity.length > 0
        ? detail.currentActivity
        : stepCount > 0
          ? `${stepCount} 步`
          : '运行中'
    const role = typeof detail.role === 'string' && detail.role.length > 0 ? detail.role : row.presentation
    const projId = typeof detail.projectedChildSessionId === 'string' ? detail.projectedChildSessionId : undefined
    if (projId !== undefined && existingMap.has(projId)) {
      if (running) {
        const idx = existingMap.get(projId)!
        const existingEntry = nextEntries[idx]!
        const label = (typeof existingEntry.label === 'string' && existingEntry.label) || role
        nextEntries[idx] = {
          ...existingEntry,
          mode: 'continuable',
          name: curAct,
          label,
        }
        extraById[projId] = {
          ...(rawById[projId] ?? {}),
          ...buildAgySummary(projId, label, row, detail),
        }
        mutated = true
      }
      continue
    }
    nextEntries.push({
      id: virtualId,
      mode: 'continuable',
      name: curAct,
      label: role,
      createdAt: typeof detail.startedAt === 'number' ? detail.startedAt : row.time,
    })
    extraById[virtualId] = buildAgySummary(virtualId, role, row, detail)
    mutated = true
  }
  if (!mutated) return raw
  return {
    ...raw,
    byId: {
      ...rawById,
      ...extraById,
    },
    projectionsBySession: {
      ...projectionsBySession,
      [sessionId]: {
        ...(existingProj ?? { state: 'ready', error: null, values: {} }),
        state: 'ready',
        values: {
          ...existingValues,
          subagentCatalog: nextEntries,
        },
      },
    },
  }
}

function mergeAgyLiveStatusMap(
  raw: ReadonlyMap<string, unknown>,
  liveItems: readonly AgyLiveItem[],
): ReadonlyMap<string, unknown> {
  if (liveItems.length === 0) return raw
  const folded = foldAgyLiveItems(liveItems)
  let changed = false
  for (const { row } of folded) {
    if (row.status === 'running') {
      changed = true
      break
    }
  }
  if (!changed) return raw
  const next = new Map(raw)
  for (const { row, detail, virtualId } of folded) {
    if (row.status !== 'running') continue
    const targetId = typeof detail.projectedChildSessionId === 'string' ? detail.projectedChildSessionId : virtualId
    next.set(targetId, { running: true })
  }
  return next
}

function openLiveAgyTranscript(
  sidebarRight: { openResource(uri: string, options: { kind: string; title: string }): void } | undefined,
  sessionId: string,
  detail: Record<string, unknown> | undefined,
): void {
  if (sidebarRight === undefined || typeof detail?.transcriptPath !== 'string' || detail.transcriptPath.length === 0)
    return
  const encodedPath = detail.transcriptPath
    .replace(/\\/g, '/')
    .split('/')
    .map((seg) => encodeURIComponent(seg).replace(/%3A/gi, ':'))
    .join('/')
  const title =
    typeof detail.role === 'string' && detail.role.length > 0 ? `${detail.role} · transcript.jsonl` : 'transcript.jsonl'
  sidebarRight.openResource(`dsh-resource://file/session/${encodeURIComponent(sessionId)}/${encodedPath}`, {
    kind: 'file',
    title,
  })
}

const agyIdentitySelector = <T,>(value: T): T => value

export function LiveAgySubagentCatalogAction({
  Native,
  props,
  journalHub,
  sidebarRight,
}: {
  Native: ComponentType<EntryProps>
  props: EntryProps & {
    readonly sessionId: string
    readonly useSessions: <T>(selector: (state: Record<string, unknown>) => T) => T
    readonly useSessionStatus: <T>(selector: (state: ReadonlyMap<string, unknown>) => T) => T
    readonly openChild?: (address: { readonly childSessionId?: string }) => void
    readonly openChildAside?: (address: { readonly childSessionId?: string }) => void
  }
  journalHub: AcpActivityJournalHub
  sidebarRight?: { openResource(uri: string, options: { kind: string; title: string }): void }
}): ReactNode {
  const [liveRows, setLiveRows] = useState<readonly AcpActivityView[]>(() =>
    journalHub.sessionSnapshot(props.sessionId).filter(isAgySubagentLiveRow),
  )
  useEffect(() => {
    const sync = () => {
      const next = journalHub.sessionSnapshot(props.sessionId).filter(isAgySubagentLiveRow)
      setLiveRows((prev) =>
        prev.length === next.length && prev.every((row, index) => row === next[index]) ? prev : next,
      )
    }
    sync()
    return journalHub.observeSession(props.sessionId, sync)
  }, [props.sessionId, journalHub])
  const liveItems = useMemo<readonly AgyLiveItem[]>(
    () =>
      liveRows.flatMap((row) => {
        const detail = detailValue(row)
        return isRecord(detail) && detail.kind === 'agy-subagent-live'
          ? [{ row, detail, virtualId: `${AGY_LIVE_CATALOG_PREFIX}${row.activityId}` }]
          : []
      }),
    [liveRows],
  )
  const liveItemsRef = useRef(liveItems)
  liveItemsRef.current = liveItems
  const sessionCacheRef = useRef<{
    raw: Record<string, unknown> | undefined
    items: readonly AgyLiveItem[] | undefined
    merged: Record<string, unknown> | undefined
  }>({ raw: undefined, items: undefined, merged: undefined })
  const statusCacheRef = useRef<{
    raw: ReadonlyMap<string, unknown> | undefined
    items: readonly AgyLiveItem[] | undefined
    merged: ReadonlyMap<string, unknown> | undefined
  }>({ raw: undefined, items: undefined, merged: undefined })
  const wrappedUseSessions = useCallback(
    <T,>(selector: (state: Record<string, unknown>) => T): T => {
      const raw = props.useSessions(agyIdentitySelector)
      const items = liveItemsRef.current
      const cache = sessionCacheRef.current
      if (cache.raw !== raw || cache.items !== items) {
        cache.raw = raw
        cache.items = items
        cache.merged = mergeAgyLiveSessionsState(raw, props.sessionId, items)
      }
      return selector(cache.merged!)
    },
    [props.useSessions, props.sessionId],
  )
  const wrappedUseSessionStatus = useCallback(
    <T,>(selector: (state: ReadonlyMap<string, unknown>) => T): T => {
      const raw = props.useSessionStatus(agyIdentitySelector)
      const items = liveItemsRef.current
      const cache = statusCacheRef.current
      if (cache.raw !== raw || cache.items !== items) {
        cache.raw = raw
        cache.items = items
        cache.merged = mergeAgyLiveStatusMap(raw, items)
      }
      return selector(cache.merged!)
    },
    [props.useSessionStatus],
  )
  const wrappedOpenChild = useCallback(
    (address: { readonly childSessionId?: string }) => {
      if (typeof address?.childSessionId === 'string' && address.childSessionId.startsWith(AGY_LIVE_CATALOG_PREFIX)) {
        const found = liveItemsRef.current.find((item) => item.virtualId === address.childSessionId)
        if (found !== undefined) openLiveAgyTranscript(sidebarRight, props.sessionId, found.detail)
        return
      }
      props.openChild?.(address)
    },
    [props.openChild, props.sessionId, sidebarRight],
  )
  const wrappedOpenChildAside = useCallback(
    (address: { readonly childSessionId?: string }) => {
      if (typeof address?.childSessionId === 'string' && address.childSessionId.startsWith(AGY_LIVE_CATALOG_PREFIX)) {
        const found = liveItemsRef.current.find((item) => item.virtualId === address.childSessionId)
        if (found !== undefined) openLiveAgyTranscript(sidebarRight, props.sessionId, found.detail)
        return
      }
      props.openChildAside?.(address)
    },
    [props.openChildAside, props.sessionId, sidebarRight],
  )
  return h(Native, {
    ...props,
    __agyWrapped: true,
    useSessions: wrappedUseSessions,
    useSessionStatus: wrappedUseSessionStatus,
    openChild: wrappedOpenChild,
    openChildAside: wrappedOpenChildAside,
  })
}

export function installAcpAssistantStream(ctx: Context, dependencies: Dependencies): void {
  if (dependencies.auditVisibility !== undefined) {
    composeSlot(
      ctx,
      'conversation.session',
      (entry) => entry.children?.['conversation.view'] !== undefined && entry.inject !== undefined,
      (Native, props) => h(Native, props),
      (entry) => nativeHeaderViewRegistration(entry, dependencies.auditVisibility),
    )
  }
  composeSlot(
    ctx,
    'conversation.view',
    (entry) => entry.options.id === 'chat',
    (Native, props) =>
      h(NormalizedChat, {
        key: (props as unknown as NativeChatProps).sessionId,
        Native,
        props: props as unknown as NativeChatProps,
        ctx,
        dependencies,
      }),
  )
  composeSlot(
    ctx,
    'conversation.chat.flow',
    () => true,
    (Native, props) => h(NormalizedChatFlow, { Native, props }),
  )
  composeSlot(
    ctx,
    'conversation.session.header',
    ownsNativeHeaderViews,
    (Native, props) => h(Native, props),
    (entry) => nativeHeaderViewRegistration(entry, dependencies.auditVisibility),
  )
  // Native tool nodes still use the native Tool tree. Only their sidecar detail
  // loader/inspector and external-child navigation belong to ACP.
  composeSlot(
    ctx,
    'conversation.chat.node',
    (entry) => entry.options.key === 'tool-call',
    (Native, props) => {
      const owner = props as unknown as ChatNodeViewProps<'tool-call'> & PropsRenderFactories
      const row = (owner.node.data as { acpActivity?: ActivityPresentationRow }).acpActivity
      return row === undefined
        ? h(Native, props)
        : h(ActivityRow, {
            ...dependencies,
            row,
            openFile: owner.openFile,
            useDisclosure: owner.useDisclosure,
            renderTool: (full) => renderNativeActivityTool(owner, full, dependencies.t),
          })
    },
  )
  ctx.slots.inject('conversation.chat.node', () =>
    ctx.slots.register(
      {
        name: 'conversation.chat.node',
        key: 'acp-inline-activity',
        locale: 'acpActivity',
      },
      (props: Omit<ChatNodeViewProps<'acp-inline-activity'>, 't'>) =>
        h(ActivityRow, {
          ...dependencies,
          row: props.node.data,
          openFile: props.openFile,
          useDisclosure: props.useDisclosure,
        }),
    ),
  )
  // Standalone ACP markers remain the fallback for unavailable journals or turns
  // with no assistant message. They must not suppress their own activity rows.
}
