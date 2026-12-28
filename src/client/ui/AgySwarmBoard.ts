import { createElement as h, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import type { ReactNode } from 'react'
import type { ObservableSnapshot } from '@deepseek-ai/dsh-client-store'
import type { PropsLocale, PropsRuntime } from '@deepseek-ai/dsh-client-ui-slots'
import type { AcpSwarmBoardMessageView, AcpSwarmMemberState, AcpSwarmMemberView } from '../../contract/swarm.ts'
import {
  formatSwarmTime,
  hasWorkingSwarmMember,
  orderSwarmMembers,
  parseSwarmMessageBody,
  type SwarmSessionHub,
} from '../data/swarm-store.ts'
import css from './AgySwarmBoard.module.css'

export const SWARM_TAB_ID = '@zaimokuza/dsh-acp-adapter/swarm-board'
export const SWARM_TAB_KIND = 'agy-swarm-board'

const STICK_BOTTOM_THRESHOLD_PX = 40

const EMPTY_MOUNTED_SESSION: ObservableSnapshot<string | undefined> = {
  getSnapshot: () => undefined,
  subscribe: () => () => {},
}

/**
 * Follow the currently active foreground DSH session when the right sidebar is
 * shared across a workspace layout group, falling back to the tab's source
 * `sessionId` when no mounted session source is provided.
 */
function useActiveSwarmSessionId(
  fallbackSessionId: string,
  mountedSession?: ObservableSnapshot<string | undefined>,
): string {
  const source = mountedSession ?? EMPTY_MOUNTED_SESSION
  const mounted = useSyncExternalStore(source.subscribe, source.getSnapshot)
  return mounted ?? fallbackSessionId
}

function memberDotClass(state: AcpSwarmMemberState): string {
  switch (state) {
    case 'working':
      return `${css.dot} ${css.dotWorking}`
    case 'waiting':
      return `${css.dot} ${css.dotWaiting}`
    case 'stopped':
      return `${css.dot} ${css.dotStopped}`
    case 'killed':
      return `${css.dot} ${css.dotKilled}`
  }
}

function memberStateLabel(
  state: AcpSwarmMemberState,
  t: PropsLocale<'acpActivity'>['t'],
): string {
  switch (state) {
    case 'working':
      return t('swarmStateWorking')
    case 'waiting':
      return t('swarmStateWaiting')
    case 'stopped':
      return t('swarmStateStopped')
    case 'killed':
      return t('swarmStateKilled')
  }
}

function memberTooltip(
  member: AcpSwarmMemberView,
  parentWorkerName: string | null,
  t: PropsLocale<'acpActivity'>['t'],
): string {
  const parts: string[] = [member.name, memberStateLabel(member.state, t)]
  if (member.model) parts.push(member.model)
  if (parentWorkerName) parts.push(t('swarmAddedBy', { parent: parentWorkerName }))
  if (member.workspaceMode && member.workspaceMode !== 'inherit') parts.push(member.workspaceMode)
  return parts.join(' · ')
}

function isNavigableWorker(member: AcpSwarmMemberView | undefined): member is AcpSwarmMemberView & {
  readonly dshSessionId: string
} {
  return member !== undefined && member.role === 'worker' && member.dshSessionId !== null
}

export type AgySwarmBoardTitleProps = PropsRuntime<'sidebar.right.pane.tab.title'> &
  PropsLocale<'acpActivity'> & {
    readonly swarmHub: SwarmSessionHub
    readonly mountedSession?: ObservableSnapshot<string | undefined>
  }

/** Live right-sidebar tab chip title for the AGY swarm board. */
export function AgySwarmBoardTitle({
  sessionId,
  t,
  swarmHub,
  mountedSession,
}: AgySwarmBoardTitleProps): ReactNode {
  const activeSessionId = useActiveSwarmSessionId(sessionId, mountedSession)
  const store = useMemo(() => swarmHub.store(activeSessionId), [swarmHub, activeSessionId])
  const { snapshot } = useSyncExternalStore(store.subscribe, store.getSnapshot)
  const working = hasWorkingSwarmMember(snapshot)
  const label = snapshot?.title?.trim() || t('swarmBoardTitle')

  return h(
    'span',
    { className: css.tabTitle },
    snapshot !== null
      ? h('span', {
          className: working ? `${css.dot} ${css.dotWorking}` : `${css.dot} ${css.dotWaiting}`,
          'aria-hidden': true,
        })
      : null,
    h('span', { className: css.tabTitleText }, label),
  )
}

export type AgySwarmBoardProps = PropsRuntime<'sidebar.right.pane.tab'> &
  PropsLocale<'acpActivity'> & {
    readonly swarmHub: SwarmSessionHub
    readonly mountedSession?: ObservableSnapshot<string | undefined>
    readonly onOpenMember: (parentSessionId: string, childSessionId: string) => void
  }

/** Right-sidebar live board view for an Antigravity native `/swarm`. */
export function AgySwarmBoard({
  sessionId,
  useTabInfo,
  t,
  swarmHub,
  mountedSession,
  onOpenMember,
}: AgySwarmBoardProps): ReactNode {
  const tabInfo = useTabInfo()
  const activeSessionId = useActiveSwarmSessionId(sessionId, mountedSession)
  const store = useMemo(() => swarmHub.store(activeSessionId), [swarmHub, activeSessionId])
  const { snapshot, status } = useSyncExternalStore(store.subscribe, store.getSnapshot)

  const [filterAgent, setFilterAgent] = useState<string | null>(null)
  const [hasUnreadNew, setHasUnreadNew] = useState(false)
  const feedRef = useRef<HTMLDivElement | null>(null)
  const atBottomRef = useRef(true)
  const initializedRef = useRef(false)
  const lastSeqRef = useRef(0)

  // Reset local view state when switching sessions.
  useEffect(() => {
    setFilterAgent(null)
    setHasUnreadNew(false)
    atBottomRef.current = true
    initializedRef.current = false
    lastSeqRef.current = 0
  }, [activeSessionId])

  // Bind tab refresh shortcut to trigger a snapshot refresh.
  useEffect(() => {
    return tabInfo.tab.actions.bindCommands({
      refresh: () => {
        void swarmHub.refresh(activeSessionId)
      },
    })
  }, [tabInfo.tab.actions, swarmHub, activeSessionId])

  const orderedMembers = useMemo(
    () => (snapshot === null ? [] : orderSwarmMembers(snapshot.members)),
    [snapshot],
  )
  const memberByName = useMemo(() => {
    const map = new Map<string, AcpSwarmMemberView>()
    if (snapshot !== null) {
      for (const member of snapshot.members) map.set(member.name, member)
    }
    return map
  }, [snapshot])
  const memberNames = useMemo(() => new Set(memberByName.keys()), [memberByName])

  // Clear stale filter if the member disappeared after a reset.
  useEffect(() => {
    if (filterAgent !== null && snapshot !== null && !memberByName.has(filterAgent)) {
      setFilterAgent(null)
    }
  }, [filterAgent, snapshot, memberByName])

  const visibleMessages = useMemo<readonly AcpSwarmBoardMessageView[]>(() => {
    if (snapshot === null) return []
    if (filterAgent === null) return snapshot.messages
    return snapshot.messages.filter((msg) => msg.agent === filterAgent)
  }, [snapshot, filterAgent])

  const scrollToBottom = useCallback((behavior: ScrollBehavior = 'auto') => {
    const el = feedRef.current
    if (el === null) return
    el.scrollTo({ top: el.scrollHeight, behavior })
    atBottomRef.current = true
    setHasUnreadNew(false)
  }, [])

  const handleFeedScroll = useCallback(() => {
    const el = feedRef.current
    if (el === null) return
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight
    const nearBottom = distance <= STICK_BOTTOM_THRESHOLD_PX
    atBottomRef.current = nearBottom
    if (nearBottom) setHasUnreadNew(false)
  }, [])

  const latestSeq = snapshot?.latestSeq ?? 0
  const messageCount = visibleMessages.length

  useEffect(() => {
    const el = feedRef.current
    if (el === null || snapshot === null) return
    if (!initializedRef.current) {
      initializedRef.current = true
      lastSeqRef.current = latestSeq
      el.scrollTop = el.scrollHeight
      atBottomRef.current = true
      return
    }
    if (latestSeq > lastSeqRef.current) {
      lastSeqRef.current = latestSeq
      if (atBottomRef.current) {
        el.scrollTop = el.scrollHeight
      } else {
        setHasUnreadNew(true)
      }
    }
  }, [snapshot, latestSeq, messageCount])

  const openWorker = useCallback(
    (member: AcpSwarmMemberView) => {
      if (!isNavigableWorker(member)) return
      onOpenMember(member.parentDshSessionId ?? activeSessionId, member.dshSessionId)
    },
    [onOpenMember, activeSessionId],
  )

  const toggleFilter = useCallback((name: string) => {
    setFilterAgent((prev) => (prev === name ? null : name))
  }, [])

  if (snapshot === null) {
    const emptyText =
      status === 'loading' || status === 'idle'
        ? t('swarmBoardLoading')
        : status === 'unavailable'
          ? t('swarmBoardUnavailable')
          : t('swarmBoardEmptySession')
    return h('div', { className: css.root }, h('div', { className: css.empty }, emptyText))
  }

  const showTitleRow = Boolean(snapshot.title?.trim()) || status === 'reconnecting'

  return h(
    'div',
    { className: css.root },
    h(
      'header',
      { className: css.header },
      showTitleRow
        ? h(
            'div',
            { className: css.titleRow },
            snapshot.title?.trim() ? h('h2', { className: css.title, title: snapshot.title }, snapshot.title) : null,
            status === 'reconnecting'
              ? h('span', { className: css.reconnecting, role: 'status' }, t('swarmBoardReconnecting'))
              : null,
          )
        : null,
      orderedMembers.length > 0
        ? h(
            'ul',
            { className: css.roster, 'aria-label': t('swarmRosterLabel') },
            ...orderedMembers.map(({ member, depth, parentWorkerName }) => {
              const navigable = isNavigableWorker(member)
              const filtered = filterAgent === member.name
              const tooltip = memberTooltip(member, parentWorkerName, t)
              return h(
                'li',
                {
                  key: member.conversationId || member.name,
                  className: filtered ? `${css.memberItem} ${css.memberItemActive}` : css.memberItem,
                },
                h(
                  'button',
                  {
                    type: 'button',
                    className: navigable ? css.memberButton : `${css.memberButton} ${css.memberButtonStatic}`,
                    title: navigable ? t('swarmOpenMemberHint', { info: tooltip }) : tooltip,
                    onClick: () => {
                      if (navigable) openWorker(member)
                      else toggleFilter(member.name)
                    },
                  },
                  depth > 0 ? h('span', { className: css.nestMark, 'aria-hidden': true }, '↳') : null,
                  h('span', { className: memberDotClass(member.state), 'aria-hidden': true }),
                  h(
                    'span',
                    {
                      className: [
                        css.memberName,
                        member.role === 'coordinator' ? css.memberCoordinator : '',
                        member.state === 'killed' ? css.memberKilled : '',
                      ]
                        .filter(Boolean)
                        .join(' '),
                    },
                    member.name,
                  ),
                  member.model ? h('span', { className: css.memberModel }, member.model) : null,
                  navigable ? h('span', { className: css.memberArrow, 'aria-hidden': true }, '→') : null,
                ),
                navigable
                  ? h(
                      'button',
                      {
                        type: 'button',
                        className: css.memberFilterBtn,
                        title: filtered ? t('swarmFilterClear') : t('swarmFilterByMember', { name: member.name }),
                        'aria-label': filtered
                          ? t('swarmFilterClear')
                          : t('swarmFilterByMember', { name: member.name }),
                        'aria-pressed': filtered,
                        onClick: () => toggleFilter(member.name),
                      },
                      filtered ? '×' : '·',
                    )
                  : null,
              )
            }),
          )
        : null,
    ),
    filterAgent !== null
      ? h(
          'div',
          { className: css.filterBar },
          h('span', null, t('swarmFilteringAgent', { name: filterAgent })),
          h(
            'button',
            {
              type: 'button',
              className: css.clearFilter,
              onClick: () => setFilterAgent(null),
            },
            t('swarmFilterClear'),
          ),
        )
      : null,
    h(
      'div',
      { className: css.feedWrap },
      visibleMessages.length === 0
        ? h(
            'div',
            { className: css.empty },
            filterAgent !== null ? t('swarmBoardNoMessagesFromMember', { name: filterAgent }) : t('swarmBoardNoMessages'),
          )
        : h(
            'div',
            {
              ref: feedRef,
              className: css.feed,
              onScroll: handleFeedScroll,
            },
            snapshot.truncated && filterAgent === null
              ? h(
                  'p',
                  { className: css.truncated },
                  t('swarmBoardTruncated', { shown: snapshot.messages.length, total: snapshot.totalMessages }),
                )
              : null,
            ...visibleMessages.map((msg) =>
              h(SwarmBoardMessageRow, {
                key: msg.seq,
                message: msg,
                memberByName,
                memberNames,
                onOpenMember: openWorker,
              }),
            ),
          ),
      hasUnreadNew
        ? h(
            'button',
            {
              type: 'button',
              className: css.unreadJump,
              onClick: () => scrollToBottom('smooth'),
            },
            t('swarmBoardNewMessages'),
          )
        : null,
    ),
  )
}

function SwarmBoardMessageRow({
  message,
  memberByName,
  memberNames,
  onOpenMember,
}: {
  readonly message: AcpSwarmBoardMessageView
  readonly memberByName: ReadonlyMap<string, AcpSwarmMemberView>
  readonly memberNames: ReadonlySet<string>
  readonly onOpenMember: (member: AcpSwarmMemberView) => void
}): ReactNode {
  const senderMember = memberByName.get(message.agent)
  const senderNavigable = isNavigableWorker(senderMember)
  const time = formatSwarmTime(message.timestamp)
  const blocks = useMemo(() => parseSwarmMessageBody(message.text, memberNames), [message.text, memberNames])

  return h(
    'article',
    { className: css.message },
    h(
      'div',
      { className: css.messageHead },
      h('span', { className: css.seq }, `#${message.seq}`),
      senderNavigable
        ? h(
            'button',
            {
              type: 'button',
              className: css.senderLink,
              onClick: () => onOpenMember(senderMember),
            },
            message.agent,
          )
        : h(
            'span',
            {
              className:
                senderMember?.role === 'coordinator' ? `${css.sender} ${css.senderCoordinator}` : css.sender,
            },
            message.agent,
          ),
      time !== null ? h('time', { className: css.time, dateTime: message.timestamp ?? undefined, title: time.full }, time.short) : null,
    ),
    h(
      'div',
      { className: css.body },
      ...blocks.map((block, blockIdx) => {
        if (block.kind === 'code-block') {
          return h('pre', { key: blockIdx, className: css.codeBlock }, h('code', null, block.code))
        }
        return h(
          'p',
          { key: blockIdx, className: css.paragraph },
          ...block.segments.map((seg, segIdx) => {
            if (seg.kind === 'text') return seg.text
            if (seg.kind === 'code') return h('code', { key: segIdx, className: css.inlineCode }, seg.text)
            if (seg.kind === 'mention-all') return h('span', { key: segIdx, className: css.mentionAll }, seg.raw)
            const target = memberByName.get(seg.name)
            if (isNavigableWorker(target)) {
              return h(
                'button',
                {
                  key: segIdx,
                  type: 'button',
                  className: css.mentionLink,
                  onClick: () => onOpenMember(target),
                },
                seg.raw,
              )
            }
            return h('span', { key: segIdx, className: css.mentionStatic }, seg.raw)
          }),
        )
      }),
    ),
  )
}
