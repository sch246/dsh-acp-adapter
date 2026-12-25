import { createElement as h, useMemo, useSyncExternalStore } from 'react'
import type { ReactNode } from 'react'
import type { PropsLocale, PropsRuntime } from '@deepseek-ai/dsh-client-ui-slots'
import { Button } from '@deepseek-ai/dsh-client-ui-primitives'
import { hasWorkingSwarmMember, type SwarmSessionHub, type SwarmSessionState } from '../data/swarm-store.ts'
import css from './AgySwarmHeaderAction.module.css'

const EMPTY_STATE: SwarmSessionState = { snapshot: null, status: 'idle' }
const EMPTY_SOURCE = {
  getSnapshot: (): SwarmSessionState => EMPTY_STATE,
  subscribe: (): (() => void) => () => {},
}

export type AgySwarmHeaderActionProps = PropsRuntime<'conversation.session.header.utilities'> &
  PropsLocale<'acpActivity'> & {
    readonly swarmHub: SwarmSessionHub
    readonly onOpenBoard: (sessionId: string) => void
  }

/**
 * On-demand conversation header trigger for sessions with an active AGY `/swarm`.
 * Renders nothing (`null`, 0px) for ordinary sessions without a swarm.
 */
export function AgySwarmHeaderAction({
  sessionId,
  useSession,
  t,
  swarmHub,
  onOpenBoard,
}: AgySwarmHeaderActionProps): ReactNode {
  const active = useSession((s) => s.openState === 'open' && !s.blank && !s.removed)
  const source = useMemo(() => (active ? swarmHub.store(sessionId) : EMPTY_SOURCE), [active, swarmHub, sessionId])
  const { snapshot } = useSyncExternalStore(source.subscribe, source.getSnapshot)

  if (!active || snapshot === null) return null

  const working = hasWorkingSwarmMember(snapshot)
  const count = snapshot.members.length
  const tooltip = snapshot.title
    ? t('swarmHeaderTooltipNamed', { title: snapshot.title, count })
    : t('swarmHeaderTooltip', { count })

  return h(
    Button,
    {
      variant: 'ghost',
      size: 'sm',
      className: css.trigger,
      title: tooltip,
      'aria-label': tooltip,
      onClick: () => onOpenBoard(sessionId),
    },
    h('span', {
      className: working ? `${css.dot} ${css.dotWorking}` : css.dot,
      'aria-hidden': true,
    }),
    h('span', { className: css.label }, t('swarmHeaderLabel', { count })),
  )
}
