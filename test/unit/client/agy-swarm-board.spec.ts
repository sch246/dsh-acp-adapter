import { createElement as h } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { createSnapshotStore } from '@deepseek-ai/dsh-client-store'
import type { AcpSwarmView } from '../../../src/contract/swarm.ts'
import type { SwarmSessionHub, SwarmSessionState } from '../../../src/client/data/swarm-store.ts'
import {
  AgySwarmBoard,
  AgySwarmBoardTitle,
  type AgySwarmBoardProps,
  type AgySwarmBoardTitleProps,
} from '../../../src/client/ui/AgySwarmBoard.ts'
import { en } from '../../../src/client/ui/locales.ts'

function makeSwarmView(swarmId: string, title: string, messageText: string): AcpSwarmView {
  return {
    swarmId,
    title,
    createdAt: '2026-12-26T05:00:00Z',
    members: [
      {
        name: 'coordinator',
        conversationId: swarmId,
        role: 'coordinator',
        addedBy: null,
        model: 'gemini-4-neon',
        workspaceMode: 'inherit',
        state: 'waiting',
        lastReadSeq: 1,
        dshSessionId: null,
        parentDshSessionId: null,
      },
      {
        name: 'claude',
        conversationId: `${swarmId}-worker`,
        role: 'worker',
        addedBy: 'coordinator',
        model: 'claude-opus-5-5',
        workspaceMode: 'inherit',
        state: 'working',
        lastReadSeq: 1,
        dshSessionId: `child-${swarmId}`,
        parentDshSessionId: null,
      },
    ],
    messages: [
      {
        seq: 1,
        agent: 'claude',
        text: messageText,
        timestamp: '2026-12-26T05:01:00Z',
      },
    ],
    totalMessages: 1,
    truncated: false,
    latestSeq: 1,
  }
}

function makeFakeHub(bySession: Record<string, SwarmSessionState>): {
  readonly hub: SwarmSessionHub
  readonly requestedSessions: string[]
} {
  const requestedSessions: string[] = []
  const stores = new Map<string, ReturnType<typeof createSnapshotStore<SwarmSessionState>>>()
  const hub = {
    store(sessionId: string) {
      requestedSessions.push(sessionId)
      let store = stores.get(sessionId)
      if (!store) {
        store = createSnapshotStore<SwarmSessionState>(
          bySession[sessionId] ?? { snapshot: null, status: 'connected' },
        )
        stores.set(sessionId, store)
      }
      return store
    },
    refresh: vi.fn(async () => {}),
    dispose: vi.fn(),
  } as unknown as SwarmSessionHub
  return { hub, requestedSessions }
}

const t = (key: keyof typeof en) => en[key]
const useTabInfo = () =>
  ({
    tab: {
      actions: {
        bindCommands: () => () => {},
      },
    },
  }) as never

describe('AgySwarmBoard cross-session tracking', () => {
  it('follows mountedSession across session switches even when the tab source sessionId stays fixed', () => {
    const mountedSession = createSnapshotStore<string | undefined>('session-a')
    const { hub, requestedSessions } = makeFakeHub({
      'session-a': { snapshot: makeSwarmView('swarm-a', 'Alpha Swarm', 'Alpha update'), status: 'connected' },
      'session-b': { snapshot: makeSwarmView('swarm-b', 'Beta Swarm', 'Beta update'), status: 'connected' },
      'session-c': { snapshot: null, status: 'connected' },
    })

    const renderTitle = () =>
      renderToStaticMarkup(
        h(AgySwarmBoardTitle, {
          sessionId: 'session-a',
          t,
          swarmHub: hub,
          mountedSession,
        } as unknown as AgySwarmBoardTitleProps),
      )
    const renderBody = () =>
      renderToStaticMarkup(
        h(AgySwarmBoard, {
          sessionId: 'session-a',
          useTabInfo,
          t,
          swarmHub: hub,
          mountedSession,
          onOpenMember: vi.fn(),
        } as unknown as AgySwarmBoardProps),
      )

    // Initially viewing session-a.
    expect(renderTitle()).toContain('Alpha Swarm')
    expect(renderBody()).toContain('Alpha update')

    // Switch foreground session to session-b while tab's original source sessionId stays session-a.
    mountedSession.set('session-b')
    expect(renderTitle()).toContain('Beta Swarm')
    expect(renderBody()).toContain('Beta update')
    expect(renderBody()).not.toContain('Alpha update')

    // Switch to session-c which has no swarm: clears stale board instead of sticking on session-a/b.
    mountedSession.set('session-c')
    expect(renderTitle()).toContain(en.swarmBoardTitle)
    expect(renderBody()).toContain(en.swarmBoardEmptySession)

    // When mountedSession is undefined, falls back to the tab's source sessionId.
    mountedSession.set(undefined)
    expect(renderTitle()).toContain('Alpha Swarm')
    expect(requestedSessions).toContain('session-a')
    expect(requestedSessions).toContain('session-b')
    expect(requestedSessions).toContain('session-c')
  })
})
