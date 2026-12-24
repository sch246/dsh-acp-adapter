import { describe, expect, it } from 'vitest'
import type {
  ConversationLocation,
  ConversationMatch,
  ConversationNodeDefinition,
} from '@deepseek-ai/dsh-client-ui-conversation/client'
import {
  acpPromptAnchorDefinition,
  createAcpEffectiveRouteDefinition,
  createAcpLiveActivityDefinition,
  type AcpActivityNodeData,
} from '../../../src/client/ui/activity-definitions.ts'

interface TestEvent {
  readonly type: string
  readonly seq: number
  readonly time: number
  readonly data: unknown
}

function stepLocation(turn: number, step: number, startSeq: number): ConversationLocation {
  const locationData = {
    get: () => undefined,
    source: () => ({ getSnapshot: () => undefined, subscribe: () => () => undefined }),
  } as never
  return {
    kind: 'step',
    turn: { turn, start: { seq: startSeq }, end: undefined, status: 'open', steps: [], data: locationData },
    step: { turn, step, start: { seq: startSeq }, end: undefined, status: 'open', data: locationData },
  } as unknown as ConversationLocation
}

function runDefinitions(
  items: ReadonlyArray<{ readonly event: TestEvent; readonly location: ConversationLocation }>,
  options: {
    readonly ownsRoute: (provider: string | undefined) => boolean
    readonly baselinePromptProvider?: string
  },
) {
  const effectiveDef = createAcpEffectiveRouteDefinition() as ConversationNodeDefinition<unknown>
  const anchorDef = acpPromptAnchorDefinition as ConversationNodeDefinition<unknown>
  const liveDef = createAcpLiveActivityDefinition(options.ownsRoute) as ConversationNodeDefinition<unknown>

  const latestStates = new Map<string, unknown>()
  const instanceStates = new Map<string, unknown>()
  if (options.baselinePromptProvider !== undefined) {
    latestStates.set('request-prompt', { prompt: { config: { provider: options.baselinePromptProvider } } })
  }

  const reader = {
    previous: <T>(kind: string) => (latestStates.has(kind) ? { state: latestStates.get(kind) as T } : undefined),
  } as never

  const viewNodes: Array<{ id: string; visibility?: string; data: AcpActivityNodeData }> = []

  const stepDef = (def: ConversationNodeDefinition<unknown>, event: TestEvent, location: ConversationLocation) => {
    const matched = def.match(event as never)
    if (!matched) return undefined
    const instanceKey = `${def.kind}:${matched.id}`
    const match = { event, location, id: matched.id, role: matched.role } as unknown as ConversationMatch
    const prev = instanceStates.get(instanceKey)
    const next =
      prev === undefined
        ? def.start({ key: instanceKey, id: matched.id, location } as never, match as never, reader)
        : def.update(
            { key: instanceKey, id: matched.id, location, state: prev } as never,
            match,
          )
    instanceStates.set(instanceKey, next)
    latestStates.set(def.kind, next)
    if (def.buildViewNode) {
      const node = def.buildViewNode(
        { key: instanceKey, id: matched.id, location, state: next } as never,
      ) as { id: string; visibility?: string; data: AcpActivityNodeData } | null
      if (node) viewNodes.push(node)
    }
    return next
  }

  for (const item of items) {
    // Follow upstream dependency order: effective route and prompt anchor before live activity marker.
    stepDef(effectiveDef, item.event, item.location)
    stepDef(anchorDef, item.event, item.location)
    stepDef(liveDef, item.event, item.location)
  }

  return { states: latestStates, viewNodes }
}

describe('createAcpEffectiveRouteDefinition tail-window recovery', () => {
  const ownsAcp = (provider: string | undefined) => provider === 'acp-antigravity' || provider === 'acp-codex'

  it('recovers ACP effective route from assistant/message source.provider when request/header falls outside tail window', () => {
    const result = runDefinitions(
      [
        {
          location: stepLocation(10, 1, 100),
          event: { type: 'turn/start', seq: 100, time: 100, data: { turn: 10 } },
        },
        {
          location: stepLocation(10, 1, 100),
          event: {
            type: 'assistant/message',
            seq: 101,
            time: 101,
            data: {
              message: {
                role: 'assistant',
                source: { kind: 'model', provider: 'acp-antigravity', model: 'gemini-test' },
                content: [{ type: 'text', text: 'earlier reply in tail window' }],
              },
            },
          },
        },
        {
          location: stepLocation(11, 1, 105),
          event: {
            type: 'user/message',
            seq: 106,
            time: 106,
            data: { id: 'u-11', source: { kind: 'user' }, content: [{ type: 'text', text: 'next question' }] },
          },
        },
      ],
      { ownsRoute: ownsAcp },
    )

    expect(result.viewNodes).toHaveLength(1)
    expect(result.viewNodes[0]).toMatchObject({
      visibility: 'visible',
      data: {
        promptAnchorMessageId: 'u-11',
        profileId: 'acp-antigravity',
      },
    })
  })

  it('recovers ACP effective route from replayState profileId as acp-<profileId> over a stale baseline', () => {
    const result = runDefinitions(
      [
        {
          location: stepLocation(20, 1, 200),
          event: {
            type: 'assistant/message',
            seq: 201,
            time: 201,
            data: {
              message: {
                role: 'assistant',
                source: {
                  replayState: {
                    response: {
                      kind: 'dsh-acp',
                      version: 1,
                      ownerDshSessionId: 'dsh-1',
                      profileId: 'codex',
                      profileGeneration: 1,
                      agentSessionId: 'acp-1',
                      bindingEpoch: 1,
                      launchFingerprint: 'fp',
                      committedPromptOrdinal: 4,
                      committedActivitySeq: 8,
                    },
                  },
                },
              },
            },
          },
        },
        {
          location: stepLocation(21, 1, 205),
          event: {
            type: 'user/message',
            seq: 206,
            time: 206,
            data: { id: 'u-21', source: { kind: 'user' }, content: [{ type: 'text', text: 'follow up' }] },
          },
        },
      ],
      { ownsRoute: ownsAcp, baselinePromptProvider: 'deepseek' },
    )

    expect(result.viewNodes).toHaveLength(1)
    expect(result.viewNodes[0]).toMatchObject({
      visibility: 'visible',
      data: {
        promptAnchorMessageId: 'u-21',
        profileId: 'acp-codex',
      },
    })
  })

  it('switches off ACP route on a subsequent non-ACP request/header and ignores unrelated assistant messages', () => {
    const result = runDefinitions(
      [
        {
          location: stepLocation(30, 1, 300),
          event: {
            type: 'assistant/message',
            seq: 301,
            time: 301,
            data: {
              message: {
                role: 'assistant',
                source: { kind: 'model', provider: 'acp-antigravity' },
              },
            },
          },
        },
        {
          location: stepLocation(30, 2, 302),
          event: {
            type: 'assistant/message',
            seq: 303,
            time: 303,
            data: {
              message: {
                role: 'assistant',
                source: { kind: 'synthetic' },
              },
            },
          },
        },
        {
          location: stepLocation(31, 1, 305),
          event: {
            type: 'user/message',
            seq: 306,
            time: 306,
            data: { id: 'u-31', source: { kind: 'user' }, content: [{ type: 'text', text: 'still acp' }] },
          },
        },
        {
          location: stepLocation(32, 1, 310),
          event: {
            type: 'request/header',
            seq: 311,
            time: 311,
            data: { header: { config: { provider: 'deepseek', model: 'chat' } }, reason: 'change' },
          },
        },
        {
          location: stepLocation(32, 1, 310),
          event: {
            type: 'user/message',
            seq: 312,
            time: 312,
            data: { id: 'u-32', source: { kind: 'user' }, content: [{ type: 'text', text: 'now native' }] },
          },
        },
      ],
      { ownsRoute: ownsAcp },
    )

    expect(result.viewNodes).toHaveLength(2)
    expect(result.viewNodes[0]).toMatchObject({ visibility: 'visible', data: { profileId: 'acp-antigravity' } })
    expect(result.viewNodes[1]).toMatchObject({ visibility: 'hidden', data: { profileId: '' } })
  })
})
