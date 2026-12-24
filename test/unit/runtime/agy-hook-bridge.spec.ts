import { describe, expect, it, vi } from 'vitest'
import { AgyHookBridge } from '../../../src/runtime/session/agy-hook-bridge.ts'
import {
  HOOK_EVENT_POST_TOOL_USE,
  HOOK_EVENT_PRE_INVOCATION,
  HOOK_EVENT_STOP,
  HOOK_PASSTHROUGH,
} from '../../../src/runtime/process/agy-hook-wire.ts'

describe('AgyHookBridge', () => {
  it('consumes queued mid-turn steer on PreInvocation and calls onDispatch only at handoff', async () => {
    const dispatched: string[] = []
    const bridge = new AgyHookBridge({
      getSessionId: () => 'main-session',
      isPromptActive: () => true,
    })
    bridge.onPromptStarted()

    const steerPromise = bridge.enqueueSteer('adjust approach', () => dispatched.push('handoff'))
    expect(dispatched).toEqual([])

    const reply = await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_PRE_INVOCATION,
      sessionId: 'main-session',
      continuationActive: false,
    })

    expect(dispatched).toEqual(['handoff'])
    expect(await steerPromise).toBe('injected')
    expect(reply).toEqual({
      injectSteps: [{ systemMessage: { systemMessage: 'adjust approach' } }],
    })
  })

  it('wakes a parked Stop(fullyIdle=false) wait on steer and enforces maxForcedContinuations', async () => {
    const warnings: string[] = []
    const bridge = new AgyHookBridge({
      getSessionId: () => 'main-session',
      isPromptActive: () => true,
      stopHoldMs: 5_000,
      maxForcedContinuations: 1,
      onWarn: (msg) => warnings.push(msg),
    })
    bridge.onPromptStarted()

    const stopWait = bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'main-session',
      fullyIdle: false,
    })
    expect(bridge.executionPhase).toBe('waiting_subagents')

    const steer1 = bridge.enqueueSteer('first nudge')
    const reply1 = await stopWait
    expect(await steer1).toBe('injected')
    expect(reply1).toEqual({ decision: 'continue', reason: 'first nudge' })
    expect(bridge.executionPhase).toBe('active')

    // Second forced continuation exceeds maxForcedContinuations (1) and must fall back safely.
    const steer2 = bridge.enqueueSteer('second nudge')
    const reply2 = await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'main-session',
      fullyIdle: false,
    })
    expect(await steer2).toBe('promptRequired')
    expect(reply2).toEqual(HOOK_PASSTHROUGH)
    expect(warnings.some((w) => w.includes('forced continuation limit'))).toBe(true)
  })

  it('never injects main steer into a child subagent hook and releases Stop when child completes', async () => {
    const bridge = new AgyHookBridge({
      getSessionId: () => 'main-session',
      isPromptActive: () => true,
      stopHoldMs: 5_000,
    })
    bridge.onPromptStarted()

    // Child starts running via PreInvocation and should NOT consume main steer.
    const childPre = await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_PRE_INVOCATION,
      sessionId: 'child-session',
    })
    expect(childPre).toEqual(HOOK_PASSTHROUGH)

    const mainStop = bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'main-session',
      fullyIdle: false,
    })
    expect(bridge.executionPhase).toBe('waiting_subagents')

    // Child Stop(fullyIdle=true) releases main Stop wait immediately.
    const childStop = await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'child-session',
      fullyIdle: true,
    })
    expect(childStop).toEqual(HOOK_PASSTHROUGH)
    expect(await mainStop).toEqual(HOOK_PASSTHROUGH)

    // Child send_message PostToolUse is also passthrough and does not throw.
    const childSend = await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_POST_TOOL_USE,
      sessionId: 'child-session',
      toolName: 'send_message',
    })
    expect(childSend).toEqual(HOOK_PASSTHROUGH)
  })

  it('surfaces onStateChange and onDispatch failures via onWarn instead of swallowing silently', async () => {
    const warnings: string[] = []
    const bridge = new AgyHookBridge({
      getSessionId: () => 'main-session',
      isPromptActive: () => true,
      onStateChange: () => {
        throw new Error('listener boom')
      },
      onWarn: (msg) => warnings.push(msg),
    })

    bridge.onPromptStarted()
    expect(warnings.some((w) => w.includes('listener boom'))).toBe(true)

    const failing = bridge.enqueueSteer('bad steer', () => {
      throw new Error('dispatch boom')
    })
    const surviving = bridge.enqueueSteer('good steer', vi.fn())

    const reply = await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_PRE_INVOCATION,
      sessionId: 'main-session',
    })

    expect(await failing).toBe('promptRequired')
    expect(await surviving).toBe('injected')
    expect(reply).toEqual({
      injectSteps: [{ systemMessage: { systemMessage: 'good steer' } }],
    })
    expect(warnings.some((w) => w.includes('dispatch boom'))).toBe(true)
  })
})
