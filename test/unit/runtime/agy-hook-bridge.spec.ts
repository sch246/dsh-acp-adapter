import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { AgyHookBridge, hasActiveAgySwarm } from '../../../src/runtime/session/agy-hook-bridge.ts'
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

  it('immediately passes through Stop(fullyIdle=false) when an active swarm is present even with background work', async () => {
    const bridge = new AgyHookBridge({
      getSessionId: () => 'main-session',
      isPromptActive: () => true,
      stopHoldMs: 60_000,
      longStopHoldMs: 1_800_000,
      hasBackgroundWork: () => true,
      hasActiveSwarm: () => true,
    })
    bridge.onPromptStarted()

    const startedAt = Date.now()
    const reply = await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'main-session',
      fullyIdle: false,
    })
    expect(Date.now() - startedAt).toBeLessThan(200)
    expect(reply).toEqual(HOOK_PASSTHROUGH)
    expect(bridge.executionPhase).toBe('waiting_subagents')

    // Queued steer is still delivered before passthrough when available.
    const steer = bridge.enqueueSteer('urgent steer while swarm active')
    const steerReply = await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'main-session',
      fullyIdle: false,
    })
    expect(await steer).toBe('injected')
    expect(steerReply).toEqual({ decision: 'continue', reason: 'urgent steer while swarm active' })
  })

  it('releases parked Stop on child post_message / swarm_wait and never upgrades to long hold for swarm children', async () => {
    let swarmActive = false
    const bridge = new AgyHookBridge({
      getSessionId: () => 'main-session',
      isPromptActive: () => true,
      stopHoldMs: 5_000,
      longStopHoldMs: 60_000,
      hasActiveSwarm: () => swarmActive,
    })
    bridge.onPromptStarted()

    // Case 1: child posts to swarm board -> releases parked Stop immediately.
    const stop1 = bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'main-session',
      fullyIdle: false,
    })
    await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_POST_TOOL_USE,
      sessionId: 'worker-1',
      toolName: 'post_message',
    })
    expect(await stop1).toEqual(HOOK_PASSTHROUGH)

    // Case 2: child parks via swarm_wait then emits Stop(fullyIdle=false) -> releases and does not hold.
    const stop2 = bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'main-session',
      fullyIdle: false,
    })
    await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_POST_TOOL_USE,
      sessionId: 'worker-1',
      toolName: 'swarm_wait',
    })
    expect(await stop2).toEqual(HOOK_PASSTHROUGH)

    const stop3 = bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'main-session',
      fullyIdle: false,
    })
    await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'worker-1',
      fullyIdle: false,
    })
    expect(await stop3).toEqual(HOOK_PASSTHROUGH)

    // Case 3: swarm becomes active while main Stop is parked -> child PreInvocation releases instead of upgrading.
    const stop4 = bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_STOP,
      sessionId: 'main-session',
      fullyIdle: false,
    })
    swarmActive = true
    await bridge.handleHookEvent({
      hookEventName: HOOK_EVENT_PRE_INVOCATION,
      sessionId: 'worker-2',
    })
    expect(await stop4).toEqual(HOOK_PASSTHROUGH)
  })
})

describe('hasActiveAgySwarm', () => {
  it('detects active swarm workers, ignores all-killed swarms, and falls back to swarm.json', () => {
    const tmpBrain = mkdtempSync(path.join(os.tmpdir(), 'agy-swarm-detect-'))
    const convId = '6140ee26-fe85-4eb8-bc23-89b6d1208212'
    const swarmDir = path.join(tmpBrain, convId, '.system_generated', 'swarm')
    try {
      expect(hasActiveAgySwarm(convId, tmpBrain)).toBe(false)
      expect(hasActiveAgySwarm('not-a-uuid', tmpBrain)).toBe(false)

      mkdirSync(swarmDir, { recursive: true })
      writeFileSync(path.join(swarmDir, 'swarm.json'), JSON.stringify({ swarm_id: convId }))
      expect(hasActiveAgySwarm(convId, tmpBrain)).toBe(true)

      writeFileSync(
        path.join(swarmDir, 'members.json'),
        JSON.stringify({
          members: {
            coordinator: { role: 'coordinator', killed: false, phase: 'RUNNING' },
            claude: { role: 'worker', killed: false, phase: 'RUNNING', desired_state: 'RUNNING' },
          },
        }),
      )
      expect(hasActiveAgySwarm(convId, tmpBrain)).toBe(true)

      writeFileSync(
        path.join(swarmDir, 'members.json'),
        JSON.stringify({
          members: {
            coordinator: { role: 'coordinator', killed: false, phase: 'RUNNING' },
            claude: { role: 'worker', killed: true, phase: 'KILLED', desired_state: 'KILLED' },
          },
        }),
      )
      expect(hasActiveAgySwarm(convId, tmpBrain)).toBe(false)
    } finally {
      rmSync(tmpBrain, { recursive: true, force: true })
    }
  })
})
