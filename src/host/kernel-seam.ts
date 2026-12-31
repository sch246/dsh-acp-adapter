/**
 * Explicit kernel compatibility seam for Cordis 4.1 runtime capabilities that
 * do not yet have public host APIs.
 *
 * All business modules under `src/host/**` should consume these narrow
 * primitives instead of touching Cordis private hooks, symbols, or Fiber
 * internals directly. When the next kernel introduces first-class public
 * equivalents (Scope lifecycle assertions, Scope-owned settings policies,
 * service-change subscriptions, provider metadata lookup, and compaction
 * opt-out / waterfall inspection), only this module needs to be updated.
 *
 * @module @zaimokuza/dsh-acp-adapter/host/kernel-seam
 */

import { Context, symbols, type Fiber } from '@deepseek-ai/cordis'
import type { Entry } from '@deepseek-ai/cordis-plugin-loader'

/** Minimal settings surface needed to attach a presentation policy to a scope. */
export interface ScopeSettingsTarget {
  configure(presentation: { auto?: boolean }, owner?: Fiber): () => void
}

/** Provider metadata resolved for a service bound in the current scope. */
export interface ServiceProviderMeta {
  readonly pluginName: string | undefined
  readonly moduleNamespace: unknown
}

/** Read-only view of one listener participating in a waterfall event chain. */
export interface WaterfallListenerInfo {
  readonly pluginName: string | undefined
  belongsToScope(scope: Context): boolean
  providesServiceInstance(serviceName: string, instance: unknown): boolean
}

/** Snapshot of listeners matched by a waterfall event dispatch carrier. */
export interface WaterfallChainInspection {
  readonly listeners: readonly WaterfallListenerInfo[]
  readonly dispatchedCount: number
}

const activeWaterfallProbes = new WeakSet<object>()

function getContextFilter(carrier: object): ((listener: Context) => boolean) | undefined {
  const filter: unknown = Reflect.get(carrier, Context.filter)
  return typeof filter === 'function' ? (filter as (listener: Context) => boolean) : undefined
}

/**
 * Assert that a plugin or agent scope is still active before continuing after
 * an async boundary or mutating shared host state.
 *
 * Target public kernel API: `scope.assertActive()` (or `scope.signal.throwIfAborted()`).
 */
export function assertScopeActive(scope: Context): void {
  scope.fiber.assertActive()
}

/**
 * Attach a settings presentation policy to an owning outer plugin scope from
 * inside a conditional `inject(['settings'])` child scope.
 *
 * Target public kernel API: `settings.configure(presentation, ownerScope)`.
 */
export function configureScopeSettings(
  settings: ScopeSettingsTarget,
  presentation: { auto?: boolean },
  ownerScope: Context,
): () => void {
  return settings.configure(presentation, ownerScope.fiber)
}

/**
 * Read the current plugin's Loader entry handle (required by `configEditor.edit`
 * and idempotent migration identity calculation).
 *
 * Target public kernel API: `scope.pluginMeta` + `configEditor.editSelf(scope, updater)`.
 */
export function getSelfPluginEntry(scope: Context): Entry | undefined {
  return scope.fiber.entry
}

/**
 * Resolve metadata for the provider currently supplying `serviceName` in `scope`,
 * including Loader-mounted source scaffolds and HMR replacements.
 *
 * Target public kernel API: `scope.getServiceMeta(serviceName)`.
 */
export function getServiceProviderMeta(scope: Context, serviceName: string): ServiceProviderMeta | undefined {
  const isolate = scope[Context.isolate]?.[serviceName]
  const providerCtx = isolate ? scope.reflect?.store[isolate]?.ctx : undefined
  const entry = providerCtx ? getSelfPluginEntry(providerCtx) : undefined
  if (entry === undefined) return undefined
  return {
    pluginName: entry.options.name,
    moduleNamespace: entry.moduleNamespace,
  }
}

/**
 * Unwrap a Cordis service proxy to its underlying provider identity so callers
 * can detect provider replacement across async boundaries.
 *
 * Target public kernel API: `scope.getServiceGeneration(serviceName)`.
 */
export function unwrapServiceIdentity<T>(service: T): unknown {
  let current: unknown = service
  const seen = new WeakSet<object>()
  while (current !== null && (typeof current === 'object' || typeof current === 'function')) {
    if (seen.has(current)) break
    seen.add(current)
    const next: unknown = Reflect.get(current, symbols.original)
    if (next === undefined || next === current) break
    current = next
  }
  return current
}

/**
 * Observe registration, replacement, or withdrawal of named services in `scope`
 * without introducing a declarative dependency edge on optional services.
 *
 * Target public kernel API: `scope.onServiceChange(serviceNames, listener)`.
 */
export function watchServiceChanges(
  scope: Context,
  serviceNames: readonly string[],
  onChange: (serviceName: string) => void,
): () => void {
  const watched = new Set(serviceNames)
  return scope.on('internal/service', (name) => {
    if (!watched.has(name)) return
    onChange(name)
  })
}

/**
 * Observe each waterfall dispatch of `eventName` immediately before Cordis
 * snapshots the listener chain, skipping internal inspection probes.
 *
 * Target public kernel API: compaction capacity-extension hook or read-only
 * `events.inspectWaterfall(eventName, scope)`.
 */
export function observeWaterfallDispatch(
  scope: Context,
  eventName: string,
  onDispatch: (args: readonly unknown[], carrier: object) => void,
): () => void {
  return scope.on('internal/dispatch', (mode, name, args, carrier) => {
    if (
      mode !== 'waterfall' ||
      name !== eventName ||
      !carrier ||
      typeof carrier !== 'object' ||
      activeWaterfallProbes.has(carrier) ||
      getContextFilter(carrier) === undefined
    )
      return
    onDispatch(args, carrier)
  })
}

/**
 * Inspect the exact ordered listener chain for a waterfall event dispatch
 * carrier so callers can verify middleware adjacency invariants before
 * recovering a stock middleware error.
 *
 * Target public kernel API: compaction capacity-extension hook or read-only
 * `events.inspectWaterfall(eventName, scope)`.
 */
export function inspectWaterfallChain(
  scope: Context,
  carrier: object,
  eventName: string,
  payload: object,
): WaterfallChainInspection | undefined {
  const included = getContextFilter(carrier)
  if (included === undefined) return undefined
  const owners: Context[] = []
  const probe = {
    [Context.filter](listener: Context) {
      if (!included.call(carrier, listener)) return false
      owners.push(listener)
      return true
    },
  }
  activeWaterfallProbes.add(probe)
  let dispatchedCount: number
  try {
    dispatchedCount = scope.events.dispatch('waterfall', [probe, eventName, payload]).length
  } finally {
    activeWaterfallProbes.delete(probe)
  }
  // Cordis `EventsService._resolve` evaluates `hook.global || !filter || filter.call(thisArg, hook.ctx)`,
  // short-circuiting `probe[Context.filter]` for `{ global: true }` hooks. Read `_hooks[eventName]`
  // with the exact same predicate when available so global listeners appear at their true dispatch index.
  const rawHooks = Reflect.get(scope.events as object, '_hooks') as
    | Record<string, ReadonlyArray<{ readonly ctx?: Context; readonly global?: boolean }>>
    | undefined
  const eventHooks = rawHooks?.[eventName]
  let resolvedOwners: readonly Context[] = owners
  if (Array.isArray(eventHooks)) {
    const fromHooks: Context[] = []
    for (const hook of eventHooks) {
      if (!hook?.ctx) continue
      if (hook.global || included.call(carrier, hook.ctx)) {
        fromHooks.push(hook.ctx)
      }
    }
    if (fromHooks.length === dispatchedCount) {
      resolvedOwners = fromHooks
    }
  }
  const listeners: WaterfallListenerInfo[] = resolvedOwners.map((owner) => {
    const ownerFiber = owner.fiber
    const pluginName = getSelfPluginEntry(owner)?.options.name
    return {
      pluginName,
      belongsToScope: (target: Context) => ownerFiber === target.fiber,
      providesServiceInstance: (serviceName: string, instance: unknown) => {
        const identity = unwrapServiceIdentity(instance)
        return [...ownerFiber.provisions].some((impl) => impl.name === serviceName && impl.value === identity)
      },
    }
  })
  return { listeners, dispatchedCount }
}
