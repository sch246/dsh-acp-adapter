/**
 * launch fingerprint 的组装真源（resume 预检②的 blocking 指纹）与实际生效环境哈希。
 *
 * 三级配置对比边界：
 * - 一级（纯适配器/管理字段）：name / loginHint / idleTimeoutMinutes / maxLiveRuntimes 等，
 *   不进硬身份也不进环境哈希，热更新零重启。
 * - 二级（实际生效环境变量）：通过 {@link effectiveLaunchEnvHash} 计算「脱敏父环境 + config.env」
 *   合并后的真实值哈希；与既有绑定兼容（不触发 ACP_PROFILE_CHANGED），且当父环境已含同值或改回原值时
 *   哈希不变、零重启；仅当子进程实际拿到的环境变量确实变化时，由 adapter 在空闲/下次发言前优雅热切并 resume。
 * - 三级（硬启动身份）：command / args / profileId / descriptorId(runtime) / envRefs /
 *   executableOverride / nativeStateEnv(HOME/CODEX_HOME/KIMI_CODE_HOME/CLAUDE_CONFIG_DIR/XDG_*)；
 *   只有硬身份变化才以 'profile-changed' 阻断既有绑定，防止跨二进制或跨状态目录串会话。
 *
 * 持久化 `acpLaunchFingerprint` 仍保持原有字段形态以兼容既有 sidecar 绑定记录与历史基线。
 *
 * @module @zaimokuza/dsh-acp-adapter/domain/session/launch-fingerprint
 */
/// <reference types="node" />

import { createHash } from 'node:crypto'
import { effectiveRuntimeOf, type AcpStubAgentConfig } from './agent-config.ts'
import { executableOverrideEnvFor } from './executable-override-env.ts'
import { ACP_NATIVE_XDG_ENV_KEYS } from '../policy/sandbox.ts'
import { acpCanonicalHash16, type AcpLaunchFingerprint } from '../../persistence/sidecar.ts'

/** {@link acpLaunchFingerprint} 的输入。 */
export interface AcpLaunchFingerprintInput {
  /** 注册表 profile id（路由 `acp-<id>` 的 `<id>` 部分）。 */
  readonly profileId: string
  /** 该 profile 的当前配置。 */
  readonly config: AcpStubAgentConfig
  /** Stable parent environment; profile overrides are applied before hashing. Defaults to process.env. */
  readonly env?: Record<string, string | undefined>
}

export interface AcpLaunchEnvironmentInput {
  readonly config: AcpStubAgentConfig
  /** Compatibility-only fields accepted from older embedders; ignored. */
  readonly [key: string]: unknown
}

// Mirrors `@deepseek-ai/dsh-subprocess`'s `scrubbedParentEnv` rules so actual
// effective env comparison matches what a spawned ACP child process receives.
const SCRUBBED_SENSITIVE_ENV_PATTERN = /KEY|PASSWORD|SECRET|TOKEN/i
const SCRUBBED_DSH_ENV_PREFIX = 'DSH_'

function normalizeHardIdentityFingerprint(value: AcpLaunchFingerprint): AcpLaunchFingerprint {
  return {
    ...value,
    envKeys: [],
    explicitEnv: [],
    adapterVersion: null,
    wrappedCliVersion: null,
    mcpFingerprint: null,
  }
}

/**
 * One secret-free hard launch identity for a configured profile. Both route
 * registration and per-session runtime keys use this value. Non-identity
 * `config.env` tuning (such as compact thresholds or proxy vars that do not
 * alter native state dirs or executable overrides) keeps this identity stable
 * so saved bindings remain continuable without `ACP_PROFILE_CHANGED`.
 */
export function profileLaunchIdentityHash(
  profileId: string,
  config: AcpStubAgentConfig,
  env: Record<string, string | undefined> = process.env,
): string {
  const fingerprint = normalizeHardIdentityFingerprint(acpLaunchFingerprint({ profileId, config, env }))
  return createHash('sha256').update(JSON.stringify(fingerprint)).digest('hex').slice(0, 16)
}

/**
 * Secret-free canonical hash of the actual merged environment a child process
 * will receive (`scrubbed(parentEnv)` overlaid with `config.env`).
 *
 * - Identical when `config.env` explicitly writes a value already inherited from
 *   the scrubbed parent environment (e.g. `AGY_CLI_AUTO_COMPACT_OVERRIDE=250K`).
 * - Identical across key reordering and A -> B -> A reverts.
 * - Changes whenever the effective value seen by the child actually differs
 *   (including adding an explicit credential key that parent scrubbing removed,
 *   changing a threshold, or removing an override whose value differs from parent).
 */
export function effectiveLaunchEnvHash(
  config: Pick<AcpStubAgentConfig, 'env'>,
  parentEnv: Readonly<Record<string, string | undefined>> = process.env,
): string {
  const merged = new Map<string, string>()
  for (const [key, value] of Object.entries(parentEnv)) {
    if (
      value !== undefined &&
      !SCRUBBED_SENSITIVE_ENV_PATTERN.test(key) &&
      !key.toUpperCase().startsWith(SCRUBBED_DSH_ENV_PREFIX)
    ) {
      merged.set(key, value)
    }
  }
  for (const [key, value] of Object.entries(config.env)) {
    if (value !== undefined) merged.set(key, value)
  }
  const canonical = [...merged.entries()].sort(([left], [right]) => left.localeCompare(right))
  return createHash('sha256').update(JSON.stringify(canonical)).digest('hex').slice(0, 16)
}

/**
 * Reconstruct the pre-spawn environment.
 *
 * The subprocess host supplies the scrubbed parent environment as the spawn
 * base.  This function therefore returns only profile-configured overrides;
 * copying `process.env` here would turn scrubbed credentials back into an
 * explicit opt-in. Profile values are the explicit final override and may
 * include credential-shaped variables because that is a user configuration
 * choice.
 */
export async function acpLaunchEnvironment(input: AcpLaunchEnvironmentInput): Promise<Record<string, string>> {
  return { ...input.config.env }
}

// Persisted identity format: preserve the retired slot and original ordering so
// existing bindings retain their hash. This grants no access or launch override.
const NATIVE_STATE_ENV_KEYS = ['HOME', 'CODEX_HOME', 'KIMI_CODE_HOME', 'CLAUDE_CONFIG_DIR', ...ACP_NATIVE_XDG_ENV_KEYS]

function nativeStateEnvFingerprint(
  env: Readonly<Record<string, string | undefined>>,
): readonly { key: string; present: boolean; hash16?: string }[] {
  return NATIVE_STATE_ENV_KEYS.map((key) => {
    const value = env[key]
    return value === undefined
      ? { key, present: false }
      : { key, present: true, hash16: createHash('sha256').update(value).digest('hex').slice(0, 16) }
  })
}

/**
 * 组装完整 launch fingerprint（分量语义见模块头注释）。纯函数：相同输入恒等
 * 输出（所有列表排序固定），canonical 哈希因此稳定。
 */
export function acpLaunchFingerprint(input: AcpLaunchFingerprintInput): AcpLaunchFingerprint {
  // This is identity input only, never subprocess env overrides. The selected
  // state/override keys survive DSH parent scrubbing; explicit profile values
  // win just as they do at spawn. Ephemeral Teams launch overlays stay excluded.
  const env = { ...(input.env ?? process.env), ...input.config.env }
  const runtime = effectiveRuntimeOf(input.profileId, input.config)
  const overrideEnv = executableOverrideEnvFor(runtime)
  // Credential/environment references are intentionally not modeled by the
  // adapter. Native Agent Access inherits the process snapshot; old bindings
  // may still carry the nullable field for migration compatibility.
  const envRefs = null
  const executableOverride =
    overrideEnv === undefined
      ? null
      : {
          name: overrideEnv,
          present: env[overrideEnv] !== undefined && env[overrideEnv] !== '',
        }
  return {
    command: input.config.command,
    args: [...input.config.args],
    envKeys: Object.keys(input.config.env).sort(),
    explicitEnv: Object.entries(input.config.env)
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([key, value]) => ({ key, hash16: createHash('sha256').update(value).digest('hex').slice(0, 16) })),
    profileId: input.profileId,
    // Preserve the persisted field name and values for existing bindings.
    descriptorId: runtime ?? null,
    // descriptor 钉版已随 versionPolicy 移除：上游版本参考移交 registry 快照
    // （client/data/catalog.ts）；旧值只在兼容比较时归一化，原 binding 不改写。
    adapterVersion: null,
    wrappedCliVersion: null,
    envRefs,
    executableOverride,
    nativeStateEnv: nativeStateEnvFingerprint(env),
    // Native tool discovery is session-scoped; the live MCP key owns reconnection.
    mcpFingerprint: null,
  }
}

/** Ignore retired catalog versions, manual tool lists, and non-identity env overrides.
 * Saved bindings are never rewritten: fork evidence and mode intents still refer
 * to the exact persisted record. Hard execution identity (command, args, profile,
 * runtime, executable override, and native state directories) remains strictly enforced.
 */
export function acpLaunchFingerprintsCompatible(saved: AcpLaunchFingerprint, current: AcpLaunchFingerprint): boolean {
  return (
    acpCanonicalHash16(normalizeHardIdentityFingerprint(saved)) ===
    acpCanonicalHash16(normalizeHardIdentityFingerprint(current))
  )
}
