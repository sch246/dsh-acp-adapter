# ADR-0001: ACP 回合存档点、不可变 Fork 契约与级联回收边界

- **状态**：Accepted
- **日期**：2026-12-30
- **涉及模块**：
  - `src/persistence/checkpoints.ts` / `src/persistence/sidecar.ts`
  - `src/runtime/session/session-runtime.ts`
  - `src/runtime/process/agy-conversation-reclaim.ts`
  - `src/host/composition/profile-adapter.ts` / `src/host/composition/installed-profile-registry.ts`
  - `src/remote/service.ts` / `src/contract/remote.ts`

---

## 1. 背景与问题

在支持 ACP `session/fork` 的 Agent（如 Antigravity CLI `agy acp`）中，对话历史与工具执行上下文由 Agent 原生进程与本地会话存储（`~/.gemini/antigravity-cli/brain/<uuid>`）持有。用户在对话过程中编辑任意历史用户消息并「重新发送」或「分叉并发送」时，必须同时满足四项硬约束：

1. **零伪造文本重放**：不得将整段历史压成纯文本灌入空白 `session/new` 冒充原生上下文，也不得用非原生的压缩逻辑篡改 Agent 自有上下文（压缩 100% 保持 Agent 原生 `/compact` 与内部机制）。
2. **同一位置可反复编辑与再分叉**：用户对第 $k$ 条用户消息点「重新发送」或「分叉并发送」后，未来仍可能回到同一条消息再次修改重发或拉出第 3 条分支；存档点本身绝不能被某一次重发直接续写污染。
3. **同会话多分支热切换**：ContextOS 支持同一 DSH 会话内的分支树游标切换（`cursor.set`），各分支 tip 必须各自绑定独立的活跃 `acpSessionId`，切换游标后继续输入自然接续对应分支的原生会话。
4. **可控磁盘增长与精确级联清理**：每次 `session/fork` 都会在磁盘产生一份原生会话副本；手动删除单个存档点、`windowed` 策略滑窗淘汰、或 `replaceSubtree` 截断下游子树（含嵌套子分支）时，必须安全回收无引用的原生会话磁盘目录，同时绝不误删任何仍在使用的分支或父存档点。

---

## 2. 核心架构决策

### 2.1 松耦合跨插件契约（Cordis `'dshAcp'` 服务边界）

`dsh-acp-adapter` 与 `dsh-context-os` 之间**严禁**跨仓直接 import 私有文件或直接读写对方的 SQLite 数据库。全部协作收敛于 `'dshAcp'` 服务（`AcpRemoteService`）上的明确契约方法：

- 能力发现与策略配置：`checkpointCapableProviderRoutes`、`getCheckpointPolicy`、`setCheckpointPolicy`、`getSessionCheckpointState`
- 回合落点锚定：`anchorTurnPlacement`
- 存档点删除与分支准备/切换：`deleteCheckpoint`、`prepareCheckpointBranch`、`switchBranchTip`

### 2.2 回合末温连接拍快照（Warm-Connection Turn-End Snapshot）

当支持 `sessionCapabilities.fork` 的会话完成一轮正常 `runtime.prompt`（`stopReason === 'end_turn'`、非 abort、终态正常）且存档策略不为 `'disabled'` 时：

- 在 `AcpProfileAdapter` 向宿主 `AgentLoop` 吐出终态 `finish` chunk **之前**，趁 `AcpSessionRuntime` 的 ACP 连接已排空本轮请求且处于温连接空闲态（`!runtime.isBusy`），直接调用 `connection.forkSession(currentAcpSessionId, { cwd, mcpServers: [] })`。
- 原工作会话 `currentAcpSessionId` 继续作为当前分支活跃 tip，而新派生出的 `checkpointAcpSessionId` 作为**只读不可变快照**写入 `sidecar.sqlite` 的 `acp_checkpoints` 表，并在随后 `ContextOS` 的 `onStepCommitted` / `onTurnEnded` 回调 `anchorTurnPlacement` 时与 `anchor_placement_id` 精确绑定。
- 优势：单次温连接 RPC 耗时约数十毫秒，完全避开冷启动握手、`parent-not-idle` 竞态以及跨进程状态不一致，且保证在 `finish` 到达宿主前存档点已落盘。

### 2.3 三档运行时存档策略（`acp_checkpoint_policy`）

存档策略持久化于 `sidecar.sqlite`，支持运行时动态切换（无需修改 `cordis.patch.yml` 或重启实例）：

1. **`every-turn-persistent`（默认）**：每轮正常落定均创建不可变快照，且永不自动淘汰（无数量上限、无 TTL 过期），最大化保障任意历史轮次的可回溯编辑性。
2. **`windowed`**：按单会话上限 `maxPerSession`（默认 `16`）、近期密集保护窗口 `recentDenseCount`（默认 `6`）与可选 `ttlMs` 执行「近密远疏」淘汰——优先保留最新快照与最早锚点，淘汰中间局部冗余度最高（相邻 `turnOrdinal` 间距最小）的旧快照，并自动触发无引用 UUID 磁盘回收。
3. **`disabled`**：暂停在回合末自动新建快照；此前已保存的快照依然有效，且第 1 条用户消息始终可通过空白起点（`session/new`）编辑重发或分叉。

### 2.4 不可变 Fork 铁律（Snapshot Immutability & Blank Origin）

`prepareCheckpointBranch` 严格区分两类起点，且**永不直接向存档点快照发送 `session/prompt`**：

- **第 1 条用户消息（`anchorPlacementId === null`）**：走空白起点（复用 `rebindBlank` 语义置入 `rebind-blank` 标记，阻断 `undeliveredStart` 历史文本重放），下一步 `AgentLoop` 启动干净的 `session/new` 并仅发送修改后的首条用户消息，同时保留其他分支在 `acp_branch_bindings` 中的绑定不受影响。
- **后续用户消息（`anchorPlacementId !== null`）**：定位前序回合存档点 `C`，从 `C.checkpointAcpSessionId` **再次执行 `session/fork`** 派生出全新的工作会话 `S_work`（优先复用当前空闲温连接的 `forkOntoSelf`，冷态自动回退独立启动 `runtime.fork`），将当前活跃 `bindings` 切换至 `S_work`，而 `C.checkpointAcpSessionId` 保持原封不动。因此同一用户消息位置可无限次重复「重新发送」或「分叉并发送」。

### 2.5 分支游标唯一活跃 Tip 约束（`acp_branch_bindings`）

- `acp_branch_bindings` 记录 `(dsh_session_id, tip_placement_id) -> live acp_session_id` 及完整 `AcpBindingData` 快照。
- **单工作会话单 Tip 铁律**：当某个工作会话 `S_A` 从回合 `P_1` 正常线性推进到回合 `P_2` 时，`S_A` 内部已包含第 2 轮上下文，不再代表 `P_1`；因此 `upsertBranchBinding` / `anchorTurnPlacement` 在同一 SQLite 事务内自动移除 `(dsh_session_id, acp_session_id = S_A)` 在旧 `P_1` 上的 tip 记录，仅将 `S_A` 绑定在最新叶节点 `P_2`。
- 若用户随后将游标切回中间节点 `P_1`（`switchBranchTip`），因 `P_1` 已无活跃 tip 绑定，适配器自动走 fallback 从 `P_1` 的不可变存档点 `C_1` 派生新工作会话 `S_B`，彻底杜绝跨分支上下文串味。

### 2.6 引用计数保护与级联清理边界（`agy conversations clean`）

删除单个存档点（`deleteCheckpoint`）、`windowed` 滑窗淘汰、以及 `prepareCheckpointBranch(mode: 'replaceSubtree', reclaimPlacementIds)` 截断子树时，遵循两阶段安全回收：

1. **SQLite 引用完整性过滤（`filterReclaimableUuids`）**：
   - `reclaimPlacements` 强制剔除 `protectedAnchorPlacementId`（绝不误删本次分叉所依赖的父存档点）。
   - 从 `acp_checkpoints` 与 `acp_branch_bindings` 移除目标行后，对待回收的每个候选 ID 校验严格 UUID 正则（`/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i`），并全表扫描确认其**不再出现在**任何存活的 `acp_checkpoints`、`acp_branch_bindings` 或活跃 `bindings`（处于 `rebind-blank` 已显式放弃旧绑定的会话除外）。
2. **宿主 `SubprocessSeam` 无 Shell 回收（`reclaimAntigravityConversations`）**：
   - 先释放仍持有待回收 `acpSessionId` 的空闲内存 runtime；
   - 解析 `agy` 可执行文件时严格遵守 `executableOverrideEnvFor('antigravity')`（`REFINED_AGY_ACP_BIN`），通过宿主 `SubprocessSeam.spawn` 以纯参数数组 `[executable, 'conversations', 'clean', '--yes', uuid]`（零 shell 拼接、有界超时）清理磁盘会话。回收失败仅记结构化告警，绝不反向破坏已提交的主链路状态。

### 2.7 跨分支切换与派生会话的模型/模式收据继承（`bindingEpoch` 状态连续性）

`dsh-acp-adapter` 的模型防串改门禁（`classifyNamedBindingModelContinuation`）以 `acpCanonicalHash16(modeIntentBindingKey(binding))`（内含 `bindingEpoch`）为键，在 `managed_model_turns`、`mode_intents` 与 `managed_model_intents` 中校验冷恢复进程的模型合法性。真机冷恢复场景下存在两条反直觉约束，绝不可删改：

1. **`activateBranchTipBinding` 必须克隆 `bindingKey` 作用域状态（`cloneBindingScopedState`）**：切回已有分支会关闭前序分支 runtime 并递增 `generation` 与 `bindingEpoch`。若不将原分支模板 `bindingKey` 下的 `managed_model_turns` 收据、`managed_model_failure_acknowledgements`、`mode_intents`、`managed_model_intents` 与 `sessionControls` 克隆至新 `bindingEpoch`（并回写 `acp_branch_bindings` 的最新 `bindingPayload`），下一轮冷启动 `agy acp` 时进程初始默认模型（如 `gemini-4-neon`）与分支历史模型（如 `gemini-helium`）尚未走到 `convergeConfig` 对齐，会因查不到新 `bindingEpoch` 收据且 `establishedAt` 已刷新而直接抛出 `ACP_MODEL_SWITCH_UNAVAILABLE`。
2. **`forkWorkingSessionFromCheckpoint` 新派生工作会话初始 `committedPromptOrdinal` 必须置 `0`**：与原生 `session/fork` 一致，从存档点派生出的全新工作 `acpSessionId` 尚未在自身绑定下提交过任何 prompt；将其 `committedPromptOrdinal` 归一为 `0`（同时继承 `mode_intents` / `managed_model_intents`），可确保冷态分叉后的首轮请求直接进入 `convergeConfig` 应用目标模型，不会误撞 `committedPromptOrdinal > 0` 的旧会话收据门禁。

---

## 3. 守护测试与演进约束

- 核心单测守护：`test/unit/host/acp-checkpoints.spec.ts`
- Typert Remote 契约守卫：`test/contracts/bypass-api.spec.ts`、`test/contracts/typert-codecs.spec.ts`、`test/integration/host/health.spec.ts`
- 后续若接入其他支持 `sessionCapabilities.fork` 的 ACP Agent（如支持原生会话分叉的新 CLI），`acp_checkpoints` / `acp_branch_bindings` / 温连接 `snapshotFork` / 不可变 `forkWorkingSessionFromCheckpoint` 均直接通用；仅磁盘 CLI 回收步骤按 `effectiveRuntimeOf(profileId, config)` 分发对应 Agent 的本地清理器。
