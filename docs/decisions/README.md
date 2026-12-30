# Architecture Decision Records (ADR)

本目录记录 `@zaimokuza/dsh-acp-adapter` 在协议桥接、会话连续性、持久化状态与跨插件协作上的关键架构决策。

| 编号 | 标题 | 状态 | 关键主题 |
| --- | --- | --- | --- |
| [ADR-0001](./0001-acp-turn-checkpoints-and-reclamation.md) | ACP 回合存档点、不可变 Fork 契约与级联回收边界 | Accepted | 温连接 `session/fork` 快照、不可变存档点派生、ContextOS 同会话分支绑定、`agy conversations clean` 安全回收 |
