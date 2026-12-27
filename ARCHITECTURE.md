# 架构概览（ARCHITECTURE）

本仓是「U.A.F. Ready GO!（`uaf` / scenarioId `7`）」的 Rust 六 crate workspace，通过并列目录 `../umaai-next/`（后续可切为 Git Submodule `umaai_next/`）按 `path` 引用引擎稳定面。

## 1. Crate 拓扑与依赖边界

```text
uaf-launcher (bin: uaf-ai) ──(子进程调度)──▶ uaf-cli (bin: uaf)
   └─ 仅依赖 umaai-launcher，不依赖本仓业务 crate

uaf-cli   ──▶ uaf-ai ──┐
uaf-tools ──▶ uaf-sim ─┼─▶ uaf-core ──▶ umaai-next (umaai-core / umasim / umaai)
              └─ uaf-ai┘
```

- **单向依赖，禁止反向依赖**：`uaf-core` 不得依赖业务 crate；`uaf-sim` 与 `uaf-ai` 互不依赖且不得依赖 `uaf-cli`；`uaf-launcher` 保持零业务依赖。
- **不碰引擎仓**：接入与维护剧本时 `umaai-next` 的 `git diff` 应为空。
- **范围裁剪**：生产搜索锁定 `scheme = "race"`，支持 `Mean / APEX / D-ARC (IF-Paired J-Race)` 显式双模式切换（`[search] mode`）、多选事件搜索（`[search] event`）、分卡组权重覆盖（`[decks.<name>]`）与单头动作残差蒸馏（`heads/distilled_head.rs`）；不建复盘模块（`review`）与 SAU 备选分支。

## 2. 架构硬约束

- **契约 trait impl 不可拆文件**：`Game` / `TrainingValueSource` / `ActionEnum` 整体落在 `game/traits.rs`；Phase 4 后 `FlatSearchGame` 整体落在 `search/game.rs`。
- **`Deref` 底座不得与契约同名**：`BaseGame` 公开方法不得与 `Game` 契约方法同名。
- **可见性分级**：crate 内跨模块标 `pub(crate)`；跨 crate 消费面标 `pub`。
- **数据与配置注入**：lib 侧不写死路径；`uaf_config.toml` 未知键严格报错，支持工作目录覆盖合并。
- **`StageId` 显式赋号**：对外投影枚举值只增不改。
- **呈现与决策分离**：`UafView` 为纯只读值快照，不混入呈现文本或候选预览。
