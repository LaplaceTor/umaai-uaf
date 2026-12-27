# UAF 剧本仓文档索引

> 本目录记录 UAF（`uaf` / scenarioId `7`）的机制、核对清单、决策与验证；通用接入规范见 `../umaai-next/docs/scenario/`。
> **目标生产范式**：`scheme = "race"` + 显式风险模式切换（`[search] mode = "mean" | "apex" | "darc"`）+ 多选事件搜索（`[search] event = true`）+ 分卡组权重（`[decks.<name>]`）+ 单头纯栈动作残差蒸馏（`data/distilled_apex.toml`）；不含复盘模块与 SAU 分支。

| 文档 | 职责 |
|---|---|
| [`intake.md`](intake.md) | S0 阻塞闸门：从旧版 C++ `UmaAi` 提取的 7 大剧本形态核对清单 |
| [`stubs.md`](stubs.md) | 数值占位（`STUB` / `TBD`）登记表 |
| [`todo.md`](todo.md) | 当前阶段活跃待办清单 |
| [`adr/`](adr/) | 架构与核心算法范式决策记录 |
