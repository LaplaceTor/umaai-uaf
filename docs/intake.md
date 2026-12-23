# UAF S0 机制核对清单（intake）

> 状态：**S0 通过**（所有机制与数值均已从 `../UmaAi` 逐行核对并落盘至 [`mechanism.md`](mechanism.md) 与 `data/scenario_uaf.json`）。

| # | 剧本形态 | 核对状态 | 落盘位置 |
|---|---|---|---|
| 1 | 阶段与决策点（78 回合、夏合宿、出道/URA 赛、StageId 投影） | **已确认** | [`mechanism.md`](mechanism.md) §1 |
| 2 | 53 动作空间与相谈合法性（含 `isXiangtanLegal` 完整边界） | **已确认** | [`mechanism.md`](mechanism.md) §2 |
| 3 | 三色训练等级、连击加成、红/蓝/黄 Buff 与失败率公式 | **已确认** | [`mechanism.md`](mechanism.md) §3–4、`data/scenario_uaf.json` |
| 4 | 5 届运动会胜线、单届/全胜奖励与终局结算 | **已确认** | [`mechanism.md`](mechanism.md) §5、`data/scenario_uaf.json` |
| 5 | 9 人头分布互斥、Link 角色与凉花 SSR/R 固有及 5 段出行 | **已确认** | [`mechanism.md`](mechanism.md) §6、`data/scenario_uaf.json` |
| 6 | 搜索（`RACE + APEX` + 峰值两阶段粗筛）与单头动作残差蒸馏 | **已确认** | [`mechanism.md`](mechanism.md) §7、`data/uaf_config.toml` |
| 7 | 在线帧协议 UAF 扩展段键名（非阻塞，S8 对接真机帧时核对） | **延后至 S8** | `docs/stubs.md` |
