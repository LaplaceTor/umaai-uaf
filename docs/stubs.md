# 数值占位登记（STUB / TBD）

| 模块 | 项 | 当前占位 | 替换阶段 |
|---|---|---|---|
| `data/scenario_uaf.json` | 完整 `TrainingBasicValue[3][5][5][7]`、运动会胜线与奖励、红/蓝/黄 buff 表 | 最小 1 档样例表 | S2 |
| `data/uaf_config.toml` | `[search]`、`[search.apex]`（UAF 标定后的 `temperature` / `ref_score`）、`[decks.*]` | 仅 `sample_order` | S2 / M2 |
| `uaf-launcher/src/main.rs` | `SourceConfig.base_url` 与发布证书 `thumbprints` | 示例占位值 | Phase 5 发版前 |
