# 数值占位登记（STUB / TBD）

| 模块 | 项 | 当前占位 | 替换阶段 |
|---|---|---|---|
| `uaf-launcher/src/main.rs` | `SourceConfig.base_url` 与发布证书 `thumbprints` | 示例占位值 | Phase 5 发版前 |
| `data/uaf_config.toml` & `data/distilled_apex.toml` | 修正 1200+ 口径与上下层 200 封顶后的 `ref_score` / 蒸馏权重重标定 | 基于修正前口径标定 | 机制校准后 |
| `crates/uaf-core/src/game/restore.rs` | 真机插件 `uaf_trainingColor` 编码基数与扩展段字段实帧对拍 | 按旧 `Protocol.cpp`（`1..=3`）实现 | 真机联调时 |
