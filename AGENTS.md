# umaai-uaf 项目规则

## 对话与工作规范

1. **语言**：使用中文回答，保持简洁。
2. **大量分析用子代理**：分析大量代码或数据时，派发子代理提取结论。
3. **选型交由用户**：涉及未确认的领域知识或方案选型时，先给出选项供用户决定再实施。
4. **提案先做减法**：提出方案前先从「做减法」的角度审视。
5. **编码前确认方案**：每阶段实际编码前，先总结方案并向用户确认，确认后再动手。

## 项目指针与范围

- **引擎边界**：非必要不动 `umaai-next`；涉及引擎契约接口时读 `../umaai-next/docs/scenario/{contracts,README}.md`。
- **架构与落点**：新增模块、调整 crate 依赖、定位代码前先读 [ARCHITECTURE.md](ARCHITECTURE.md)。
- **文档与提交同步**：更新文档或进入提交准备前先读 [docs/README.md](docs/README.md)。

## 编码、测试与工具纪律

- **Rust 规范**：`Result` 优先（非测试与非临时代码禁用 `unwrap` / `panic`，越界直接报错）；固定结构建新类型；新增公开 API 须配只描述当前行为与契约的 `rustdoc`。
- **测试规范**：测试取仓根统一经 `uaf_core::testing`；Release 档跑 binary；测试与验收闭环须一并运行 `deslop-please --allow .deslop-please.allow`。
- **Cargo 纪律**：在仓根直接运行 `cargo`；同一 `target` 一次只跑一个 cargo；日常 `fmt --all --check`、`clippy --workspace --all-targets -- -D warnings`、`test` 加 `--offline`。
- **Git 提交**：待用户确认全部调整后再进入提交准备；禁止主动 `commit` 或 `push`。
