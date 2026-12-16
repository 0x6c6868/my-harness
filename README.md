# my-harness

一个用 Go 从零构建的轻量级 **Agent Harness** 实战项目，用于系统实践智能体工程核心机制：Agent Loop、上下文工程、工具协议、沙箱安全与评估体系。

## 设计原则

- **零重框架依赖**：直接掌控 LLM HTTP/SSE 协议、消息序列与主循环，保持逻辑透明可控。
- **渐进式演进**：每个里程碑只解决一个核心工程痛点，可独立运行和验证。
- **可观测与可评测**：从早期就记录完整调用轨迹（trace），用真实用例 Eval 驱动迭代。

## 演进路线图

- [ ] **v0.1 · 最小可用循环**：LLM Client + Agent Loop + 3 个基础工具（`read_file` / `write_file` / `run_shell`）+ 原始 Trace 日志
- [ ] **v0.2 · 上下文工程**：工具长输出截断、历史消息摘要压缩、Prompt Cache 前缀稳定化
- [ ] **v0.3 · 安全与隔离**：工作区路径边界、危险命令审批拦截、基础沙箱执行
- [ ] **v0.4 · 扩展与持久化**：Skills 按需加载、MCP 接入、会话状态持久化与断点恢复
- [ ] **v0.5 · 评估闭环（Eval）**：真实任务评测集、成功率/步数/Token 消耗统计

## 目录规划

```text
my-harness/
├── cmd/harness/        # CLI 入口
├── internal/           # 后续逐步拆分 loop / llm / tools / context / sandbox / trace
├── docs/               # 架构设计与决策记录（ADR）
├── evals/              # 评测用例与基准
├── AGENTS.md           # 协作开发约定
├── go.mod
└── README.md
```

## 快速开始

```bash
go run ./cmd/harness
```
