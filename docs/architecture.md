# my-harness 架构设计（v0.1）

## 整体模块图

```text
                ┌──────────────────┐      ┌──────────────────┐
                │   cmd/harness    │      │  internal/config │
                │    CLI 入口      │◄─────┤ Provider/BaseURL │
                └────────┬─────────┘      │ Model/MaxSteps   │
                         │ 装配并启动      └──────────────────┘
                         ▼
         ┌───────────────────────────────────────────┐
         │         internal/loop (L · 主循环)         │
         │ 组装上下文 → 调 LLM → 分发工具 → 回填 → 终止 │
         └───────┬─────────────┬─────────────┬───────┘
                 │             │             │
        调用模型 ▼    组装消息 ▼    分发工具 ▼
   ┌─────────────┐  ┌──────────────┐  ┌──────────────────┐
   │ internal/llm│  │internal/ctxmgr│ │  internal/tools  │
   │ HTTP Client │  │  (C · 上下文) │ │  (T · 工具契约)   │
   │ OpenAI 兼容 │  │ v0.1: 历史截断│ │ Definition/Tool  │
   └─────────────┘  │ v0.2: 压缩记忆│ │ Registry + 3内置 │
                    └──────────────┘  └────────┬─────────┘
                                               │
                 ┌──────────────┐              │ v0.3+ 隔离执行
                 │internal/trace│              ▼
                 │ (O · JSONL)  │     ┌──────────────────┐
                 └──────┬───────┘     │ internal/sandbox │
                        │ v0.5 归因   │  (E+G · 虚线预留) │
                        ▼             └──────────────────┘
                 ┌──────────────┐
                 │  cmd/eval    │
                 │ (V · 虚线预留)│
                 └──────────────┘
```

## v0.1 设计约定

1. **零重框架依赖**：仅用 Go 标准库实现 HTTP 调用、JSON 编解码、工具分发与 JSONL 日志。
2. **协议与扩展**：`internal/llm` 抽象 `Client` 接口，默认对接 DeepSeek（走 OpenAI Chat Completions 兼容协议，同步兼容 OpenAI / Gemini 兼容端点与本地模型）；通过 `config.Config.Provider` 预留接入 Anthropic / Gemini 原生协议的扩展点。
3. **工具与调用分离**：
   - `tools.Definition`：静态工具能力说明书（启动时注册，未来 MCP `tools/list` 同样转成 `Definition`）。
   - `llm.ToolCall`：运行时模型输出的某一次具体调用指令（含 `ID`、`Name`、`Arguments`）。
4. **避免包名冲突**：上下文管理包命名为 `internal/ctxmgr`，避免与 Go 标准库 `context` 冲突。
