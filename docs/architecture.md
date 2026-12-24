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
   │ HTTP Client │  │  (C · 上下文) │ │ (T · 工具契约)   │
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

## 核心执行链路（v0.1）

一次 `harness "<prompt>"` 的数据流固定为：

1. **装配阶段（`cmd/harness/main.go`）**：解析环境变量与 CLI 参数 → 创建 `llm.Client`、`tools.Registry`（注册 `read_file`、`write_file`、`run_shell`）、可选 `trace.Writer` → 监听 `SIGINT/SIGTERM` 生成 `sigCtx` → 调用 `agent.RunPrompt(sigCtx, prompt)`。
2. **任务初始化（`internal/loop/agent.go`）**：为本次任务创建独立的 `ctxmgr.Manager`（写入 `User` 消息）与 `agentRun`，记录 `run_start` 事件，进入 `RunWithLifecycle`。
3. **生命周期守卫（`internal/loop/lifecycle.go`）**：挂上总超时 `Timeout`，每轮循环前强制检查 `ctx.Err()` 与 `steps >= opts.MaxSteps`，确保控制流始终由确定性代码掌控。
4. **单步执行（`internal/loop/step.go`）**：
   - `ctxMgr.Build()` 组装发给模型的消息视图（索引 0 固定为 System Prompt）。
   - `client.Chat(ctx, req)` 请求模型，记录 `llm_call` 事件，累加 Token 并调用 `ctxMgr.AddAssistantMessage`。
   - **终止判定**：若 `len(ToolCalls) == 0`，且 `FinishReason != "length"`，返回 `done=true` 正常结束；若 `FinishReason == "length"`，返回 `ErrOutputTruncated` 报错终止。
   - **工具分发**：若存在 `ToolCalls`，按返回顺序串行调用 `executeToolCall`，记录 `tool_call` 事件并通过 `ctxMgr.AddToolResult` 回填，返回 `done=false` 进入下一轮。
5. **收尾落盘**：退出循环后记录 `run_end` 事件（含 `stop_reason`、总步数、总耗时、累计 Token 与错误）。

## 关键工程决策

### 1. 错误分层：可恢复工具错误 vs Harness 致命错误
- **工具级错误（不中止 Loop）**：未知工具名、非法 JSON 参数、文件不存在、命令退出码非 0、单条 `run_shell` 命令超时（子 `cmdCtx` 超时但父 `ctx` 仍存活）。此类错误会标记 `is_error=true` 写入 Trace，并作为 `role=tool` 的内容回填给模型，由模型自行决策修正或放弃。
- **Harness 级错误（立即中止 Loop）**：LLM 网络/鉴权/协议错误、`finish_reason == "length"` 输出截断、触达 `MaxSteps`、外层总超时（`StopTimeout`）或 `Ctrl+C` 中断（`StopInterrupted`）。

### 2. 上下文管理与协议合法性（`internal/ctxmgr`）
- **原件与视图分离**：内部 `history` 保留全量原始消息；`Build()` 输出供本次模型调用的截断/滑窗视图。
- **System Prompt 独立保护**：拒绝通过 `AddMessage` 混入 `RoleSystem`，`Build()` 时始终置于索引 0。
- **原子组滑窗淘汰**：将 `assistant(tool_calls)` 与其对应的全部 `tool` 结果绑定为不可拆分的原子组，淘汰旧历史时整组移除，杜绝孤儿 `tool` 消息导致 API 返回 HTTP 400。
- **默认预算**：`DefaultMaxHistoryChars = 240000`（约 60k～80k tokens），兼顾多文件代码分析与 Prompt Cache 稳定性。

### 3. `run_shell` 进程组超时清理（`internal/tools/run_shell.go`）
- 启动 `sh -c <command>` 时设置 `SysProcAttr{Setpgid: true}`，使子孙进程落在同一进程组。
- 自定义 `cmd.Cancel` 调用 `syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)` 整组强杀（忽略进程已退出的 `ESRCH`），并设置 `WaitDelay = 500ms` 防止孤儿进程占住 stdout/stderr 管道拖死 `cmd.Run()`。
- 严格区分外层父 `ctx.Err()`（整轮中止）与单次命令子 `cmdCtx.Err()`（超时作为工具错误回填模型）。

### 4. JSONL Trace 即时刷盘（`internal/trace/trace.go`）
- 统一 4 类事件：`run_start`、`llm_call`、`tool_call`、`run_end`，公共元信息包含 `ts`（UTC RFC3339Nano）、`run_id`、`step`、`type`、`duration_ms`。
- 每次 `Write()` 加锁序列化后立即 `bufio.Writer.Flush()` 到操作系统页缓存，确保进程异常退出、超时或中断时不丢失最后几步现场。
- 严禁记录 API Key 等敏感信息。

## v0.1 边界约定

1. **零重框架依赖**：仅用 Go 标准库实现 HTTP 调用、JSON 编解码、工具分发与 JSONL 日志。
2. **协议与扩展**：`internal/llm` 抽象 `Client` 接口，默认对接 DeepSeek（OpenAI Chat Completions 兼容协议）；通过 `config.Config.Provider` 预留原生 Anthropic / Gemini 协议扩展点。
3. **工具与调用分离**：`tools.Definition` 为静态能力说明书（未来 MCP `tools/list` 同样映射为 `Definition`），`llm.ToolCall` 为运行时模型发出的具体调用指令。
4. **避免包名冲突**：上下文管理包命名为 `internal/ctxmgr`，避免与 Go 标准库 `context` 冲突。
