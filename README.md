# my-harness

用 Go 零第三方依赖从零搭建的轻量级 Agent Harness。

当前处于 **v0.1（最小可控闭环）**：已实现多步 Agent Loop、上下文管理与截断、3 个基础内置工具、JSONL 轨迹落盘、超时与中断控制及离线单测。

## 核心能力（v0.1）

- **受控多步循环（`internal/loop`）**：基于 `MaxSteps`、总超时（`Timeout`）和 `SIGINT/SIGTERM` 守卫的确定性控制流；区分工具级可恢复错误与 Harness 级致命错误；显式拦截 `finish_reason == "length"` 截断。
- **上下文管理（`internal/ctxmgr`）**：System Prompt 独立保护不参与裁剪；超长工具输出头尾+关键词提取截断；按「`assistant(tool_calls)` + 对应 `tool` 结果」不可拆分原子组滑窗淘汰。
- **3 个内置工具（`internal/tools`）**：`read_file`、`write_file`、`run_shell`（基于工作目录解析路径，支持独立进程组 `Setpgid` + 负 PID `SIGKILL` 超时清理）。
- **JSONL Trace（`internal/trace`）**：记录 `run_start`、`llm_call`、`tool_call`、`run_end` 4 类事件，逐条 `Flush()` 防止异常退出丢现场。
- **OpenAI 兼容客户端（`internal/llm`）**：默认对接 DeepSeek（`deepseek-chat`），支持 `--debug` 打印完整 HTTP 请求与原始响应 JSON。

## 目录结构

```text
cmd/harness/        CLI 入口与信号/参数装配
internal/config/    默认配置与环境变量加载/校验
internal/llm/       OpenAI Chat Completions 兼容 HTTP 客户端与类型
internal/ctxmgr/    消息历史管理、原子组滑窗、超长工具输出截断
internal/tools/     Tool 接口、Registry 与 read_file/write_file/run_shell
internal/trace/     即时刷盘 JSONL 轨迹记录器
internal/loop/      Agent、RunWithLifecycle 守卫与单步执行循环
docs/               架构设计文档
```

## 快速开始

默认使用 DeepSeek，先设置环境变量 `MY_HARNESS_DEEPSEEK_API_KEY`（也可通过 `HARNESS_PROVIDER`、`HARNESS_BASE_URL`、`HARNESS_API_KEY`、`HARNESS_MODEL` 覆盖）：

```bash
# 基本运行
go run ./cmd/harness "列出当前目录的 Go 文件并简述职责"

# 指定工作目录、输出 JSONL Trace，并打印原始 HTTP 报文
go run ./cmd/harness \
  --workdir /path/to/repo \
  --trace ./traces \
  --max-steps 15 \
  --timeout 2m \
  --debug \
  "运行 go test ./... 并定位失败原因"
```

### CLI 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--workdir` | 当前目录 | 工具执行的工作目录（覆盖 `HARNESS_WORKDIR`） |
| `--trace` | 空（关闭） | JSONL Trace 文件路径或目录（覆盖 `HARNESS_TRACE_FILE`） |
| `--model` | `deepseek-chat` | 模型名称（覆盖 `HARNESS_MODEL`） |
| `--temperature` | `0.2` | 采样温度 `0~2`（覆盖 `HARNESS_TEMPERATURE`） |
| `--max-steps` | `15` | 最大循环步数（覆盖 `HARNESS_MAX_STEPS`） |
| `--max-repeated-failures` | `3` | 同工具同参数（JSON 规范化）连续失败停止阈值（覆盖 `HARNESS_MAX_REPEATED_FAILURES`） |
| `--long-running` | `false` | 开启长任务模式：读取工作区 `progress.json` 快照或引导初始化，按一次一个功能推进 |
| `--timeout` | `2m` | 单次运行总超时（覆盖 `HARNESS_TIMEOUT`） |
| `--debug` | `false` | 将格式化 HTTP 请求与原始响应 JSON 输出到 stderr |

## 测试与验证

```bash
# 离线全量单元测试（无网络请求）
go test -v -count=1 ./...

# 静态检查与构建
go vet ./... && go build ./...
```

## 文档

- [架构设计（v0.1）](docs/architecture.md)
- [配置项与环境变量](internal/config/config.go)
