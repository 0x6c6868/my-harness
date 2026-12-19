# my-harness

用 Go 从零搭建的轻量级 Agent Harness。当前支持单轮模型调用、工具请求解析、超时和中断控制。

## 快速开始

默认使用 DeepSeek。设置好环境变量 `MY_HARNESS_DEEPSEEK_API_KEY` 后，在项目根目录运行以下命令。

```bash
go run ./cmd/harness "你好"
```

[架构设计](docs/architecture.md) · [配置选项](internal/config/config.go)
