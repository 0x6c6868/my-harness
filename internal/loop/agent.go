package loop

import (
	"context"

	"github.com/0x6c6868/my-harness/internal/llm"
)

// Agent 保存多次任务可以共用的依赖和运行限制。
type Agent struct {
	client llm.Client
	opts   Options
}

func NewAgent(client llm.Client, opts Options) *Agent {
	return &Agent{client: client, opts: opts}
}

// AgentResult 同时提供生命周期信息和最后一次模型响应。
type AgentResult struct {
	RunResult
	Response llm.ChatResponse
}

// Run 为每个任务创建独立状态，避免不同任务共享对话历史。
func (a *Agent) Run(ctx context.Context, req llm.ChatRequest) (AgentResult, error) {
	run := agentRun{client: a.client, request: req}
	result, err := RunWithLifecycle(ctx, a.opts, run.step)
	return AgentResult{RunResult: result, Response: run.response}, err
}
