package loop

import (
	"context"

	"github.com/0x6c6868/my-harness/internal/llm"
)

// agentRun 只保存一次任务内各步骤共享的状态。
type agentRun struct {
	client   llm.Client
	request  llm.ChatRequest
	response llm.ChatResponse
}

// step 执行一轮模型调用。当前只展示工具请求，尚未执行工具或回填结果。
func (r *agentRun) step(ctx context.Context, _ int) (bool, error) {
	resp, err := r.client.Chat(ctx, r.request)
	if err != nil {
		return false, err
	}
	r.response = resp
	return true, nil
}
