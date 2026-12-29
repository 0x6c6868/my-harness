package loop

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/0x6c6868/my-harness/internal/ctxmgr"
	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/tools"
	"github.com/0x6c6868/my-harness/internal/trace"
)

// agentRun 保存单次任务执行期间的局部状态。
type agentRun struct {
	runID               string
	client              llm.Client
	model               string
	temperature         float64
	ctxMgr              *ctxmgr.Manager
	tools               *tools.Registry
	fallbackTools       []llm.ToolSpec
	tracer              *trace.Writer
	maxToolChars        int
	maxContextTokens    int
	thresholdTokens     int
	maxRepeatedFailures int
	lastFailedSig       string
	consecutiveFailures int
	promptHistoryLen    int // 上次成功的主请求覆盖的原始历史长度

	response   llm.ChatResponse
	totalUsage llm.Usage
}

// step 执行一轮完整的「组装上下文 -> 调 LLM -> 续跑/终止判定 -> 串行执行工具并回填」。
func (r *agentRun) step(ctx context.Context, stepNum int) (bool, error) {
	resp, err := r.chatStep(ctx, stepNum)
	if err != nil {
		return false, err
	}

	r.response = resp
	r.promptHistoryLen = r.ctxMgr.HistoryLen()
	r.ctxMgr.AddAssistantMessage(resp.Message)

	// 无工具调用：仅在非截断时自然结束；finish_reason == "length" 视为截断异常。
	if len(resp.Message.ToolCalls) == 0 {
		if resp.FinishReason == "length" {
			return false, ErrOutputTruncated
		}
		return true, nil
	}

	// 有工具调用：按返回顺序串行执行并逐个回填，确保每个 call_id 都有对应 tool 结果。
	for idx, tc := range resp.Message.ToolCalls {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return false, ctxErr
		}
		isErr, err := r.executeToolCall(ctx, stepNum, tc)
		if err != nil {
			return false, err
		}
		if r.recordToolOutcome(tc, isErr) {
			if err := r.skipRemainingToolCalls(stepNum, resp.Message.ToolCalls[idx+1:]); err != nil {
				return false, err
			}
			return false, fmt.Errorf("%w: tool %q failed %d consecutive times with identical arguments",
				ErrRepeatedFailure, tc.Function.Name, r.consecutiveFailures)
		}
	}

	return false, nil
}

// chatStep 在同一步内完成预防性压缩、主请求以及至多一次超窗补救。
func (r *agentRun) chatStep(ctx context.Context, step int) (llm.ChatResponse, error) {
	req := llm.ChatRequest{
		Model:       r.model,
		Temperature: r.temperature,
		Messages:    r.ctxMgr.Build(),
		Tools:       r.toolSpecs(),
	}
	estimated := ctxmgr.EstimateTokens(req)
	if last := r.response.Usage.PromptTokens; last > 0 {
		estimated = max(estimated, last+r.ctxMgr.AddedTokens(r.promptHistoryLen))
	}
	if estimated >= r.thresholdTokens {
		if err := r.compact(ctx, step, &req, estimated, false); err != nil {
			return llm.ChatResponse{}, err
		}
	}
	resp, err := r.callMain(ctx, step, req)
	if !llm.IsContextLengthExceeded(err) {
		return resp, err
	}
	if err := r.compact(ctx, step, &req, ctxmgr.EstimateTokens(req), true); err != nil {
		return llm.ChatResponse{}, fmt.Errorf("loop: context length exceeded, emergency compaction: %w", err)
	}
	resp, err = r.callMain(ctx, step, req)
	if llm.IsContextLengthExceeded(err) {
		return resp, fmt.Errorf("loop: context length still exceeded after compaction: %w", err)
	}
	return resp, err
}

func (r *agentRun) callMain(ctx context.Context, step int, req llm.ChatRequest) (llm.ChatResponse, error) {
	if err := ctx.Err(); err != nil {
		return llm.ChatResponse{}, err
	}
	start := time.Now()
	resp, err := r.client.Chat(ctx, req)
	if ctxErr := ctx.Err(); ctxErr != nil {
		err = ctxErr
	}
	normalizeToolCallIDs(step, resp.Message.ToolCalls)
	r.totalUsage.Add(resp.Usage)
	_ = r.tracer.Write(trace.Event{
		RunID:      r.runID,
		Step:       step,
		Type:       trace.EventLLMCall,
		DurationMS: time.Since(start).Milliseconds(),
		LLMCall: &trace.LLMCallData{
			MessageCount: len(req.Messages),
			Messages:     req.Messages,
			Content:      resp.Message.Content,
			ToolCalls:    resp.Message.ToolCalls,
			FinishReason: resp.FinishReason,
			Usage:        resp.Usage,
			Error:        errString(err),
		},
	})
	return resp, err
}

func (r *agentRun) executeToolCall(ctx context.Context, stepNum int, tc llm.ToolCall) (bool, error) {
	callID := tc.ID
	toolName := tc.Function.Name
	rawArgs := strings.TrimSpace(tc.Function.Arguments)

	start := time.Now()
	output, isErr, execErr := r.invokeTool(ctx, toolName, rawArgs)
	dur := time.Since(start)

	// 若父级 ctx 在工具执行期间被取消/总超时，直接作为 Harness 侧错误中止循环。
	if ctxErr := ctx.Err(); ctxErr != nil {
		_ = r.tracer.Write(trace.Event{
			RunID:      r.runID,
			Step:       stepNum,
			Type:       trace.EventToolCall,
			DurationMS: dur.Milliseconds(),
			ToolCall: &trace.ToolCallData{
				CallID:    callID,
				Name:      toolName,
				Arguments: tc.Function.Arguments,
				IsError:   true,
				Error:     ctxErr.Error(),
			},
		})
		return true, ctxErr
	}

	outputChars := len([]rune(output))
	_ = r.tracer.Write(trace.Event{
		RunID:      r.runID,
		Step:       stepNum,
		Type:       trace.EventToolCall,
		DurationMS: dur.Milliseconds(),
		ToolCall: &trace.ToolCallData{
			CallID:      callID,
			Name:        toolName,
			Arguments:   tc.Function.Arguments,
			Output:      output,
			OutputChars: outputChars,
			Truncated:   outputChars > r.maxToolChars,
			IsError:     isErr,
			Error:       errString(execErr),
		},
	})

	return isErr, r.ctxMgr.AddToolResult(callID, toolName, output)
}

func (r *agentRun) recordToolOutcome(tc llm.ToolCall, isErr bool) bool {
	if !isErr {
		r.lastFailedSig = ""
		r.consecutiveFailures = 0
		return false
	}
	sig := canonicalToolCallKey(tc.Function.Name, tc.Function.Arguments)
	if sig == r.lastFailedSig {
		r.consecutiveFailures++
	} else {
		r.lastFailedSig = sig
		r.consecutiveFailures = 1
	}
	return r.maxRepeatedFailures > 0 && r.consecutiveFailures >= r.maxRepeatedFailures
}

func (r *agentRun) skipRemainingToolCalls(stepNum int, remaining []llm.ToolCall) error {
	for _, tc := range remaining {
		output := fmt.Sprintf("tool skipped (%s): stopped due to repeated tool failure limit (%d)",
			tc.Function.Name, r.maxRepeatedFailures)
		_ = r.tracer.Write(trace.Event{
			RunID: r.runID,
			Step:  stepNum,
			Type:  trace.EventToolCall,
			ToolCall: &trace.ToolCallData{
				CallID:      tc.ID,
				Name:        tc.Function.Name,
				Arguments:   tc.Function.Arguments,
				Output:      output,
				OutputChars: len([]rune(output)),
				Skipped:     true,
			},
		})
		if err := r.ctxMgr.AddToolResult(tc.ID, tc.Function.Name, output); err != nil {
			return err
		}
	}
	return nil
}

// normalizeToolCallIDs 在 Assistant 消息进入历史前统一裁剪并补齐空 ID（同时避免同批碰撞），
// 确保执行、skipped 补齐、Trace 与 Session 共享完全一致的 call_id。
func normalizeToolCallIDs(stepNum int, calls []llm.ToolCall) {
	if len(calls) == 0 {
		return
	}
	used := make(map[string]bool, len(calls))
	for i := range calls {
		calls[i].ID = strings.TrimSpace(calls[i].ID)
		if calls[i].ID != "" {
			used[calls[i].ID] = true
		}
	}
	for i := range calls {
		if calls[i].ID != "" {
			continue
		}
		for seq := i + 1; ; seq++ {
			candidate := fmt.Sprintf("call_%d_%d", stepNum, seq)
			if !used[candidate] {
				calls[i].ID = candidate
				used[candidate] = true
				break
			}
		}
	}
}

// canonicalToolCallKey 将同工具同参数规范化为稳定签名：
// 合法 JSON 递归按键排序并去空白，空参数归一为 "{}"，非法 JSON 保留去空白原文。
func canonicalToolCallKey(name, rawArgs string) string {
	trimmed := strings.TrimSpace(rawArgs)
	if trimmed == "" {
		return name + "\x00{}"
	}
	dec := json.NewDecoder(strings.NewReader(trimmed))
	dec.UseNumber()
	var parsed any
	if err := dec.Decode(&parsed); err == nil {
		var trailing any
		if err := dec.Decode(&trailing); err == io.EOF {
			if normalized, err := json.Marshal(parsed); err == nil {
				return name + "\x00" + string(normalized)
			}
		}
	}
	return name + "\x00" + trimmed
}

func (r *agentRun) invokeTool(ctx context.Context, name, rawArgs string) (output string, isErr bool, err error) {
	if r.tools == nil {
		msg := fmt.Sprintf("tool error: unknown tool %q. Available tools: (none)", name)
		return msg, true, fmt.Errorf("unknown tool %q", name)
	}

	t, ok := r.tools.Get(name)
	if !ok {
		available := r.tools.Names()
		availText := "(none)"
		if len(available) > 0 {
			availText = strings.Join(available, ", ")
		}
		msg := fmt.Sprintf("tool error: unknown tool %q. Available tools: %s", name, availText)
		return msg, true, fmt.Errorf("unknown tool %q", name)
	}

	if rawArgs == "" {
		rawArgs = "{}"
	}
	if !json.Valid([]byte(rawArgs)) {
		msg := fmt.Sprintf("tool error (%s): invalid JSON arguments: %s", name, rawArgs)
		return msg, true, fmt.Errorf("invalid JSON arguments")
	}

	out, execErr := t.Execute(ctx, json.RawMessage(rawArgs))
	if execErr != nil {
		// run_shell 等工具在非零退出码/单条命令超时时已自行格式化输出，保留其结构化内容回填给模型。
		if strings.TrimSpace(out) != "" {
			return out, true, execErr
		}
		return fmt.Sprintf("tool error (%s): %v", name, execErr), true, execErr
	}
	return out, false, nil
}

func (r *agentRun) toolSpecs() []llm.ToolSpec {
	if r.tools != nil {
		return r.tools.Specs()
	}
	return r.fallbackTools
}

func (r *agentRun) toolNames() []string {
	if r.tools != nil {
		return r.tools.Names()
	}
	names := make([]string, 0, len(r.fallbackTools))
	for _, spec := range r.fallbackTools {
		names = append(names, spec.Function.Name)
	}
	return names
}
