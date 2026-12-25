package loop

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/tools"
	"github.com/0x6c6868/my-harness/internal/trace"
)

type chatFunc func(context.Context, llm.ChatRequest) (llm.ChatResponse, error)

func (f chatFunc) Chat(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
	return f(ctx, req)
}

func TestAgentRunSingleStep(t *testing.T) {
	req := llm.ChatRequest{
		Model:    "test",
		Messages: []llm.Message{{Role: llm.RoleUser, Content: "天气"}},
	}
	want := llm.ChatResponse{
		FinishReason: "stop",
		Message:      llm.Message{Role: llm.RoleAssistant, Content: "晴"},
		Usage:        llm.Usage{PromptTokens: 8, CompletionTokens: 4, TotalTokens: 12},
	}

	calls := 0
	client := chatFunc(func(ctx context.Context, got llm.ChatRequest) (llm.ChatResponse, error) {
		calls++
		if got.Model != "test" || len(got.Messages) != 1 || got.Messages[0].Content != "天气" {
			t.Fatalf("unexpected request: %+v", got)
		}
		if _, ok := ctx.Deadline(); !ok {
			t.Fatal("missing lifecycle deadline")
		}
		return want, nil
	})

	agent := NewAgent(client, Options{MaxSteps: 3, Timeout: time.Minute})
	got, err := agent.Run(t.Context(), req)
	if err != nil || calls != 1 || got.Steps != 1 || got.StopReason != StopCompleted || !reflect.DeepEqual(got.Response, want) {
		t.Fatalf("calls=%d result=%+v err=%v", calls, got, err)
	}
}

func TestAgentRunTruncatedFinishReasonLengthIsError(t *testing.T) {
	client := chatFunc(func(_ context.Context, _ llm.ChatRequest) (llm.ChatResponse, error) {
		return llm.ChatResponse{
			FinishReason: "length",
			Message:      llm.Message{Role: llm.RoleAssistant, Content: "被截断的回复..."},
		}, nil
	})
	agent := NewAgent(client, Options{MaxSteps: 3, Model: "test"})
	got, err := agent.RunPrompt(t.Context(), "长回答")
	if !errors.Is(err, ErrOutputTruncated) || got.StopReason != StopError || got.Steps != 1 {
		t.Fatalf("got result=%+v err=%v, want ErrOutputTruncated", got, err)
	}
}

func TestAgentRunDoesNotReusePreviousResponse(t *testing.T) {
	failure := errors.New("chat failed")
	client := chatFunc(func(_ context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
		if req.Model == "broken" {
			return llm.ChatResponse{}, failure
		}
		return llm.ChatResponse{FinishReason: "stop"}, nil
	})
	agent := NewAgent(client, Options{MaxSteps: 3})
	if _, err := agent.Run(t.Context(), llm.ChatRequest{Model: "ok"}); err != nil {
		t.Fatal(err)
	}
	got, err := agent.Run(t.Context(), llm.ChatRequest{Model: "broken"})
	if !errors.Is(err, failure) || got.StopReason != StopError || got.Steps != 1 || !reflect.DeepEqual(got.Response, llm.ChatResponse{}) {
		t.Fatalf("result=%+v err=%v", got, err)
	}
}

func TestAgentMultiStepToolLoopAndTrace(t *testing.T) {
	dir := t.TempDir()
	reg, err := tools.NewDefaultRegistry(dir)
	if err != nil {
		t.Fatal(err)
	}

	var traceBuf bytes.Buffer
	tracer := trace.NewWriter(&traceBuf, "run_multi_1")

	step := 0
	client := chatFunc(func(_ context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
		step++
		// 每次调用都应携带完整的工具定义与 system prompt。
		if len(req.Tools) != 3 {
			t.Fatalf("step %d: len(req.Tools) = %d, want 3", step, len(req.Tools))
		}
		if len(req.Messages) == 0 || req.Messages[0].Role != llm.RoleSystem {
			t.Fatalf("step %d: missing system prompt at index 0", step)
		}

		switch step {
		case 1:
			// 单轮同时返回普通文本 + 2 个工具调用，验证按顺序串行执行并全部回填。
			return llm.ChatResponse{
				FinishReason: "tool_calls",
				Message: llm.Message{
					Role:    llm.RoleAssistant,
					Content: "先写文件再读回来确认",
					ToolCalls: []llm.ToolCall{
						{
							ID:   "call_write",
							Type: "function",
							Function: llm.FunctionCall{
								Name:      "write_file",
								Arguments: `{"path":"note.txt","content":"hello harness"}`,
							},
						},
						{
							ID:   "call_read",
							Type: "function",
							Function: llm.FunctionCall{
								Name:      "read_file",
								Arguments: `{"path":"note.txt"}`,
							},
						},
					},
				},
				Usage: llm.Usage{PromptTokens: 20, CompletionTokens: 10, TotalTokens: 30},
			}, nil
		case 2:
			// 验证上一步的两个 tool_calls 均已按顺序回填。
			if len(req.Messages) != 5 {
				t.Fatalf("step 2: got %d messages, want 5 (sys+user+asst+2*tool)", len(req.Messages))
			}
			if req.Messages[3].ToolCallID != "call_write" || !strings.Contains(req.Messages[3].Content, "wrote 13 bytes") {
				t.Fatalf("unexpected tool msg 1: %+v", req.Messages[3])
			}
			if req.Messages[4].ToolCallID != "call_read" || !strings.Contains(req.Messages[4].Content, "1: hello harness") {
				t.Fatalf("unexpected tool msg 2: %+v", req.Messages[4])
			}
			return llm.ChatResponse{
				FinishReason: "stop",
				Message:      llm.Message{Role: llm.RoleAssistant, Content: "已写入并验证 note.txt 内容为 hello harness"},
				Usage:        llm.Usage{PromptTokens: 40, CompletionTokens: 15, TotalTokens: 55},
			}, nil
		default:
			t.Fatalf("unexpected extra step %d", step)
			return llm.ChatResponse{}, nil
		}
	})

	agent := NewAgent(client, Options{
		MaxSteps:     5,
		Timeout:      time.Minute,
		Model:        "deepseek-chat",
		SystemPrompt: "You are a test assistant.",
		WorkDir:      dir,
		Tools:        reg,
		Trace:        tracer,
	})

	res, err := agent.RunPrompt(t.Context(), "写一个 note.txt 并读回验证")
	if err != nil {
		t.Fatalf("RunPrompt err: %v", err)
	}
	if res.StopReason != StopCompleted || res.Steps != 2 {
		t.Fatalf("res = %+v, want completed in 2 steps", res)
	}
	if res.TotalUsage.TotalTokens != 85 || res.TotalUsage.PromptTokens != 60 || res.TotalUsage.CompletionTokens != 25 {
		t.Fatalf("unexpected TotalUsage: %+v", res.TotalUsage)
	}

	// 验证 JSONL Trace 包含全部 4 类标准事件且顺序正确。
	lines := strings.Split(strings.TrimSpace(traceBuf.String()), "\n")
	// run_start + llm_call(1) + tool_call(write) + tool_call(read) + llm_call(2) + run_end = 6 lines
	if len(lines) != 6 {
		t.Fatalf("trace lines = %d, want 6:\n%s", len(lines), traceBuf.String())
	}

	wantTypes := []trace.EventType{
		trace.EventRunStart,
		trace.EventLLMCall,
		trace.EventToolCall,
		trace.EventToolCall,
		trace.EventLLMCall,
		trace.EventRunEnd,
	}
	for i, line := range lines {
		var ev trace.Event
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			t.Fatalf("trace line %d invalid JSON: %v", i, err)
		}
		if ev.Type != wantTypes[i] {
			t.Fatalf("trace line %d type = %q, want %q", i, ev.Type, wantTypes[i])
		}
		if ev.RunID != "run_multi_1" || ev.Timestamp == "" {
			t.Fatalf("trace line %d missing metadata: %+v", i, ev)
		}
		if ev.Type == trace.EventRunEnd {
			if ev.RunEnd == nil || ev.RunEnd.StopReason != "completed" || ev.RunEnd.TotalUsage.TotalTokens != 85 {
				t.Fatalf("unexpected run_end payload: %+v", ev.RunEnd)
			}
		}
	}
}

func TestAgentToolErrorSelfHealingAndValidation(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.txt"), []byte("APP_MODE=ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	reg, err := tools.NewDefaultRegistry(dir)
	if err != nil {
		t.Fatal(err)
	}

	var traceBuf bytes.Buffer
	tracer := trace.NewWriter(&traceBuf, "run_heal_1")

	step := 0
	client := chatFunc(func(_ context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
		step++
		switch step {
		case 1:
			// 一次性触发 3 种工具侧错误：未知工具、损坏 JSON、缺失文件。
			return llm.ChatResponse{
				FinishReason: "tool_calls",
				Message: llm.Message{
					Role: llm.RoleAssistant,
					ToolCalls: []llm.ToolCall{
						{
							ID:       "call_unknown",
							Type:     "function",
							Function: llm.FunctionCall{Name: "no_such_tool", Arguments: `{}`},
						},
						{
							ID:       "call_bad_json",
							Type:     "function",
							Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path": broken`},
						},
						{
							ID:       "call_missing",
							Type:     "function",
							Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path":"config_v2.txt"}`},
						},
					},
				},
			}, nil
		case 2:
			// 验证 3 条报错均被包装为清晰文本回填给模型，且未知工具列出了可用工具名。
			last3 := req.Messages[len(req.Messages)-3:]
			if !strings.Contains(last3[0].Content, "unknown tool") || !strings.Contains(last3[0].Content, "read_file") {
				t.Fatalf("unknown tool error missing available tools: %q", last3[0].Content)
			}
			if !strings.Contains(last3[1].Content, "invalid JSON") {
				t.Fatalf("bad JSON error not propagated: %q", last3[1].Content)
			}
			if !strings.Contains(last3[2].Content, "config_v2.txt") {
				t.Fatalf("missing file error not propagated: %q", last3[2].Content)
			}

			// 模型纠偏：改读真实存在的 config.txt。
			return llm.ChatResponse{
				FinishReason: "tool_calls",
				Message: llm.Message{
					Role: llm.RoleAssistant,
					ToolCalls: []llm.ToolCall{{
						ID:       "call_recover",
						Type:     "function",
						Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path":"config.txt"}`},
					}},
				},
			}, nil
		case 3:
			last := req.Messages[len(req.Messages)-1]
			if !strings.Contains(last.Content, "1: APP_MODE=ok") {
				t.Fatalf("recovered tool output = %q, want APP_MODE=ok", last.Content)
			}
			return llm.ChatResponse{
				FinishReason: "stop",
				Message:      llm.Message{Role: llm.RoleAssistant, Content: "APP_MODE is ok"},
			}, nil
		default:
			t.Fatalf("unexpected step %d", step)
			return llm.ChatResponse{}, nil
		}
	})

	agent := NewAgent(client, Options{
		MaxSteps: 5,
		Model:    "deepseek-chat",
		Tools:    reg,
		Trace:    tracer,
	})

	res, err := agent.RunPrompt(t.Context(), "读取配置")
	if err != nil {
		t.Fatalf("expected self-healing success, got err: %v", err)
	}
	if res.StopReason != StopCompleted || res.Steps != 3 {
		t.Fatalf("res = %+v, want completed in 3 steps", res)
	}

	// 验证 trace 中前 3 个 tool_call 的 is_error == true，第 4 个 == false。
	var toolErrors []bool
	for _, line := range strings.Split(strings.TrimSpace(traceBuf.String()), "\n") {
		var ev trace.Event
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			t.Fatal(err)
		}
		if ev.Type == trace.EventToolCall && ev.ToolCall != nil {
			toolErrors = append(toolErrors, ev.ToolCall.IsError)
		}
	}
	wantToolErrors := []bool{true, true, true, false}
	if !reflect.DeepEqual(toolErrors, wantToolErrors) {
		t.Fatalf("toolErrors = %v, want %v", toolErrors, wantToolErrors)
	}
}

func TestAgentMaxStepsTermination(t *testing.T) {
	dir := t.TempDir()
	reg, err := tools.NewDefaultRegistry(dir)
	if err != nil {
		t.Fatal(err)
	}

	var traceBuf bytes.Buffer
	tracer := trace.NewWriter(&traceBuf, "run_max_steps")

	client := chatFunc(func(_ context.Context, _ llm.ChatRequest) (llm.ChatResponse, error) {
		return llm.ChatResponse{
			FinishReason: "tool_calls",
			Message: llm.Message{
				Role: llm.RoleAssistant,
				ToolCalls: []llm.ToolCall{{
					ID:       "call_loop",
					Type:     "function",
					Function: llm.FunctionCall{Name: "run_shell", Arguments: `{"command":"echo tick"}`},
				}},
			},
		}, nil
	})

	agent := NewAgent(client, Options{
		MaxSteps: 2,
		Model:    "deepseek-chat",
		Tools:    reg,
		Trace:    tracer,
	})

	res, err := agent.RunPrompt(t.Context(), "一直循环")
	if !errors.Is(err, ErrMaxStepsReached) {
		t.Fatalf("err = %v, want ErrMaxStepsReached", err)
	}
	if res.StopReason != StopMaxSteps || res.Steps != 2 {
		t.Fatalf("res = %+v, want max_steps after 2 steps", res)
	}

	lines := strings.Split(strings.TrimSpace(traceBuf.String()), "\n")
	var last trace.Event
	if err := json.Unmarshal([]byte(lines[len(lines)-1]), &last); err != nil {
		t.Fatal(err)
	}
	if last.Type != trace.EventRunEnd || last.RunEnd == nil || last.RunEnd.StopReason != "max_steps" {
		t.Fatalf("unexpected run_end event: %+v", last)
	}
}
