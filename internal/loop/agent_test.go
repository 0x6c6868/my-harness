package loop

import (
	"context"
	"errors"
	"reflect"
	"testing"
	"time"

	"github.com/0x6c6868/my-harness/internal/llm"
)

type chatFunc func(context.Context, llm.ChatRequest) (llm.ChatResponse, error)

func (f chatFunc) Chat(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
	return f(ctx, req)
}

func TestAgentRunSingleStep(t *testing.T) {
	req := llm.ChatRequest{Model: "test", Messages: []llm.Message{{Role: llm.RoleUser, Content: "天气"}}}
	for _, want := range []llm.ChatResponse{
		{FinishReason: "stop", Message: llm.Message{Content: "晴"}, Usage: llm.Usage{TotalTokens: 12}},
		{FinishReason: "tool_calls", Message: llm.Message{ToolCalls: []llm.ToolCall{{ID: "call_1"}}}},
	} {
		t.Run(want.FinishReason, func(t *testing.T) {
			calls := 0
			client := chatFunc(func(ctx context.Context, got llm.ChatRequest) (llm.ChatResponse, error) {
				calls++
				if !reflect.DeepEqual(got, req) {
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
		})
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
