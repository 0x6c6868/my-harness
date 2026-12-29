package loop

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/0x6c6868/my-harness/internal/ctxmgr"
	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/tools"
	"github.com/0x6c6868/my-harness/internal/trace"
)

type scriptTool struct {
	name    string
	calls   atomic.Int32
	execute func(ctx context.Context, args json.RawMessage) (string, error)
}

func (s *scriptTool) Definition() tools.Definition {
	return tools.Definition{Name: s.name, Parameters: map[string]any{"type": "object"}}
}

func (s *scriptTool) Execute(ctx context.Context, args json.RawMessage) (string, error) {
	s.calls.Add(1)
	return s.execute(ctx, args)
}

func stopResp(text string) llm.ChatResponse {
	return llm.ChatResponse{Message: llm.Message{Role: llm.RoleAssistant, Content: text}, FinishReason: "stop"}
}

func callResp(calls ...llm.ToolCall) llm.ChatResponse {
	return llm.ChatResponse{Message: llm.Message{Role: llm.RoleAssistant, ToolCalls: calls}, FinishReason: "tool_calls"}
}

func tc(id, name, args string) llm.ToolCall {
	return llm.ToolCall{ID: id, Type: "function", Function: llm.FunctionCall{Name: name, Arguments: args}}
}

func writeProgress(t *testing.T, wd, body string) string {
	t.Helper()
	p := filepath.Join(wd, ProgressFileName)
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestLongRunningInitPromptWithoutProgressFile(t *testing.T) {
	var seen llm.ChatRequest
	client := chatFunc(func(_ context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
		seen = req
		return stopResp("ready"), nil
	})
	mgr := ctxmgr.New(ctxmgr.Options{SystemPrompt: "base system"})
	res, err := NewAgent(client, Options{MaxSteps: 2, WorkDir: t.TempDir(), LongRunning: true}).RunTurn(t.Context(), mgr, "start project")
	if err != nil || res.StopReason != StopCompleted || len(seen.Messages) != 2 || seen.Messages[1].Content != "start project" {
		t.Fatalf("res=%+v err=%v msgs=%+v", res, err, seen.Messages)
	}
	for _, want := range []string{"write_file", "progress.json", "goal", "features", "status", "verification", "handoff", "one feature at a time"} {
		if !strings.Contains(seen.Messages[0].Content, want) {
			t.Fatalf("init guidance missing %q:\n%s", want, seen.Messages[0].Content)
		}
	}
	if mgr.SystemPrompt() != "base system" {
		t.Fatalf("system prompt leaked: %q", mgr.SystemPrompt())
	}
}

func TestLongRunningSnapshotReadOncePositionAndNotPersisted(t *testing.T) {
	wd := t.TempDir()
	initialJSON := `{"goal":"build cli","features":[{"id":"f1","status":"todo"}]}`
	writeProgress(t, wd, initialJSON)
	reg, err := tools.NewDefaultRegistry(wd)
	if err != nil {
		t.Fatal(err)
	}

	var requests []llm.ChatRequest
	client := chatFunc(func(_ context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
		requests = append(requests, req)
		if len(requests) == 1 {
			return callResp(tc("call_update", "write_file", `{"path":"progress.json","content":"{\"goal\":\"build cli\",\"features\":[{\"id\":\"f1\",\"status\":\"done\"}]}"}`)), nil
		}
		return stopResp("feature f1 done"), nil
	})

	mgr := ctxmgr.New(ctxmgr.Options{SystemPrompt: "base system"})
	mgr.AddUserMessage("old turn")
	mgr.AddAssistantMessage(llm.Message{Content: "old reply"})

	res, err := NewAgent(client, Options{MaxSteps: 5, WorkDir: wd, LongRunning: true, Tools: reg}).RunTurn(t.Context(), mgr, "work on f1")
	if err != nil || res.StopReason != StopCompleted || len(requests) != 2 {
		t.Fatalf("res=%+v err=%v reqs=%d", res, err, len(requests))
	}

	// Step 1：system 不含 progress.json 原文；快照前置合并在本轮用户消息中（无多余确认消息）。
	req1 := requests[0].Messages
	if strings.Contains(req1[0].Content, "build cli") || len(req1) != 4 ||
		req1[1].Content != "old turn" || req1[2].Content != "old reply" ||
		req1[3].Role != llm.RoleUser || !strings.Contains(req1[3].Content, initialJSON) || !strings.HasSuffix(req1[3].Content, "\n\nwork on f1") {
		t.Fatalf("unexpected step 1 messages: %+v", req1)
	}
	// Step 2：运行内保持启动快照与位置，工具调用与结果追加在后。
	req2 := requests[1].Messages
	if len(req2) != 6 || req2[3].Content != req1[3].Content || req2[4].Role != llm.RoleAssistant || req2[5].Role != llm.RoleTool {
		t.Fatalf("unexpected step 2 messages: %+v", req2)
	}
	// 原始历史不含快照且用户原文未改。
	for _, msg := range res.History {
		if strings.Contains(msg.Content, "<workspace_progress") {
			t.Fatalf("snapshot leaked into history: %+v", msg)
		}
	}
	if res.History[2].Content != "work on f1" {
		t.Fatalf("user prompt modified: %q", res.History[2].Content)
	}
}

func TestLongRunningCorruptedOversizedAndNormalIsolation(t *testing.T) {
	noCallClient := func(t *testing.T) llm.Client {
		return chatFunc(func(context.Context, llm.ChatRequest) (llm.ChatResponse, error) {
			t.Fatal("LLM must not be called")
			return llm.ChatResponse{}, nil
		})
	}
	for _, tc := range []struct {
		name, body string
		wantErr    error
		window     int
	}{
		{"malformed", `{"goal":`, ErrProgressInvalid, 128000},
		{"empty", "   \n", ErrProgressInvalid, 128000},
		{"array", `[1,2,3]`, ErrProgressInvalid, 128000},
		{"null", `null`, ErrProgressInvalid, 128000},
		{"oversized", `{"goal":"` + strings.Repeat("长", 900) + `"}`, ErrProgressTooLarge, 1000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wd := t.TempDir()
			path := writeProgress(t, wd, tc.body)
			res, err := NewAgent(noCallClient(t), Options{
				MaxSteps: 2, MaxContextTokens: tc.window, CompactThreshold: 0.8, WorkDir: wd, LongRunning: true,
			}).RunPrompt(t.Context(), "continue")
			if !errors.Is(err, tc.wantErr) || res.StopReason != StopError {
				t.Fatalf("err=%v want=%v reason=%s", err, tc.wantErr, res.StopReason)
			}
			if got, _ := os.ReadFile(path); string(got) != tc.body {
				t.Fatalf("progress.json was modified: %q", got)
			}
		})
	}

	t.Run("normal mode ignores damaged progress.json", func(t *testing.T) {
		wd := t.TempDir()
		writeProgress(t, wd, "{bad")
		client := chatFunc(func(_ context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			if len(req.Messages) != 2 || strings.Contains(req.Messages[0].Content, "Long-Running") {
				t.Fatalf("normal mode polluted: %+v", req.Messages)
			}
			return stopResp("ok"), nil
		})
		res, err := NewAgent(client, Options{MaxSteps: 2, WorkDir: wd, SystemPrompt: "sys"}).RunPrompt(t.Context(), "hello")
		if err != nil || res.StopReason != StopCompleted {
			t.Fatalf("res=%+v err=%v", res, err)
		}
	})
}

func TestLongRunningCompactionExcludesSnapshotAndKeepsPosition(t *testing.T) {
	wd := t.TempDir()
	progress := `{"goal":"ship v2","status":"in_progress"}`
	writeProgress(t, wd, progress)

	var requests []llm.ChatRequest
	client := chatFunc(func(_ context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
		requests = append(requests, req)
		if req.MaxTokens > 0 {
			return stopResp("紧凑摘要"), nil
		}
		return stopResp("done"), nil
	})
	mgr := ctxmgr.New(ctxmgr.Options{SystemPrompt: "sys"})
	mgr.AddUserMessage("历史" + strings.Repeat("旧", 700))
	mgr.AddAssistantMessage(llm.Message{Content: "旧答复"})

	res, err := NewAgent(client, Options{
		MaxSteps: 2, MaxContextTokens: 1000, CompactThreshold: 0.8, WorkDir: wd, LongRunning: true,
	}).RunTurn(t.Context(), mgr, "继续功能2")
	if err != nil || res.StopReason != StopCompleted || len(requests) != 2 {
		t.Fatalf("res=%+v err=%v reqs=%d", res, err, len(requests))
	}
	if strings.Contains(requests[0].Messages[1].Content, "ship v2") {
		t.Fatalf("snapshot leaked into summary request: %s", requests[0].Messages[1].Content)
	}
	msgs := requests[1].Messages
	if len(msgs) != 4 || msgs[1].Content != "<conversation_summary>\n紧凑摘要\n</conversation_summary>" ||
		msgs[2].Content != "旧答复" || !strings.Contains(msgs[3].Content, progress) || !strings.HasSuffix(msgs[3].Content, "\n\n继续功能2") {
		t.Fatalf("unexpected post-compaction messages: %+v", msgs)
	}
}

func TestCanonicalToolCallKey(t *testing.T) {
	if canonicalToolCallKey("read_file", `{"b": 2, "a": 1}`) != canonicalToolCallKey("read_file", `{"a":1,"b":2}`) ||
		canonicalToolCallKey("read_file", `{"x":{"d":1,"c":2}}`) != canonicalToolCallKey("read_file", `{"x": {"c": 2, "d": 1}}`) ||
		canonicalToolCallKey("read_file", "") != canonicalToolCallKey("read_file", "  {} ") ||
		canonicalToolCallKey("read_file", `{bad`) != canonicalToolCallKey("read_file", `  {bad  `) {
		t.Fatal("equivalent arguments must normalize identically")
	}
	if canonicalToolCallKey("read_file", `{"arr":[1,2]}`) == canonicalToolCallKey("read_file", `{"arr":[2,1]}`) ||
		canonicalToolCallKey("read_file", `{"a":1}`) == canonicalToolCallKey("write_file", `{"a":1}`) {
		t.Fatal("distinct calls must produce different keys")
	}
}

func TestRepeatedFailureStrictConsecutiveSkipAndTrace(t *testing.T) {
	failTool := &scriptTool{
		name: "flaky",
		execute: func(_ context.Context, args json.RawMessage) (string, error) {
			if strings.Contains(string(args), `"ok":true`) {
				return "success", nil
			}
			return "", errors.New("boom")
		},
	}
	otherTool := &scriptTool{name: "other", execute: func(context.Context, json.RawMessage) (string, error) { return "ran", nil }}
	reg := tools.NewRegistry()
	_ = reg.Register(failTool)
	_ = reg.Register(otherTool)

	step := 0
	client := chatFunc(func(context.Context, llm.ChatRequest) (llm.ChatResponse, error) {
		step++
		if step == 1 {
			return callResp(
				tc("c1", "flaky", `{"a":1,"b":2}`),
				tc("c2", "flaky", `{ "b": 2, "a": 1 }`),
				tc("c3", "flaky", `{"ok":true}`),
				tc("c4", "flaky", `{"x":1,"y":2}`),
			), nil
		}
		return callResp(
			tc("c5", "flaky", `{"y":2,"x":1}`),
			tc("c6", "flaky", "{\n\"x\": 1,\n\"y\": 2\n}"),
			tc("c7", "other", `{}`),
			tc("c8", "flaky", `{"ok":true}`),
		), nil
	})

	var traceBuf bytes.Buffer
	res, err := NewAgent(client, Options{
		MaxSteps: 5, MaxRepeatedFailures: 3, Tools: reg, Trace: trace.NewWriter(&traceBuf, "run_rf"),
	}).RunPrompt(t.Context(), "do work")
	if !errors.Is(err, ErrRepeatedFailure) || res.StopReason != StopRepeatedFailure || res.Steps != 2 ||
		otherTool.calls.Load() != 0 || failTool.calls.Load() != 6 {
		t.Fatalf("res=%+v err=%v flaky=%d other=%d", res, err, failTool.calls.Load(), otherTool.calls.Load())
	}

	toolResults := map[string]string{}
	for _, msg := range res.History {
		if msg.Role == llm.RoleTool {
			toolResults[msg.ToolCallID] = msg.Content
		}
	}
	for _, id := range []string{"c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"} {
		if _, ok := toolResults[id]; !ok {
			t.Fatalf("missing tool result for %s", id)
		}
	}
	if !strings.Contains(toolResults["c7"], "skipped") || !strings.Contains(toolResults["c8"], "skipped") {
		t.Fatalf("expected skipped c7/c8: %+v", toolResults)
	}

	var skippedCount int
	var endReason string
	for _, line := range bytes.Split(bytes.TrimSpace(traceBuf.Bytes()), []byte("\n")) {
		var ev trace.Event
		if err := json.Unmarshal(line, &ev); err != nil {
			t.Fatal(err)
		}
		if ev.Type == trace.EventToolCall && ev.ToolCall != nil && ev.ToolCall.Skipped {
			skippedCount++
		}
		if ev.Type == trace.EventRunEnd && ev.RunEnd != nil {
			endReason = ev.RunEnd.StopReason
		}
	}
	if skippedCount != 2 || endReason != "repeated_failure" {
		t.Fatalf("skipped=%d endReason=%q", skippedCount, endReason)
	}
}

func TestRepeatedFailureResetsOnDifferentCallAndNormalizesEmptyIDs(t *testing.T) {
	failTool := &scriptTool{name: "flaky", execute: func(context.Context, json.RawMessage) (string, error) { return "", errors.New("fail") }}
	reg := tools.NewRegistry()
	_ = reg.Register(failTool)

	t.Run("different args reset counter", func(t *testing.T) {
		calls := 0
		client := chatFunc(func(context.Context, llm.ChatRequest) (llm.ChatResponse, error) {
			calls++
			if calls == 1 {
				return callResp(tc("a1", "flaky", `{"k":"A"}`), tc("a2", "flaky", `{"k":"A"}`), tc("b1", "flaky", `{"k":"B"}`), tc("b2", "flaky", `{"k":"B"}`)), nil
			}
			return stopResp("recovered"), nil
		})
		res, err := NewAgent(client, Options{MaxSteps: 3, MaxRepeatedFailures: 3, Tools: reg}).RunPrompt(t.Context(), "reset")
		if err != nil || res.StopReason != StopCompleted || res.Response.Message.Content != "recovered" {
			t.Fatalf("res=%+v err=%v", res, err)
		}
	})

	t.Run("empty tool call IDs normalized without collision across history and trace", func(t *testing.T) {
		var traceBuf bytes.Buffer
		client := chatFunc(func(context.Context, llm.ChatRequest) (llm.ChatResponse, error) {
			// 第 1 个空 ID 与第 2 个显式 "call_1_1" 存在碰撞风险，第 3 个空 ID 应被 skipped 且配对一致。
			return callResp(tc("", "flaky", `{"k":"A"}`), tc("call_1_1", "flaky", `{"k":"A"}`), tc("  ", "flaky", `{"k":"B"}`)), nil
		})
		res, err := NewAgent(client, Options{
			MaxSteps: 3, MaxRepeatedFailures: 2, Tools: reg, Trace: trace.NewWriter(&traceBuf, "run_empty_id"),
		}).RunPrompt(t.Context(), "empty ids")
		if !errors.Is(err, ErrRepeatedFailure) || res.StopReason != StopRepeatedFailure {
			t.Fatalf("res=%+v err=%v", res, err)
		}
		assistant := res.History[1]
		if len(assistant.ToolCalls) != 3 ||
			assistant.ToolCalls[0].ID != "call_1_2" ||
			assistant.ToolCalls[1].ID != "call_1_1" ||
			assistant.ToolCalls[2].ID != "call_1_3" {
			t.Fatalf("unexpected normalized assistant tool_calls: %+v", assistant.ToolCalls)
		}
		for i, wantID := range []string{"call_1_2", "call_1_1", "call_1_3"} {
			if got := res.History[2+i].ToolCallID; got != wantID {
				t.Fatalf("history tool[%d] id=%q, want %q", i, got, wantID)
			}
		}
		if !strings.Contains(res.History[4].Content, "skipped") {
			t.Fatalf("expected skipped tool result, got %q", res.History[4].Content)
		}
		// Trace 中 llm_call 与 tool_call 共享同一套规范化 ID。
		var llmIDs, toolIDs []string
		for _, line := range bytes.Split(bytes.TrimSpace(traceBuf.Bytes()), []byte("\n")) {
			var ev trace.Event
			if err := json.Unmarshal(line, &ev); err != nil {
				t.Fatal(err)
			}
			if ev.Type == trace.EventLLMCall && ev.LLMCall != nil {
				for _, c := range ev.LLMCall.ToolCalls {
					llmIDs = append(llmIDs, c.ID)
				}
			}
			if ev.Type == trace.EventToolCall && ev.ToolCall != nil {
				toolIDs = append(toolIDs, ev.ToolCall.CallID)
			}
		}
		if strings.Join(llmIDs, ",") != "call_1_2,call_1_1,call_1_3" || strings.Join(toolIDs, ",") != "call_1_2,call_1_1,call_1_3" {
			t.Fatalf("trace IDs mismatch: llm=%v tool=%v", llmIDs, toolIDs)
		}
	})
}
