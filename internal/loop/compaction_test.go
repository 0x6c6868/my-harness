package loop

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"reflect"
	"strings"
	"testing"

	"github.com/0x6c6868/my-harness/internal/ctxmgr"
	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/tools"
	"github.com/0x6c6868/my-harness/internal/trace"
)

type mockReply struct {
	resp llm.ChatResponse
	err  error
}

func reply(text string) mockReply {
	return mockReply{resp: llm.ChatResponse{
		Message:      llm.Message{Role: llm.RoleAssistant, Content: text},
		FinishReason: "stop",
		Usage:        llm.Usage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12},
	}}
}

func overflow() mockReply {
	return mockReply{err: &llm.APIError{StatusCode: 400, Code: "context_length_exceeded"}}
}

func historyRequest(size int) llm.ChatRequest {
	return llm.ChatRequest{
		Model: "offline", Temperature: 0.3,
		Messages: []llm.Message{
			{Role: llm.RoleSystem, Content: "  原始提示\n"},
			{Role: llm.RoleUser, Content: "目标" + strings.Repeat("旧", size)},
			{Role: llm.RoleAssistant, Content: "已操作"},
			{Role: llm.RoleUser, Content: "继续"},
		},
	}
}

type recordedRun struct {
	result      AgentResult
	err         error
	requests    []llm.ChatRequest
	compactions []trace.CompactionData
	events      []trace.Event
	mainSteps   []int
}

func runScript(t *testing.T, req llm.ChatRequest, opts Options, replies ...mockReply) recordedRun {
	t.Helper()
	var run recordedRun
	var buf bytes.Buffer
	opts.Trace = trace.NewWriter(&buf, "compact")
	client := chatFunc(func(_ context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
		if len(run.requests) >= len(replies) {
			t.Fatal("unexpected extra call")
		}
		next := replies[len(run.requests)]
		run.requests = append(run.requests, req)
		return next.resp, next.err
	})
	run.result, run.err = NewAgent(client, opts).Run(t.Context(), req)
	if len(run.requests) != len(replies) {
		t.Fatalf("got %d calls, want %d, err=%v, trace=%s", len(run.requests), len(replies), run.err, buf.String())
	}
	for _, line := range bytes.Split(bytes.TrimSpace(buf.Bytes()), []byte("\n")) {
		var event trace.Event
		if err := json.Unmarshal(line, &event); err != nil {
			t.Fatal(err)
		}
		run.events = append(run.events, event)
		switch event.Type {
		case trace.EventCompaction:
			if event.Compaction == nil || event.Step < 1 || event.Timestamp == "" || event.RunID != "compact" {
				t.Fatalf("invalid compaction event: %s", line)
			}
			run.compactions = append(run.compactions, *event.Compaction)
		case trace.EventLLMCall:
			run.mainSteps = append(run.mainSteps, event.Step)
		case trace.EventRunEnd:
			if event.RunEnd.TotalUsage != run.result.TotalUsage {
				t.Fatal("inconsistent run_end usage")
			}
		}
	}
	return run
}

func (r recordedRun) event(t *testing.T, trigger, status string, retries int) trace.CompactionData {
	t.Helper()
	if len(r.compactions) != 1 {
		t.Fatalf("compaction events: %+v", r.compactions)
	}
	e := r.compactions[0]
	if e.Trigger != trigger || e.Status != status || e.Retries != retries || (status != "succeeded") != (e.Error != "") {
		t.Fatalf("unexpected compaction event: %+v", e)
	}
	return e
}

func TestProactiveAtThresholdAndTrace(t *testing.T) {
	req := historyRequest(0)
	req.Tools = []llm.ToolSpec{{Type: "function", Function: llm.FunctionToolSpec{
		Name: "read", Description: strings.Repeat("说明", 130),
		Parameters: map[string]any{"type": "object"},
	}}}
	const threshold = 960 // 1200 * 0.8
	req.Messages[1].Content += strings.Repeat("旧", threshold-1-ctxmgr.EstimateTokens(req))
	opts := Options{MaxSteps: 1, MaxContextTokens: 1200}
	if below := runScript(t, req, opts, reply("ok")); below.err != nil || len(below.compactions) != 0 {
		t.Fatal("compacted before threshold")
	}
	req.Messages[1].Content += "旧"
	got := runScript(t, req, opts, reply("概要"), reply("ok"))
	e := got.event(t, "proactive", "succeeded", 0)
	sum, main := got.requests[0], got.requests[1]
	if got.err != nil || got.result.Steps != 1 || got.result.StopReason != StopCompleted ||
		got.result.TotalUsage != (llm.Usage{PromptTokens: 20, CompletionTokens: 4, TotalTokens: 24}) ||
		got.result.Compaction != (ctxmgr.CompactionState{Summary: "概要", CompactedCount: 1}) {
		t.Fatalf("result=%+v err=%v", got.result, got.err)
	}
	if e.BeforeTokens != threshold || e.AfterTokens != ctxmgr.EstimateTokens(main) || e.AfterTokens >= threshold ||
		e.CompactedCount != 1 || e.SummaryChars != 2 || e.Usage != reply("").resp.Usage {
		t.Fatalf("incomplete trace: %+v", e)
	}
	if sum.Model != req.Model || len(sum.Tools) != 0 || len(sum.Messages) != 2 || sum.MaxTokens <= 0 ||
		!strings.Contains(sum.Messages[1].Content, "目标") || strings.Contains(sum.Messages[1].Content, "继续") {
		t.Fatalf("summary input: %+v", sum)
	}
	for _, heading := range []string{"目标与约束", "已完成操作与涉及文件", "关键发现与报错结论", "未完成事项与下一步"} {
		if !strings.Contains(sum.Messages[0].Content, heading) {
			t.Fatal(heading)
		}
	}
	if !reflect.DeepEqual(main.Tools, req.Tools) || !reflect.DeepEqual(main.Messages[0], req.Messages[0]) ||
		main.Messages[1].Role != llm.RoleUser || !strings.Contains(main.Messages[1].Content, "<conversation_summary>\n概要") ||
		!reflect.DeepEqual(main.Messages[2:], req.Messages[2:]) || !reflect.DeepEqual(got.result.History[:3], req.Messages[1:]) {
		t.Fatalf("main request or original history changed: %+v", main)
	}
}

type outputTool string

func (outputTool) Definition() tools.Definition { return tools.Definition{Name: "read"} }
func (out outputTool) Execute(context.Context, json.RawMessage) (string, error) {
	return string(out), nil
}

func TestAddedToolOutputClosesPromptTokenBlindSpot(t *testing.T) {
	registry := tools.NewRegistry()
	output := strings.Repeat("文", 180)
	if err := registry.Register(outputTool(output)); err != nil {
		t.Fatal(err)
	}
	call := reply("")
	call.resp.Message.ToolCalls = []llm.ToolCall{{ID: "t", Type: "function", Function: llm.FunctionCall{Name: "read", Arguments: "{}"}}}
	call.resp.FinishReason = "tool_calls"
	call.resp.Usage = llm.Usage{PromptTokens: 680, CompletionTokens: 10, TotalTokens: 690}
	req := historyRequest(300)
	got := runScript(t, req, Options{MaxSteps: 2, MaxContextTokens: 1000, Tools: registry}, call, reply("旧事"), reply("ok"))
	e := got.event(t, "proactive", "succeeded", 0)
	newMessages := []llm.Message{call.resp.Message, {Role: llm.RoleTool, Name: "read", ToolCallID: "t", Content: output}}
	req.Messages = append(req.Messages, newMessages...)
	req.Tools = registry.Specs()
	delta := ctxmgr.EstimateTokens(llm.ChatRequest{Messages: newMessages})
	if ctxmgr.EstimateTokens(req) >= 800 || e.BeforeTokens != 680+delta || e.BeforeTokens < 800 ||
		got.err != nil || got.result.Steps != 2 || !reflect.DeepEqual(got.mainSteps, []int{1, 2}) {
		t.Fatalf("local=%d delta=%d trace=%+v err=%v", ctxmgr.EstimateTokens(req), delta, e, got.err)
	}
}

func TestEmergencyCompactionSameStep(t *testing.T) {
	req := historyRequest(300)
	req.Messages[2] = llm.Message{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "call"}}}
	req.Messages[3] = llm.Message{Role: llm.RoleTool, ToolCallID: "call", Content: "工具结果"}
	for _, last := range []mockReply{reply("重发成功"), overflow()} {
		got := runScript(t, req, Options{MaxSteps: 1}, overflow(), reply("概要"), last)
		e := got.event(t, "overflow_fallback", "succeeded", 0)
		if got.result.Steps != 1 || !reflect.DeepEqual(got.mainSteps, []int{1, 1}) ||
			e.AfterTokens >= e.BeforeTokens || !reflect.DeepEqual(got.requests[2].Messages[2:], req.Messages[2:]) {
			t.Fatalf("steps=%v event=%+v", got.mainSteps, e)
		}
		if last.err == nil && (got.err != nil || got.result.Response.Message.Content != "重发成功") {
			t.Fatal(got.err, got.result)
		}
		if last.err != nil && (!errors.Is(got.err, last.err) || got.result.StopReason != StopError) {
			t.Fatal("second overflow must stop", got.err)
		}
	}
}

func TestOverflowAfterProactiveMergesCurrentSummary(t *testing.T) {
	req := historyRequest(900)
	req.Messages[2].Content = strings.Repeat("操作记录", 30)
	got := runScript(t, req, Options{MaxSteps: 1, MaxContextTokens: 1000},
		reply("首份摘要"), overflow(), reply("合并摘要"), reply("ok"))
	if got.err != nil || got.result.Steps != 1 || len(got.compactions) != 2 ||
		got.compactions[0].CompactedCount != 1 || got.compactions[1].CompactedCount != 2 {
		t.Fatalf("events=%+v error=%v", got.compactions, got.err)
	}
	second := got.requests[2].Messages[1].Content
	final := got.requests[3].Messages
	if !strings.Contains(second, "首份摘要") || !strings.Contains(second, "操作记录") || strings.Contains(second, "目标") ||
		len(final) != 4 || final[1].Content != "<conversation_summary>\n合并摘要\n</conversation_summary>" ||
		final[2].Role != llm.RoleAssistant || final[3].Content != "继续" {
		t.Fatalf("second=%s final=%+v", second, final)
	}
}

func TestSummaryFailurePolicies(t *testing.T) {
	for _, tc := range []struct {
		name      string
		emergency bool
		failure   mockReply
		retries   int
		status    string
	}{
		{"server", false, mockReply{err: &llm.APIError{StatusCode: 500}}, 2, "degraded"},
		{"rate limit", false, mockReply{err: &llm.APIError{StatusCode: 429}}, 2, "degraded"},
		{"empty", false, reply(" \n"), 2, "degraded"},
		{"network", false, mockReply{err: &net.OpError{Op: "read", Err: io.ErrClosedPipe}}, 2, "degraded"},
		{"invalid request", false, mockReply{err: &llm.APIError{StatusCode: 400}}, 0, "degraded"},
		{"forbidden", false, mockReply{err: &llm.APIError{StatusCode: 403}}, 0, "failed"},
		{"overflow server", true, mockReply{err: &llm.APIError{StatusCode: 503}}, 2, "failed"},
		{"overflow auth", true, mockReply{err: &llm.APIError{StatusCode: 401}}, 0, "failed"},
		{"overflow deadline", true, mockReply{err: context.DeadlineExceeded}, 0, "failed"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := Options{MaxSteps: 1, MaxContextTokens: 1000}
			trigger := "proactive"
			var script []mockReply
			if tc.emergency {
				opts.MaxContextTokens = 5000
				trigger = "overflow_fallback"
				script = append(script, overflow())
			}
			for range tc.retries + 1 {
				script = append(script, tc.failure)
			}
			if tc.status == "degraded" {
				script = append(script, reply("ok"))
			}
			req := historyRequest(900)
			got := runScript(t, req, opts, script...)
			e := got.event(t, trigger, tc.status, tc.retries)
			if e.CompactedCount != 0 || got.result.Compaction.Summary != "" || e.BeforeTokens != e.AfterTokens {
				t.Fatalf("failed compaction advanced state: %+v", e)
			}
			if tc.status == "degraded" && (got.err != nil || got.result.StopReason != StopCompleted || !reflect.DeepEqual(got.requests[len(script)-1], req)) {
				t.Fatal("expected degraded main request", got.err)
			}
			if tc.status == "failed" && (got.err == nil || got.result.StopReason != StopError) {
				t.Fatal("expected terminal error", got.err)
			}
		})
	}
}

func TestCancellationInsideSummaryStopsImmediately(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	calls := 0
	client := chatFunc(func(context.Context, llm.ChatRequest) (llm.ChatResponse, error) {
		calls++
		cancel()
		return llm.ChatResponse{}, &llm.APIError{StatusCode: 500}
	})
	res, err := NewAgent(client, Options{MaxSteps: 1, MaxContextTokens: 1000}).Run(ctx, historyRequest(900))
	cancel()
	if !errors.Is(err, context.Canceled) || res.StopReason != StopInterrupted || calls != 1 || res.Compaction.CompactedCount != 0 {
		t.Fatalf("calls=%d reason=%s err=%v", calls, res.StopReason, err)
	}
}

func TestNoOlderGroupsSkipsProactiveAndFailsEmergency(t *testing.T) {
	req := llm.ChatRequest{Messages: []llm.Message{{Role: llm.RoleUser, Content: strings.Repeat("大", 1100)}}}
	opts := Options{MaxSteps: 1, MaxContextTokens: 1000}
	if got := runScript(t, req, opts, reply("ok")); got.err != nil {
		t.Fatal(got.err)
	} else {
		got.event(t, "proactive", "skipped", 0)
	}
	got := runScript(t, req, opts, overflow())
	if got.err == nil || len(got.compactions) != 2 || got.compactions[1].Status != "failed" {
		t.Fatalf("expected emergency failure without summary call: %+v err=%v", got.compactions, got.err)
	}
}

func TestNonShrinkingSummaryDegradesOrFails(t *testing.T) {
	long := reply(strings.Repeat("长", 950))
	req := historyRequest(900)
	got := runScript(t, req, Options{MaxSteps: 1, MaxContextTokens: 1000}, long, reply("ok"))
	got.event(t, "proactive", "degraded", 0)
	if got.err != nil || got.result.Compaction.CompactedCount != 0 {
		t.Fatal("non-shrinking proactive summary must degrade without committing", got.err)
	}

	emerg := runScript(t, historyRequest(300), Options{MaxSteps: 1}, overflow(), reply(strings.Repeat("长", 500)))
	emerg.event(t, "overflow_fallback", "failed", 0)
	if emerg.err == nil || emerg.result.Compaction.CompactedCount != 0 {
		t.Fatalf("non-shrinking emergency summary must fail: %v", emerg.err)
	}
}

func TestSummaryInputBoundedToWindow(t *testing.T) {
	in := ctxmgr.CompactionInput{
		PreviousSummary: "旧摘要",
		Groups: [][]llm.Message{
			{{Role: llm.RoleUser, Content: strings.Repeat("最旧", 800)}},
			{{Role: llm.RoleUser, Content: "最新问题"}},
		},
	}
	req, err := summaryRequest("model", 1024, in, 128)
	if err != nil {
		t.Fatal(err)
	}
	body := req.Messages[1].Content
	if ctxmgr.EstimateTokens(req) > 768 || !strings.Contains(body, "旧摘要") || !strings.Contains(body, "最新问题") || strings.Contains(body, "\uFFFD") {
		t.Fatalf("tokens=%d body=%q", ctxmgr.EstimateTokens(req), body)
	}
	if _, err := summaryRequest("model", 50, in, 6); err == nil {
		t.Fatal("expected error when window is too small for prompt")
	}
}

func TestCacheUsageAcrossLLMCallCompactionRetriesAndRunEnd(t *testing.T) {
	// 1. 混合场景：压缩第 1 次空摘要返回显式 0 命中，第 2 次重试缺失缓存字段，主请求返回高命中；
	// 验证 compaction.usage、llm_call.usage、run_end.total_usage 全部正确累计。
	retryEmpty := reply("   ")
	retryEmpty.resp.Usage = llm.Usage{PromptTokens: 100, CompletionTokens: 5, TotalTokens: 105, PromptCacheHitTokens: 0, PromptCacheMissTokens: 100}
	retryOK := reply("简短摘要")
	retryOK.resp.Usage = llm.Usage{PromptTokens: 100, CompletionTokens: 10, TotalTokens: 110, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1}
	mainOK := reply("done")
	mainOK.resp.Usage = llm.Usage{PromptTokens: 1000, CompletionTokens: 20, TotalTokens: 1020, PromptCacheHitTokens: 900, PromptCacheMissTokens: 100}

	got := runScript(t, historyRequest(900), Options{MaxSteps: 1, MaxContextTokens: 1000}, retryEmpty, retryOK, mainOK)
	if got.err != nil {
		t.Fatalf("unexpected err: %v", got.err)
	}
	comp := got.event(t, "proactive", "succeeded", 1)
	wantComp := llm.Usage{PromptTokens: 200, CompletionTokens: 15, TotalTokens: 215, PromptCacheHitTokens: 0, PromptCacheMissTokens: 100}
	if comp.Usage != wantComp {
		t.Fatalf("compaction usage = %+v, want %+v", comp.Usage, wantComp)
	}
	wantTotal := llm.Usage{PromptTokens: 1200, CompletionTokens: 35, TotalTokens: 1235, PromptCacheHitTokens: 900, PromptCacheMissTokens: 200}
	if got.result.TotalUsage != wantTotal {
		t.Fatalf("total usage = %+v, want %+v", got.result.TotalUsage, wantTotal)
	}
	var sawLLMCall, sawRunEnd bool
	for _, ev := range got.events {
		if ev.Type == trace.EventLLMCall && ev.LLMCall != nil {
			sawLLMCall = true
			if ev.LLMCall.Usage != mainOK.resp.Usage {
				t.Fatalf("llm_call usage = %+v, want %+v", ev.LLMCall.Usage, mainOK.resp.Usage)
			}
		}
		if ev.Type == trace.EventRunEnd && ev.RunEnd != nil {
			sawRunEnd = true
			if ev.RunEnd.TotalUsage != wantTotal {
				t.Fatalf("run_end total_usage = %+v, want %+v", ev.RunEnd.TotalUsage, wantTotal)
			}
		}
	}
	if !sawLLMCall || !sawRunEnd {
		t.Fatalf("missing trace events: llm_call=%v run_end=%v", sawLLMCall, sawRunEnd)
	}

	// 2. 全缺失场景：压缩与主请求均无缓存字段时，compaction 与 run_end 保持不可用 (-1, -1)。
	sumMissing := reply("简短摘要")
	sumMissing.resp.Usage = llm.Usage{PromptTokens: 50, CompletionTokens: 5, TotalTokens: 55, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1}
	mainMissing := reply("done")
	mainMissing.resp.Usage = llm.Usage{PromptTokens: 60, CompletionTokens: 6, TotalTokens: 66, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1}
	gotMissing := runScript(t, historyRequest(900), Options{MaxSteps: 1, MaxContextTokens: 1000}, sumMissing, mainMissing)
	if gotMissing.err != nil {
		t.Fatalf("all-missing run err: %v", gotMissing.err)
	}
	if gotMissing.event(t, "proactive", "succeeded", 0).Usage != sumMissing.resp.Usage {
		t.Fatalf("missing compaction usage = %+v", gotMissing.compactions[0].Usage)
	}
	wantAllMissing := llm.Usage{PromptTokens: 110, CompletionTokens: 11, TotalTokens: 121, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1}
	if gotMissing.result.TotalUsage != wantAllMissing {
		t.Fatalf("all-missing total usage = %+v, want %+v", gotMissing.result.TotalUsage, wantAllMissing)
	}
}
