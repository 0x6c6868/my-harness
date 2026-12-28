package ctxmgr

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/0x6c6868/my-harness/internal/llm"
)

func TestEstimateTokensIncludesToolsAndCalls(t *testing.T) {
	if EstimateTextTokens("abcdef") != 2 || EstimateTextTokens("中文abcd") != 4 {
		t.Fatal("ASCII and non-ASCII must use different token weights")
	}
	req := llm.ChatRequest{Messages: []llm.Message{{Role: llm.RoleAssistant, Content: "代码"}}}
	base := EstimateTokens(req)
	req.Messages[0].ToolCalls = []llm.ToolCall{{ID: "a", Function: llm.FunctionCall{Name: "write", Arguments: strings.Repeat("a", 300)}}}
	calls := EstimateTokens(req)
	req.Tools = []llm.ToolSpec{{Function: llm.FunctionToolSpec{Name: "write", Parameters: map[string]any{"description": strings.Repeat("字", 100)}}}}
	if calls < base+100 || EstimateTokens(req) < calls+100 {
		t.Fatalf("base=%d calls=%d tools=%d", base, calls, EstimateTokens(req))
	}
}

func TestRollingCompactionAtomicGroupsAndRoles(t *testing.T) {
	const system = "  system\n"
	m := New(Options{SystemPrompt: system, MaxToolOutputChars: 300})
	m.AddUserMessage("目标")
	m.AddAssistantMessage(llm.Message{ToolCalls: []llm.ToolCall{{ID: "x"}, {ID: "y"}}})
	raw := strings.Repeat("大量工具输出", 500)
	if err := m.AddToolResult("x", "read", raw); err != nil {
		t.Fatal(err)
	}
	if err := m.AddToolResult("y", "read", "ok"); err != nil {
		t.Fatal(err)
	}
	m.AddAssistantMessage(llm.Message{Content: "已读"})
	m.AddUserMessage("继续")
	initial := m.History()
	err := m.Compact(40, false, func(in CompactionInput) (string, error) {
		if in.PreviousSummary != "" || len(in.Groups) != 2 || len(in.Groups[1]) != 3 {
			t.Fatalf("unexpected atomic groups: %+v", in.Groups)
		}
		g := in.Groups[1]
		if g[1].ToolCallID != "x" || g[2].ToolCallID != "y" || !strings.Contains(g[1].Content, "<tool_output") || len([]rune(g[1].Content)) > 300 {
			t.Fatalf("unexpected tool view: %+v", g)
		}
		return "第一版", nil
	})
	if err != nil {
		t.Fatal(err)
	}
	view := m.Build()
	if !reflect.DeepEqual(initial, m.History()) || m.Compaction() != (CompactionState{"第一版", 4}) {
		t.Fatal("first compaction modified history or used a group index as a message index")
	}
	if len(view) != 4 || view[0].Role != llm.RoleSystem || view[0].Content != system ||
		view[1].Role != llm.RoleUser || view[1].Content != "<conversation_summary>\n第一版\n</conversation_summary>" ||
		view[2].Role != llm.RoleAssistant || view[2].Content != "已读" || view[3].Role != llm.RoleUser {
		t.Fatalf("assistant-first tail: %+v", view)
	}

	m.AddAssistantMessage(llm.Message{Content: "新增回复"})
	m.AddUserMessage("看文件")
	m.AddAssistantMessage(llm.Message{ToolCalls: []llm.ToolCall{{ID: "a"}, {ID: "b"}}})
	if err := m.AddToolResult("b", "read", "file b"); err != nil {
		t.Fatal(err)
	}
	if err := m.AddToolResult("a", "read", "file a"); err != nil {
		t.Fatal(err)
	}
	err = m.Compact(40, false, func(in CompactionInput) (string, error) {
		if in.PreviousSummary != "第一版" || len(in.Groups) != 3 || in.Groups[0][0].Content != "已读" || in.Groups[2][0].Content != "新增回复" {
			t.Fatalf("second compaction repeated or lost history: %+v", in)
		}
		return "合并版", nil
	})
	if err != nil {
		t.Fatal(err)
	}
	view = m.Build()
	if m.Compaction() != (CompactionState{"合并版", 7}) || len(view) != 7 || view[0].Content != system ||
		view[1].Role != llm.RoleUser || !strings.Contains(view[1].Content, "合并版") || strings.Contains(view[1].Content, "第一版") ||
		view[2].Role != llm.RoleAssistant || view[2].Content == "" || !reflect.DeepEqual(view[3:], m.History()[7:]) {
		t.Fatalf("user-first tail: %+v", view)
	}
	if m.History()[2].Content != raw || len(m.History()) != 11 {
		t.Fatal("summary, acknowledgement, or truncation leaked into history")
	}
}

func TestCompactionTailBudgetAndRollback(t *testing.T) {
	m := New(Options{MaxHistoryChars: 1})
	for range 3 {
		m.AddUserMessage("问")
		m.AddAssistantMessage(llm.Message{Content: "答"})
	}
	m.AddUserMessage("续")
	// 每组 5 tokens，60 的 25% 恰好保留 3 组。滑窗只剩最后一条 user。
	var preview []llm.Message
	err := m.Compact(60, false, func(in CompactionInput) (string, error) {
		if len(in.Groups) != 4 {
			t.Fatalf("got %d old groups", len(in.Groups))
		}
		preview = in.Preview("旧摘要")
		return "旧摘要", nil
	})
	if err != nil || !reflect.DeepEqual(preview, m.Build()) || len(preview) != 3 || preview[1].Role != llm.RoleAssistant || preview[2].Content != "续" {
		t.Fatalf("preview=%+v err=%v", preview, err)
	}
	old := m.Compaction()
	failure := errors.New("summary failed")
	err = m.Compact(10, false, func(CompactionInput) (string, error) { return "", failure })
	if !errors.Is(err, failure) || m.Compaction() != old {
		t.Fatalf("failed compaction: %v", err)
	}
	if err := m.RestoreCompaction(CompactionState{"bad", 100}); err == nil || m.Compaction() != old {
		t.Fatal("bad restore replaced a valid summary")
	}
	if err := m.Compact(10, true, func(CompactionInput) (string, error) { return "新摘要", nil }); err != nil || m.Compaction().CompactedCount != 6 {
		t.Fatalf("emergency compaction: %+v %v", m.Compaction(), err)
	}
}
