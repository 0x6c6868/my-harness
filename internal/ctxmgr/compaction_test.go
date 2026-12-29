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

func TestWorkspaceSnapshotPlacementAndCompaction(t *testing.T) {
	const snap = "<workspace_progress>\n{\"goal\":\"demo\"}\n</workspace_progress>"
	m := New(Options{SystemPrompt: "sys"})

	// 1. 有历史但无摘要：快照前置合并到本轮用户输入副本（无多余确认消息），原始历史不改。
	m.AddUserMessage("turn1")
	m.AddAssistantMessage(llm.Message{Content: "ans1"})
	m.SetWorkspaceSnapshot(snap, m.HistoryLen())
	m.AddUserMessage("turn2")

	view := m.Build()
	wantMerged := snap + "\n\nturn2"
	if len(view) != 4 || view[0].Role != llm.RoleSystem || view[1].Content != "turn1" ||
		view[2].Content != "ans1" || view[3].Role != llm.RoleUser || view[3].Content != wantMerged {
		t.Fatalf("unexpected view before compaction: %+v", view)
	}
	// 运行内追加工具调用后，快照保持在原位，后续消息追加在后。
	m.AddAssistantMessage(llm.Message{ToolCalls: []llm.ToolCall{{ID: "c1"}}})
	if err := m.AddToolResult("c1", "read_file", "ok"); err != nil {
		t.Fatal(err)
	}
	view = m.Build()
	if len(view) != 6 || view[3].Content != wantMerged || view[4].Role != llm.RoleAssistant || view[5].Role != llm.RoleTool {
		t.Fatalf("snapshot moved after appending tool messages: %+v", view)
	}

	// 2. 压缩仅压掉本轮之前历史：快照不进摘要输入，Preview==Build，压后仍在摘要之后并合并本轮输入。
	var preview []llm.Message
	err := m.Compact(10, false, func(in CompactionInput) (string, error) {
		for _, g := range in.Groups {
			for _, msg := range g {
				if strings.Contains(msg.Content, "workspace_progress") {
					t.Fatalf("snapshot leaked into compaction input: %+v", msg)
				}
			}
		}
		preview = in.Preview("摘要1")
		return "摘要1", nil
	})
	if err != nil {
		t.Fatal(err)
	}
	view = m.Build()
	if !reflect.DeepEqual(preview, view) || len(view) != 6 ||
		view[1].Content != "<conversation_summary>\n摘要1\n</conversation_summary>" ||
		view[2].Role != llm.RoleAssistant || view[3].Content != wantMerged {
		t.Fatalf("unexpected view after compaction before anchor: preview=%+v view=%+v", preview, view)
	}

	// 3. 应急压缩跨过本轮用户输入，仅剩工具原子组：快照以独立 user 保持在摘要之后、工具组之前。
	err = m.Compact(10, true, func(in CompactionInput) (string, error) {
		preview = in.Preview("摘要2")
		return "摘要2", nil
	})
	if err != nil {
		t.Fatal(err)
	}
	view = m.Build()
	if !reflect.DeepEqual(preview, view) || len(view) != 6 ||
		!strings.Contains(view[1].Content, "摘要2") || view[2].Role != llm.RoleAssistant ||
		view[3].Role != llm.RoleUser || view[3].Content != snap ||
		view[4].Role != llm.RoleAssistant || len(view[4].ToolCalls) != 1 || view[5].Role != llm.RoleTool {
		t.Fatalf("unexpected view after compaction past anchor: preview=%+v view=%+v", preview, view)
	}

	// 4. 滑窗跨过锚点同样保持快照可见；原始历史与用户原文未被改写，清理快照后恢复普通视图。
	win := New(Options{SystemPrompt: "sys", MaxHistoryChars: 1})
	win.SetWorkspaceSnapshot(snap, 0)
	win.AddUserMessage("turn1")
	win.AddAssistantMessage(llm.Message{ToolCalls: []llm.ToolCall{{ID: "c1"}}})
	_ = win.AddToolResult("c1", "read_file", "ok")
	if wv := win.Build(); len(wv) != 4 || wv[1].Role != llm.RoleUser || wv[1].Content != snap || wv[2].Role != llm.RoleAssistant {
		t.Fatalf("sliding window lost snapshot: %+v", wv)
	}
	for _, msg := range m.History() {
		if strings.Contains(msg.Content, "workspace_progress") {
			t.Fatalf("snapshot leaked into raw history: %+v", msg)
		}
	}
	if m.History()[2].Content != "turn2" {
		t.Fatalf("user prompt modified: %q", m.History()[2].Content)
	}
	m.ClearWorkspaceSnapshot()
	for _, msg := range m.Build() {
		if strings.Contains(msg.Content, "workspace_progress") {
			t.Fatalf("snapshot remained after ClearWorkspaceSnapshot: %+v", msg)
		}
	}
}
