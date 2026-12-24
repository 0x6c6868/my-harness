package ctxmgr

import (
	"strings"
	"testing"

	"github.com/0x6c6868/my-harness/internal/llm"
)

func TestManager_SystemPromptProtectedDuringTrim(t *testing.T) {
	m := New(Options{
		SystemPrompt:    "You are a Go harness assistant.",
		MaxHistoryChars: 40,
	})
	m.AddUserMessage("first old message that should be trimmed away")
	m.AddAssistantMessage(llm.Message{Content: "first old assistant reply"})
	m.AddUserMessage("latest question")

	built := m.Build()
	if len(built) < 2 {
		t.Fatalf("expected system + latest user, got %d messages", len(built))
	}
	if built[0].Role != llm.RoleSystem || built[0].Content != "You are a Go harness assistant." {
		t.Fatalf("system prompt must stay at index 0, got %+v", built[0])
	}
	if built[len(built)-1].Content != "latest question" {
		t.Fatalf("expected latest question preserved, got %+v", built[len(built)-1])
	}
	// 内部全量历史依然完整保留。
	if len(m.History()) != 3 {
		t.Fatalf("expected internal full history len=3, got %d", len(m.History()))
	}
}

func TestManager_RejectsSystemInAddMessageAndEmptyToolCallID(t *testing.T) {
	m := New(Options{SystemPrompt: "sys"})

	if err := m.AddMessage(llm.Message{Role: llm.RoleSystem, Content: "sneaky"}); err == nil {
		t.Fatal("expected error when adding RoleSystem via AddMessage")
	}
	if err := m.AddToolResult("", "read_file", "ok"); err == nil {
		t.Fatal("expected error when adding tool result with empty tool_call_id")
	}
}

func TestManager_FullHistoryPreservedWhileBuildTruncatesToolOutput(t *testing.T) {
	m := New(Options{
		SystemPrompt:       "sys",
		MaxToolOutputChars: 500,
		MaxHistoryChars:    10000,
	})
	m.AddUserMessage("run test")
	m.AddAssistantMessage(llm.Message{
		ToolCalls: []llm.ToolCall{{
			ID:       "call_1",
			Type:     "function",
			Function: llm.FunctionCall{Name: "run_shell", Arguments: `{"cmd":"go test"}`},
		}},
	})
	huge := "START\n" + strings.Repeat("verbose line\n", 1000) + "ERROR: boom\nEND"
	if err := m.AddToolResult("call_1", "run_shell", huge); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// 内部全量历史未被篡改。
	hist := m.History()
	if hist[2].Content != huge {
		t.Fatalf("expected full raw tool output preserved in History()")
	}

	// Build 视图已截断且保留关键错误与配对 ID。
	built := m.Build()
	toolMsg := built[len(built)-1]
	if toolMsg.Role != llm.RoleTool || toolMsg.ToolCallID != "call_1" {
		t.Fatalf("expected paired tool message call_1, got %+v", toolMsg)
	}
	if len([]rune(toolMsg.Content)) > 500 {
		t.Fatalf("expected built tool output <= 500 runes, got %d", len([]rune(toolMsg.Content)))
	}
	if !strings.Contains(toolMsg.Content, "ERROR: boom") {
		t.Fatalf("expected error line extracted in built view, got:\n%s", toolMsg.Content)
	}
}

func TestManager_AtomicToolCallPairsNeverSplit(t *testing.T) {
	m := New(Options{
		SystemPrompt:    "sys",
		MaxHistoryChars: 120,
	})

	// 第 1 轮：带 2 个并行工具调用的原子组（整组字符数较大，应整组被淘汰）。
	m.AddUserMessage("round 1")
	m.AddAssistantMessage(llm.Message{
		ToolCalls: []llm.ToolCall{
			{ID: "call_a", Type: "function", Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path":"a.go"}`}},
			{ID: "call_b", Type: "function", Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path":"b.go"}`}},
		},
	})
	_ = m.AddToolResult("call_a", "read_file", strings.Repeat("x", 80))
	_ = m.AddToolResult("call_b", "read_file", strings.Repeat("y", 80))

	// 第 2 轮：最近的独立原子组（应在预算内完整保留）。
	m.AddAssistantMessage(llm.Message{
		ToolCalls: []llm.ToolCall{
			{ID: "call_c", Type: "function", Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path":"c.go"}`}},
		},
	})
	_ = m.AddToolResult("call_c", "read_file", "short ok")
	m.AddAssistantMessage(llm.Message{Content: "done"})

	built := m.Build()
	// 检查所有 tool 消息前面必然紧跟包含其 ID 的 assistant(tool_calls)，绝无孤儿。
	seenCalls := map[string]bool{}
	for _, msg := range built {
		switch msg.Role {
		case llm.RoleAssistant:
			for _, tc := range msg.ToolCalls {
				seenCalls[tc.ID] = true
			}
		case llm.RoleTool:
			if !seenCalls[msg.ToolCallID] {
				t.Fatalf("found orphan tool message %q without preceding tool_calls in built=%+v", msg.ToolCallID, built)
			}
		}
	}
	if seenCalls["call_a"] || seenCalls["call_b"] {
		t.Fatalf("expected old tool_calls group (call_a, call_b) to be dropped as a whole, got %+v", built)
	}
	if !seenCalls["call_c"] {
		t.Fatalf("expected latest tool_calls group (call_c) preserved, got %+v", built)
	}
}

func TestManager_AlwaysKeepsAtLeastLatestGroup(t *testing.T) {
	m := New(Options{
		SystemPrompt:    "sys",
		MaxHistoryChars: 10, // 极小预算，小于最新单条消息
	})
	m.AddUserMessage("old")
	m.AddUserMessage("this latest message is definitely longer than ten chars")

	built := m.Build()
	if len(built) != 2 {
		t.Fatalf("expected system + latest message (len=2), got %d: %+v", len(built), built)
	}
	if built[1].Content != "this latest message is definitely longer than ten chars" {
		t.Fatalf("unexpected latest message: %+v", built[1])
	}
}
