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

func TestMemoryPlacementBudgetAndNonLeak(t *testing.T) {
	mgr := New(Options{
		SystemPrompt:    "base system",
		MaxHistoryChars: 100,
	})
	mgr.AddUserMessage("old user message")
	mgr.AddAssistantMessage(llm.Message{Role: llm.RoleAssistant, Content: "old assistant reply"})
	mgr.AddUserMessage("latest question")

	if err := mgr.RestoreCompaction(CompactionState{Summary: "short summary", CompactedCount: 2}); err != nil {
		t.Fatal(err)
	}

	memBlock := "<global_memory>\n- Prefer concise Go\n</global_memory>"
	mgr.SetMemory(memBlock)

	built := mgr.Build()
	if len(built) < 6 {
		t.Fatalf("unexpected built messages: %+v", built)
	}
	if built[0].Role != llm.RoleSystem || built[0].Content != "base system" {
		t.Fatalf("system prompt must stay pure and untrusted memory must not get system role: %+v", built[0])
	}
	if built[1].Role != llm.RoleUser || built[1].Content != memBlock {
		t.Fatalf("memory must appear as user reference right after system: %+v", built[1])
	}
	if built[2].Role != llm.RoleAssistant {
		t.Fatalf("expected assistant separator between memory and summary: %+v", built[2])
	}
	if built[3].Role != llm.RoleUser || !strings.Contains(built[3].Content, "<conversation_summary>") {
		t.Fatalf("summary must appear after memory: %+v", built[3])
	}
	for i := 1; i < len(built); i++ {
		if built[i].Role == llm.RoleUser && built[i-1].Role == llm.RoleUser {
			t.Fatalf("consecutive user messages at %d: %+v", i, built)
		}
		if built[i].Role == llm.RoleAssistant && built[i-1].Role == llm.RoleAssistant {
			t.Fatalf("consecutive assistant messages at %d: %+v", i, built)
		}
	}

	if mgr.SystemPrompt() != "base system" {
		t.Fatalf("base system prompt mutated: %q", mgr.SystemPrompt())
	}
	for _, h := range mgr.History() {
		if strings.Contains(h.Content, "<global_memory>") {
			t.Fatalf("memory leaked into raw history: %+v", h)
		}
	}

	mgr.AddAssistantMessage(llm.Message{Role: llm.RoleAssistant, Content: "latest reply"})
	mgr.AddUserMessage("next question")
	if err := mgr.Compact(50, true, func(in CompactionInput) (string, error) {
		for _, g := range in.Groups {
			for _, m := range g {
				if strings.Contains(m.Content, "<global_memory>") {
					t.Fatalf("memory leaked into compaction input groups: %+v", m)
				}
			}
		}
		preview := in.Preview("merged summary")
		if len(preview) < 2 || preview[0].Role != llm.RoleSystem || preview[1].Role != llm.RoleUser || preview[1].Content != memBlock {
			t.Fatalf("compaction preview missing memory budget: %+v", preview)
		}
		return "merged summary", nil
	}); err != nil {
		t.Fatalf("Compact failed: %v", err)
	}

	mgr.SetMemory("")
	for _, m := range mgr.Build() {
		if strings.Contains(m.Content, "<global_memory>") {
			t.Fatalf("SetMemory(\"\") did not remove memory from Build output: %+v", m)
		}
	}

	// 若紧随记忆之后已是 assistant（例如无摘要且滑窗仅保留最新 assistant），不额外插合成 assistant 避免连续 assistant。
	assistOnly := New(Options{SystemPrompt: "base system", MaxHistoryChars: 10})
	assistOnly.AddUserMessage("very old user prompt")
	assistOnly.AddAssistantMessage(llm.Message{Role: llm.RoleAssistant, Content: "latest assistant"})
	assistOnly.SetMemory(memBlock)
	aoBuilt := assistOnly.Build()
	if len(aoBuilt) != 3 || aoBuilt[0].Role != llm.RoleSystem || aoBuilt[1].Role != llm.RoleUser || aoBuilt[2].Role != llm.RoleAssistant || aoBuilt[2].Content != "latest assistant" {
		t.Fatalf("unexpected build when history starts with assistant: %+v", aoBuilt)
	}
}

func TestPrefixByTokensMatchesEstimate(t *testing.T) {
	text := "hello world 你好世界 123456789 记忆截断测试"
	for limit := 0; limit <= EstimateTextTokens(text)+2; limit++ {
		got := PrefixByTokens(text, limit)
		if !strings.HasPrefix(text, got) {
			t.Fatalf("limit=%d: %q is not a prefix", limit, got)
		}
		if est := EstimateTextTokens(got); est > limit {
			t.Fatalf("limit=%d: prefix %q estimated %d > %d", limit, got, est, limit)
		}
		if len(got) < len(text) {
			// 再多取一个 rune 应超出 limit，证明是单遍最长前缀。
			rest := []rune(text[len(got):])
			if nextEst := EstimateTextTokens(got + string(rest[0])); nextEst <= limit {
				t.Fatalf("limit=%d: prefix %q was not maximal (next est=%d)", limit, got, nextEst)
			}
		}
	}
}
