package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/0x6c6868/my-harness/internal/ctxmgr"
	"github.com/0x6c6868/my-harness/internal/llm"
)

func main() {
	which := flag.String("case", "all", "指定运行单个 case: 1 | 2 | 3 | 4 | all")
	flag.Parse()

	switch *which {
	case "1":
		case1LargeMultilineLog()
	case "2":
		case2SingleLineAntiBypass()
	case "3":
		case3AtomicPairTrimming()
	case "4":
		case4SafetyGuards()
	case "all":
		case1LargeMultilineLog()
		case2SingleLineAntiBypass()
		case3AtomicPairTrimming()
		case4SafetyGuards()
	default:
		fmt.Fprintf(os.Stderr, "未知 case: %q，请使用 -case 1 | 2 | 3 | 4 | all\n", *which)
		os.Exit(2)
	}
}

func case1LargeMultilineLog() {
	fmt.Println("========================================")
	fmt.Println("Case 1: 10万字多行日志 → 内部存全量 vs Build 截断为高信噪比 XML")
	fmt.Println("========================================")

	m := ctxmgr.New(ctxmgr.Options{
		SystemPrompt:       "You are a concise Go engineering assistant.",
		MaxToolOutputChars: 900, // 为了终端一眼看清，这里把上限调小到 900 字符
	})
	m.AddUserMessage("帮我跑一下 go test 并定位失败原因")
	m.AddAssistantMessage(llm.Message{
		ToolCalls: []llm.ToolCall{{
			ID:       "call_test_1",
			Type:     "function",
			Function: llm.FunctionCall{Name: "run_shell", Arguments: `{"cmd":"go test ./..."}`},
		}},
	})

	var logBuf strings.Builder
	logBuf.WriteString("=== RUN go test ./... (Go 1.26.3 arm64) ===\n")
	for i := 0; i < 1600; i++ {
		switch i {
		case 600:
			logBuf.WriteString("FAIL: TestAgentLoop timed out after 30s waiting for tool call\n")
		case 1100:
			logBuf.WriteString("ERROR: context deadline exceeded on step 4\n")
		default:
			logBuf.WriteString("info: routine debug trace padding 0123456789abcdefghijklmnopqrstuvwxyz\n")
		}
	}
	logBuf.WriteString("=== SUMMARY: 1 failed, 14 passed ===\n")
	raw := logBuf.String()

	_ = m.AddToolResult("call_test_1", "run_shell", raw)

	hist := m.History()
	built := m.Build()
	toolView := built[len(built)-1]

	fmt.Printf("History() 内部保存的原始工具输出长度: %d 字符\n", len([]rune(hist[2].Content)))
	fmt.Printf("Build()   发给 LLM 的工具输出长度:   %d 字符 (上限 900)\n", len([]rune(toolView.Content)))
	fmt.Println("--- 发给 LLM 的实际工具消息内容 ---")
	fmt.Println(toolView.Content)
	fmt.Println()
}

func case2SingleLineAntiBypass() {
	fmt.Println("========================================")
	fmt.Println("Case 2: 反例测试 — 单行 10 万字无换行 + 中文 UTF-8 截断")
	fmt.Println("========================================")

	singleLine := "JSON_START:" + strings.Repeat("无换行数据填充", 7000) + "fatal_error_inside" + strings.Repeat("尾部数据填充", 7000) + ":JSON_END"
	out := ctxmgr.TruncateToolOutput(singleLine, ctxmgr.TruncateOptions{MaxChars: 600})

	fmt.Printf("原始长度: %d 字符 | 截断后长度: %d 字符 (上限 600)\n", len([]rune(singleLine)), len([]rune(out)))
	fmt.Println(out)
	fmt.Println()
}

func case3AtomicPairTrimming() {
	fmt.Println("========================================")
	fmt.Println("Case 3: 滑动窗口整组淘汰 — System Prompt 保护 + tool_calls 成对一致性")
	fmt.Println("========================================")

	m := ctxmgr.New(ctxmgr.Options{
		SystemPrompt:    "SYSTEM_RULE: 始终保持简洁",
		MaxHistoryChars: 140, // 故意设小预算，触发淘汰旧轮次
	})

	// 第 1 轮（旧）：含 2 个并行工具调用，整组体积较大，应该整组被淘汰
	m.AddUserMessage("第1轮：读一下 a.go 和 b.go")
	m.AddAssistantMessage(llm.Message{
		ToolCalls: []llm.ToolCall{
			{ID: "call_a", Type: "function", Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path":"a.go"}`}},
			{ID: "call_b", Type: "function", Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path":"b.go"}`}},
		},
	})
	_ = m.AddToolResult("call_a", "read_file", strings.Repeat("a", 80))
	_ = m.AddToolResult("call_b", "read_file", strings.Repeat("b", 80))

	// 第 2 轮（新）：含 1 个工具调用 + 最终回复，应该完整保留
	m.AddAssistantMessage(llm.Message{
		ToolCalls: []llm.ToolCall{
			{ID: "call_c", Type: "function", Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path":"c.go"}`}},
		},
	})
	_ = m.AddToolResult("call_c", "read_file", "package c")
	m.AddAssistantMessage(llm.Message{Content: "c.go 读取完成"})

	fmt.Printf("History() 内部全量消息数: %d 条\n", len(m.History()))
	built := m.Build()
	fmt.Printf("Build()   裁剪后发给 LLM: %d 条\n", len(built))
	for i, msg := range built {
		var extra string
		if len(msg.ToolCalls) > 0 {
			ids := make([]string, 0, len(msg.ToolCalls))
			for _, tc := range msg.ToolCalls {
				ids = append(ids, tc.ID)
			}
			extra = fmt.Sprintf(" tool_calls=%v", ids)
		}
		if msg.ToolCallID != "" {
			extra = fmt.Sprintf(" tool_call_id=%s", msg.ToolCallID)
		}
		fmt.Printf("  [%d] role=%-9s%s content=%q\n", i, msg.Role, extra, msg.Content)
	}
	fmt.Println()
}

func case4SafetyGuards() {
	fmt.Println("========================================")
	fmt.Println("Case 4: 防呆边界 — 拒绝误塞 System / 空 ToolCallID / 极小预算兜底")
	fmt.Println("========================================")

	m := ctxmgr.New(ctxmgr.Options{
		SystemPrompt:    "SYSTEM_PROTECTED",
		MaxHistoryChars: 10, // 比最新消息还小的极限预算
	})

	errSys := m.AddMessage(llm.Message{Role: llm.RoleSystem, Content: "hack"})
	errTool := m.AddToolResult("", "read_file", "oops")
	fmt.Printf("1. AddMessage(RoleSystem) 返回错误: %v\n", errSys)
	fmt.Printf("2. AddToolResult(空ID)   返回错误: %v\n", errTool)

	m.AddUserMessage("旧消息")
	m.AddUserMessage("这是一条远远超过 10 个字符的最新用户消息")
	built := m.Build()
	fmt.Printf("3. 极限预算(10字符)仍保留 %d 条: [0]=%s(%q), [1]=%s(%q)\n",
		len(built), built[0].Role, built[0].Content, built[1].Role, built[1].Content)
}
