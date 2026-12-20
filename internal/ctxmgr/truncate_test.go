package ctxmgr

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestTruncateToolOutput_WithinLimitUnchanged(t *testing.T) {
	raw := "all tests passed\nok github.com/0x6c6868/my-harness/internal/ctxmgr"
	got := TruncateToolOutput(raw, TruncateOptions{MaxChars: 500})
	if got != raw {
		t.Fatalf("expected unchanged output, got %q", got)
	}
}

func TestTruncateToolOutput_LargeMultilineLogExtractsHeadMatchTail(t *testing.T) {
	var b strings.Builder
	b.WriteString("HEADER_START: go test ./...\n")
	for i := 0; i < 1500; i++ {
		if i == 700 {
			b.WriteString("FAIL: TestAgentLoop timed out waiting for tool response\n")
		} else if i == 900 {
			b.WriteString("ERROR: unexpected EOF while reading config.yaml\n")
		} else {
			b.WriteString("info: normal routine verbose log line padding 0123456789abcdef\n")
		}
	}
	b.WriteString("TAIL_END: summary 1 failed, 12 passed\n")
	raw := b.String()

	const maxChars = 1200
	got := TruncateToolOutput(raw, TruncateOptions{MaxChars: maxChars})

	if len([]rune(got)) > maxChars {
		t.Fatalf("expected len <= %d, got %d", maxChars, len([]rune(got)))
	}
	for _, want := range []string{
		`<tool_output truncated="true"`,
		"<head>",
		"HEADER_START",
		"<matched_lines>",
		"FAIL: TestAgentLoop",
		"ERROR: unexpected EOF",
		"<tail>",
		"TAIL_END",
		"</tool_output>",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("expected truncated output to contain %q, got:\n%s", want, got)
		}
	}
}

func TestTruncateToolOutput_SingleLineHugePayloadDoesNotBypassLimit(t *testing.T) {
	// 反例测试：无换行符的单行 10 万字且包含 error 关键词，不能击穿 maxChars 上限。
	raw := "PREFIX_" + strings.Repeat("a", 50000) + "fatal_error_here" + strings.Repeat("b", 50000) + "_SUFFIX"
	const maxChars = 1000
	got := TruncateToolOutput(raw, TruncateOptions{MaxChars: maxChars})

	if len([]rune(got)) > maxChars {
		t.Fatalf("single-line payload bypassed limit: len=%d > %d", len([]rune(got)), maxChars)
	}
	if !strings.Contains(got, "PREFIX_") || !strings.Contains(got, "_SUFFIX") {
		t.Fatalf("expected head and tail preserved, got:\n%s", got)
	}
}

func TestTruncateToolOutput_NoKeywordsOmitsMatchedSection(t *testing.T) {
	raw := "HEAD_" + strings.Repeat("normal line without issues\n", 400) + "_TAIL"
	got := TruncateToolOutput(raw, TruncateOptions{MaxChars: 800})

	if strings.Contains(got, "<matched_lines>") {
		t.Fatalf("expected <matched_lines> omitted when no keywords match, got:\n%s", got)
	}
	if !strings.Contains(got, "HEAD_") || !strings.Contains(got, "_TAIL") {
		t.Fatalf("expected head and tail present, got:\n%s", got)
	}
}

func TestTruncateToolOutput_ChineseUTF8RemainsValid(t *testing.T) {
	raw := "开头中文日志：" + strings.Repeat("测试上下文截断中文字符完整性", 500) + "结尾中文汇总"
	got := TruncateToolOutput(raw, TruncateOptions{MaxChars: 600})

	if !utf8.ValidString(got) {
		t.Fatalf("truncated Chinese string produced invalid UTF-8")
	}
	if len([]rune(got)) > 600 {
		t.Fatalf("expected rune len <= 600, got %d", len([]rune(got)))
	}
}
