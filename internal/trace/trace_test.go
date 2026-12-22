package trace

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/0x6c6868/my-harness/internal/llm"
)

func TestOpenFileDirectoryAndImmediateFlush(t *testing.T) {
	dir := t.TempDir()
	w, path, err := OpenFile(dir, "run_test_001")
	if err != nil {
		t.Fatalf("OpenFile(dir): %v", err)
	}
	defer w.Close()

	wantPath := filepath.Join(dir, "run_test_001.jsonl")
	if path != wantPath || w.Path() != wantPath {
		t.Fatalf("path = %q (w.Path=%q), want %q", path, w.Path(), wantPath)
	}

	events := []Event{
		{
			Step: 0,
			Type: EventRunStart,
			RunStart: &RunStartData{
				Prompt:   "hello",
				Model:    "deepseek-chat",
				MaxSteps: 5,
				WorkDir:  dir,
				Tools:    []string{"read_file", "run_shell", "write_file"},
			},
		},
		{
			Step:       1,
			Type:       EventLLMCall,
			DurationMS: 42,
			LLMCall: &LLMCallData{
				MessageCount: 2,
				Content:      "calling tool",
				FinishReason: "tool_calls",
				Usage:        llm.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
			},
		},
		{
			Step:       1,
			Type:       EventToolCall,
			DurationMS: 8,
			ToolCall: &ToolCallData{
				CallID:      "call_1",
				Name:        "read_file",
				Arguments:   `{"path":"a.txt"}`,
				Output:      "hello",
				OutputChars: 5,
				IsError:     false,
			},
		},
		{
			Step:       1,
			Type:       EventRunEnd,
			DurationMS: 60,
			RunEnd: &RunEndData{
				StopReason:      "completed",
				TotalSteps:      1,
				TotalDurationMS: 60,
				TotalUsage:      llm.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
			},
		},
	}

	// 验证每写入一条立即落盘（在 Close 之前即可直接读到最新行）。
	for i, ev := range events {
		if err := w.Write(ev); err != nil {
			t.Fatalf("Write(%d): %v", i, err)
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("ReadFile after write %d: %v", i, err)
		}
		lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
		if len(lines) != i+1 {
			t.Fatalf("after write %d: got %d flushed lines, want %d", i, len(lines), i+1)
		}

		var decoded map[string]any
		if err := json.Unmarshal([]byte(lines[i]), &decoded); err != nil {
			t.Fatalf("line %d invalid JSON: %v", i, err)
		}
		for _, field := range []string{"ts", "run_id", "step", "type", "duration_ms"} {
			if _, ok := decoded[field]; !ok {
				t.Fatalf("line %d missing required field %q: %s", i, field, lines[i])
			}
		}
		if decoded["run_id"] != "run_test_001" {
			t.Fatalf("line %d run_id = %v, want run_test_001", i, decoded["run_id"])
		}
		if decoded["type"] != string(ev.Type) {
			t.Fatalf("line %d type = %v, want %s", i, decoded["type"], ev.Type)
		}
	}
}

func TestOpenFileExplicitFileCreatesParentDir(t *testing.T) {
	target := filepath.Join(t.TempDir(), "nested", "custom.jsonl")
	w, path, err := OpenFile(target, "run_explicit")
	if err != nil {
		t.Fatalf("OpenFile(file): %v", err)
	}
	if err := w.Write(Event{Type: EventRunStart, RunStart: &RunStartData{Prompt: "hi"}}); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if path != target {
		t.Fatalf("path = %q, want %q", path, target)
	}
	if _, err := os.Stat(target); err != nil {
		t.Fatalf("expected file at %q: %v", target, err)
	}
}
