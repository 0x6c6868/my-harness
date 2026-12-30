package session

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/0x6c6868/my-harness/internal/ctxmgr"
	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/loop"
)

func TestSessionCompactionMaxStepsAndRollback(t *testing.T) {
	store := Store{Dir: t.TempDir()}
	s := New("hello", "system")
	s.Model, s.WorkDir = "offline", store.Dir
	history := []llm.Message{
		{Role: llm.RoleUser, Content: "原始目标"},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "x"}, {ID: "y"}}},
		{Role: llm.RoleTool, ToolCallID: "y", Content: strings.Repeat("内容", 5000)},
		{Role: llm.RoleTool, ToolCallID: "x", Content: "结果"},
	}
	res := loop.AgentResult{
		RunResult:  loop.RunResult{StopReason: loop.StopMaxSteps, Steps: 1},
		History:    history,
		Compaction: ctxmgr.CompactionState{Summary: "摘要", CompactedCount: 1},
	}
	if ok, err := store.SaveTurn(s, res, loop.ErrMaxStepsReached); !ok || err != nil {
		t.Fatal(ok, err)
	}
	s, err := store.Load(s.ID)
	if err != nil {
		t.Fatal(err)
	}
	if s.Compaction == nil || s.Compaction.UpdatedAt.IsZero() || s.compaction() != res.Compaction || len(s.History) != 5 ||
		s.History[0].Content != "原始目标" || s.History[2].Content != history[2].Content || s.History[4].Role != llm.RoleAssistant || s.validateHistory() != nil {
		t.Fatal("incomplete history or summary on max_steps")
	}
	mgr, err := s.Context()
	if err != nil || mgr.Compaction() != res.Compaction || mgr.Build()[2].ToolCalls[1].ID != "y" {
		t.Fatalf("bad restore: %v", err)
	}
	path := filepath.Join(store.Dir, s.ID+".json")
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, reason := range []loop.StopReason{loop.StopError, loop.StopInterrupted, loop.StopTimeout} {
		failed := loop.AgentResult{
			RunResult:  loop.RunResult{StopReason: reason},
			Compaction: ctxmgr.CompactionState{Summary: "不应保存", CompactedCount: 4},
		}
		if ok, err := store.SaveTurn(s, failed, errors.New("failure")); ok || err != nil {
			t.Fatal(ok, err)
		}
	}
	if after, err := os.ReadFile(path); err != nil || !bytes.Equal(before, after) || s.compaction() != res.Compaction || s.TurnCount != 1 {
		t.Fatal("uncommitted state escaped the failed turn")
	}
}

func TestSessionRejectsInvalidCompaction(t *testing.T) {
	store := Store{Dir: t.TempDir()}
	s := New("old", "system")
	s.Model, s.WorkDir = "offline", store.Dir
	res := loop.AgentResult{
		RunResult: loop.RunResult{StopReason: loop.StopCompleted},
		History: []llm.Message{
			{Role: llm.RoleUser}, {Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "a"}, {ID: "b"}}},
			{Role: llm.RoleTool, ToolCallID: "a"}, {Role: llm.RoleTool, ToolCallID: "b"}, {Role: llm.RoleAssistant},
		},
	}
	if ok, err := store.SaveTurn(s, res, nil); !ok || err != nil {
		t.Fatal(ok, err)
	}
	path := filepath.Join(store.Dir, s.ID+".json")
	old, err := os.ReadFile(path)
	if err != nil || bytes.Contains(old, []byte(`"compaction"`)) {
		t.Fatal("unexpected compaction", err)
	}
	if restored, err := store.Load(s.ID); err != nil || restored.Compaction != nil {
		t.Fatal("legacy session", err)
	}
	for _, bad := range []CompactionState{
		{Summary: "bad", CompactedCount: -1}, {Summary: "bad", CompactedCount: 6},
		{Summary: " \t", CompactedCount: 1}, {Summary: "bad", CompactedCount: 0},
		{Summary: "bad", CompactedCount: 2}, {Summary: "bad", CompactedCount: 3},
	} {
		s.Compaction = &bad
		if _, err := s.Context(); err == nil || !strings.Contains(err.Error(), "compaction") {
			t.Fatal(bad, err)
		}
		data, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := store.Load(s.ID); err == nil || !strings.Contains(err.Error(), "compaction") {
			t.Fatal(bad, err)
		}
	}
}

func TestInvalidSession(t *testing.T) {
	store := Store{Dir: t.TempDir()}
	s := New(" 你好\n"+strings.Repeat("灰", 60), "system")
	if s.Title != "你好 "+strings.Repeat("灰", 37) {
		t.Fatal(s.Title)
	}
	for _, id := range []string{"", "..", "../evil", "a/b", `a\b`, "a..b"} {
		if _, err := store.Load(id); err == nil {
			t.Fatal(id)
		}
		if err := store.save(&Session{ID: id}); err == nil || !strings.Contains(err.Error(), "invalid session ID") {
			t.Fatal(id, err)
		}
	}
	if _, err := store.Load(s.ID); !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	path := filepath.Join(store.Dir, s.ID+".json")
	for _, data := range []string{"{", `{"version":1,"id":"` + s.ID + `","history":[{"role":"user"},{"role":"assistant","tool_calls":[{"id":"c"}]}]}`} {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := store.Load(s.ID); err == nil || (!strings.Contains(err.Error(), "JSON") && !strings.Contains(err.Error(), "tool_calls")) {
			t.Fatal(err)
		}
		if got, err := os.ReadFile(path); err != nil || string(got) != data {
			t.Fatal("damaged file modified")
		}
	}
}

func TestHistoryPairing(t *testing.T) {
	u := llm.Message{Role: llm.RoleUser}
	a := llm.Message{Role: llm.RoleAssistant}
	calls := llm.Message{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "x"}, {ID: "y"}}}
	x := llm.Message{Role: llm.RoleTool, ToolCallID: "x"}
	y := llm.Message{Role: llm.RoleTool, ToolCallID: "y"}
	for _, h := range [][]llm.Message{{{Role: llm.RoleSystem}, u, a}, {u, x, a}, {u, calls, x, a}, {u, calls, x, x, a}, {u, calls, x, y}, {u, calls, x, u, a}} {
		if _, err := (&Session{History: h, TurnCount: 1}).Context(); err == nil {
			t.Fatal(h)
		}
	}
	if _, err := (&Session{History: []llm.Message{u, calls, y, x, a}, TurnCount: 1}).Context(); err != nil {
		t.Fatal(err)
	}
}

func TestRenameFailureCleansTemp(t *testing.T) {
	store := Store{Dir: t.TempDir()}
	s := New("hello", "system")
	s.WorkDir, s.Model = store.Dir, "test"
	if err := os.Mkdir(filepath.Join(store.Dir, s.ID+".json"), 0700); err != nil {
		t.Fatal(err)
	}
	saved, err := store.SaveTurn(s, loop.AgentResult{RunResult: loop.RunResult{StopReason: loop.StopCompleted}, History: []llm.Message{{Role: llm.RoleUser}, {Role: llm.RoleAssistant}}}, nil)
	if saved || err == nil || s.TurnCount != 0 {
		t.Fatal(saved, err, s)
	}
	if files, err := os.ReadDir(store.Dir); err != nil || len(files) != 1 || !files[0].IsDir() {
		t.Fatal(files, err)
	}
	for _, badName := range []string{"", ".", "..", "../escape.json", "sub/file.json"} {
		if err := WriteFileAtomic(store.Dir, badName, []byte("x")); err == nil {
			t.Fatalf("WriteFileAtomic should reject invalid filename %q", badName)
		}
	}
}

func TestSessionRepeatedFailureSaveAndReload(t *testing.T) {
	store := Store{Dir: t.TempDir()}
	s := New("fix bug", "system")
	s.Model, s.WorkDir = "offline", store.Dir
	history := []llm.Message{
		{Role: llm.RoleUser, Content: "fix bug"},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c1"}, {ID: "c2"}}},
		{Role: llm.RoleTool, ToolCallID: "c1", Name: "run_shell", Content: "exit status 1"},
		{Role: llm.RoleTool, ToolCallID: "c2", Name: "read_file", Content: "tool skipped (read_file): stopped due to repeated tool failure limit (3)"},
	}
	res := loop.AgentResult{
		RunResult:  loop.RunResult{StopReason: loop.StopRepeatedFailure, Steps: 2},
		History:    history,
		Compaction: ctxmgr.CompactionState{Summary: "压缩摘要", CompactedCount: 1},
		RunID:      "run_rf",
	}
	ok, err := store.SaveTurn(s, res, loop.ErrRepeatedFailure)
	if !ok || err != nil {
		t.Fatalf("SaveTurn failed: ok=%v err=%v", ok, err)
	}
	loaded, err := store.Load(s.ID)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if loaded.Status != loop.StopRepeatedFailure ||
		!strings.Contains(loaded.LastError, "repeated tool failure") ||
		loaded.Compaction == nil || loaded.Compaction.Summary != "压缩摘要" ||
		len(loaded.History) != 5 ||
		loaded.History[4].Role != llm.RoleAssistant ||
		!strings.Contains(loaded.History[4].Content, "repeated tool failure") {
		t.Fatalf("unexpected loaded session: %+v", loaded)
	}
	mgr, err := loaded.Context()
	if err != nil {
		t.Fatalf("Context restore failed: %v", err)
	}
	if mgr.Compaction() != res.Compaction {
		t.Fatalf("compaction not restored: %+v", mgr.Compaction())
	}
}

func TestSessionCacheUsagePersistenceAndLegacyCompatibility(t *testing.T) {
	store := Store{Dir: t.TempDir()}

	// 1. 旧 Session JSON 不含 prompt_cache_hit_tokens / prompt_cache_miss_tokens：加载后置为 -1（不可用），原 token 保持不变。
	legacyID := "legacy_day12"
	legacyJSON := `{
		"version": 1,
		"id": "legacy_day12",
		"title": "legacy",
		"model": "deepseek-chat",
		"workdir": "/tmp",
		"system_prompt": "sys",
		"status": "completed",
		"turn_count": 1,
		"turns": [{
			"turn_index": 1,
			"run_id": "run_legacy",
			"status": "completed",
			"steps": 1,
			"usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}
		}],
		"history": [
			{"role": "user", "content": "hi"},
			{"role": "assistant", "content": "hello"}
		]
	}`
	if err := os.WriteFile(filepath.Join(store.Dir, legacyID+".json"), []byte(legacyJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	loaded, err := store.Load(legacyID)
	if err != nil {
		t.Fatalf("Load legacy session failed: %v", err)
	}
	wantLegacy := llm.Usage{
		PromptTokens: 50, CompletionTokens: 10, TotalTokens: 60,
		PromptCacheHitTokens: llm.CacheTokensUnavailable, PromptCacheMissTokens: llm.CacheTokensUnavailable,
	}
	if loaded.Turns[0].Usage != wantLegacy || loaded.Turns[0].Usage.HasCacheUsage() {
		t.Fatalf("legacy usage = %+v, want %+v", loaded.Turns[0].Usage, wantLegacy)
	}

	// 2. 新轮次保存显式 0 命中与正常命中：只落盘原始计数（不落盘百分比），重载后精确还原。
	res2 := loop.AgentResult{
		RunResult:  loop.RunResult{StopReason: loop.StopCompleted, Steps: 1},
		RunID:      "run_day13",
		TotalUsage: llm.Usage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120, PromptCacheHitTokens: 0, PromptCacheMissTokens: 100},
		History: append(loaded.History,
			llm.Message{Role: llm.RoleUser, Content: "next"},
			llm.Message{Role: llm.RoleAssistant, Content: "done"},
		),
	}
	if ok, err := store.SaveTurn(loaded, res2, nil); !ok || err != nil {
		t.Fatalf("SaveTurn failed: ok=%v err=%v", ok, err)
	}
	raw, err := os.ReadFile(filepath.Join(store.Dir, legacyID+".json"))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(raw, []byte("hit_rate")) || bytes.Contains(raw, []byte("cache_rate")) {
		t.Fatalf("persisted session JSON must only store raw counts, not rates:\n%s", raw)
	}
	reloaded, err := store.Load(legacyID)
	if err != nil {
		t.Fatalf("reload session failed: %v", err)
	}
	if reloaded.Turns[0].Usage != wantLegacy || reloaded.Turns[1].Usage != res2.TotalUsage {
		t.Fatalf("reloaded turns usage mismatch: t0=%+v t1=%+v", reloaded.Turns[0].Usage, reloaded.Turns[1].Usage)
	}
}
