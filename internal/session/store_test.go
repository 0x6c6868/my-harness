package session

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/loop"
)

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
}
