package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/loop"
	"github.com/0x6c6868/my-harness/internal/session"
)

func TestSessionCLI(t *testing.T) {
	requests := make(chan llm.ChatRequest, 8)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req llm.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		requests <- req
		switch req.Messages[len(req.Messages)-1].Content {
		case "inspect":
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"marker\"}"}}]},"finish_reason":"tool_calls"}]}`)
		case "fail":
			fmt.Fprint(w, `{"choices":[]}`)
		default:
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"total_tokens":12}}`)
		}
	}))
	defer server.Close()
	takeRequest := func() llm.ChatRequest {
		t.Helper()
		select {
		case req := <-requests:
			return req
		default:
			t.Fatal("missing model request")
			return llm.ChatRequest{}
		}
	}
	dir, wd := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(wd, "marker"), []byte("expected-marker"), 0600); err != nil {
		t.Fatal(err)
	}
	for k, v := range map[string]string{"PROVIDER": "openai", "BASE_URL": server.URL, "API_KEY": "test", "SESSION_DIR": dir, "MODEL": "", "WORKDIR": "", "TRACE_FILE": filepath.Join(t.TempDir(), "trace.jsonl"), "TIMEOUT": "10s", "MAX_STEPS": "5", "TEMPERATURE": "0.2"} {
		t.Setenv("HARNESS_"+k, v)
	}
	run := func(ctx context.Context, want int, args ...string) {
		t.Helper()
		if got := runCLI(ctx, args); got != want {
			t.Fatalf("%v: exit %d, want %d", args, got, want)
		}
	}
	ctx := context.Background()
	run(ctx, 0, "--model", "old", "--workdir", wd, "hello")
	takeRequest()
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("files %v: %v", entries, err)
	}
	id := strings.TrimSuffix(entries[0].Name(), ".json")
	store := session.Store{Dir: dir}
	load := func() *session.Session {
		t.Helper()
		s, err := store.Load(id)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	run(ctx, 1, "--session", id, "--max-steps", "1", "inspect")
	req := takeRequest()
	s := load()
	if req.Model != "old" || len(req.Messages) != 4 || req.Messages[0].Role != llm.RoleSystem || req.Messages[1].Content != "hello" || s.WorkDir != wd || s.Status != loop.StopMaxSteps || s.LastError == "" || len(s.History) != 6 || !strings.Contains(s.History[4].Content, "expected-marker") || s.History[5].Role != llm.RoleAssistant {
		t.Fatalf("request %+v session %+v", req, s)
	}
	newDir := t.TempDir()
	run(ctx, 0, "--session", id, "--model", "new", "--workdir", newDir, "continue")
	req = takeRequest()
	s = load()
	if req.Model != "new" || len(req.Messages) != 8 || req.Messages[6].Role != llm.RoleAssistant || req.Messages[7].Content != "continue" || s.WorkDir != newDir || s.Model != "new" || s.Title != "hello" || s.Status != loop.StopCompleted || s.LastError != "" || s.TurnCount != 3 || s.Turns[2].Usage.TotalTokens != 12 || s.Turns[1].Error == "" || s.Turns[0].RunID == "" || len(s.Tools) != 3 {
		t.Fatalf("request %+v session %+v", req, s)
	}
	t.Setenv("HARNESS_MODEL", "env")
	t.Setenv("HARNESS_WORKDIR", wd)
	run(ctx, 0, "--session", id, "again")
	if (takeRequest()).Model != "env" || load().WorkDir != wd {
		t.Fatal("env overrides ignored")
	}
	path := filepath.Join(dir, id+".json")
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	expired, stop := context.WithTimeout(ctx, 0)
	defer stop()
	for _, args := range [][]string{nil, {"--session", id}} {
		args = append(args, "fail")
		run(canceled, 130, args...)
		run(expired, 124, args...)
		run(ctx, 1, args...)
		takeRequest()
	}
	after, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(before, after) {
		t.Fatal("failed turn changed session")
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 1 {
		t.Fatalf("unexpected files %v %v", files, err)
	}
}
