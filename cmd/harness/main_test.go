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
	t.Setenv("HARNESS_MAX_CONTEXT_TOKENS", "")
	t.Setenv("HARNESS_COMPACT_THRESHOLD", "")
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

func TestSessionCLICompactionAndResume(t *testing.T) {
	requests := make(chan llm.ChatRequest, 16)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req llm.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		requests <- req
		last := req.Messages[len(req.Messages)-1].Content
		answer := "ok"
		switch {
		case req.MaxTokens > 0:
			answer = "初次摘要"
			if strings.Contains(last, "初次摘要") {
				answer = "合并摘要"
			}
			if strings.Contains(last, "合并摘要") {
				answer = "应急摘要"
			}
		case last == "fail":
			http.Error(w, "main failed", http.StatusInternalServerError)
			return
		case last == "overflow" && strings.Contains(req.Messages[1].Content, "合并摘要"):
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"error":{"code":"context_length_exceeded","type":"invalid_request_error","message":"too long"}}`)
			return
		}
		fmt.Fprintf(w, `{"choices":[{"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],"usage":{"total_tokens":10}}`, answer)
	}))
	defer server.Close()
	dir := t.TempDir()
	for k, v := range map[string]string{
		"PROVIDER": "openai", "BASE_URL": server.URL, "API_KEY": "test", "SESSION_DIR": dir,
		"WORKDIR": t.TempDir(), "MODEL": "offline", "MAX_STEPS": "1", "TRACE_FILE": "",
		"MAX_CONTEXT_TOKENS": "128000", "COMPACT_THRESHOLD": "0.98", "TIMEOUT": "5s", "TEMPERATURE": "0.2",
	} {
		t.Setenv("HARNESS_"+k, v)
	}
	run := func(code, calls int, args ...string) []llm.ChatRequest {
		t.Helper()
		got := runCLI(t.Context(), args)
		if got != code || len(requests) != calls {
			t.Fatalf("exit=%d calls=%d, want exit=%d calls=%d", got, len(requests), code, calls)
		}
		out := make([]llm.ChatRequest, calls)
		for i := range out {
			out[i] = <-requests
		}
		return out
	}
	old := strings.Repeat("旧", 2000) + "原始目标"
	run(0, 1, old)
	files, err := os.ReadDir(dir)
	if err != nil || len(files) != 1 {
		t.Fatal(files, err)
	}
	id := strings.TrimSuffix(files[0].Name(), ".json")
	store := session.Store{Dir: dir}
	load := func() *session.Session {
		t.Helper()
		s, err := store.Load(id)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	// 两个 CLI 参数共同覆盖环境变量，当前轮预算必须作用于已恢复的历史。
	pair := run(0, 2, "--session", id, "--max-context-tokens", "4096", "--compact-threshold", "0.5", "continue")
	s := load()
	if !strings.Contains(pair[0].Messages[1].Content, "原始目标") || !strings.Contains(pair[1].Messages[1].Content, "初次摘要") ||
		s.Compaction == nil || s.Compaction.CompactedCount != 1 || s.Compaction.Summary != "初次摘要" || s.Compaction.UpdatedAt.IsZero() ||
		s.History[0].Content != old || len(s.History) != 4 || s.Turns[1].Usage.TotalTokens != 20 {
		t.Fatal("first summary or raw history was not persisted")
	}
	// 恢复时用本次环境预算，直接复用摘要。实际请求中既没有旧原文，也没有二次摘要调用。
	added := strings.Repeat("新", 2000) + "新增目标"
	main := run(0, 1, "--session", id, added)[0]
	if main.Messages[0].Content != defaultSystemPrompt || main.Messages[1].Content != "<conversation_summary>\n初次摘要\n</conversation_summary>" ||
		main.Messages[2].Role != llm.RoleAssistant || *load().Compaction != *s.Compaction {
		t.Fatal("saved summary was lost or re-created")
	}
	t.Setenv("HARNESS_MAX_CONTEXT_TOKENS", "4096")
	t.Setenv("HARNESS_COMPACT_THRESHOLD", "0.5")
	path := filepath.Join(dir, files[0].Name())
	before, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	failed := run(1, 2, "--session", id, "fail")
	if after, err := os.ReadFile(path); err != nil || !bytes.Equal(before, after) || !strings.Contains(failed[1].Messages[1].Content, "合并摘要") {
		t.Fatal("failed main request changed the saved compaction")
	}
	pair = run(0, 2, "--session", id, "finish")
	body := pair[0].Messages[1].Content
	s = load()
	if !strings.Contains(body, "初次摘要") || !strings.Contains(body, "新增目标") || strings.Contains(body, "原始目标") ||
		s.Compaction.Summary != "合并摘要" || s.Compaction.CompactedCount != 5 || len(s.History) != 8 ||
		s.History[0].Content != old || s.History[4].Content != added || s.TurnCount != 4 {
		t.Fatal("rolling summary repeated or lost original messages")
	}
	// 本地 HTTP 400 经真实客户端解析，在同一个 step 内完成摘要和主请求重发。
	attempts := run(0, 3, "--session", id, "overflow")
	s = load()
	if attempts[1].MaxTokens == 0 || !strings.Contains(attempts[2].Messages[1].Content, "应急摘要") ||
		s.Turns[4].Steps != 1 || s.Turns[4].Usage.TotalTokens != 20 || s.Compaction.CompactedCount != 8 {
		t.Fatal("HTTP overflow recovery consumed an extra step or missed the summary")
	}
}
