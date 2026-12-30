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
	"github.com/0x6c6868/my-harness/internal/trace"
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

func setTestCLIEnv(t *testing.T, serverURL, sessDir, wd, tracePath string) {
	t.Helper()
	for k, v := range map[string]string{
		"PROVIDER": "openai", "BASE_URL": serverURL, "API_KEY": "test", "SESSION_DIR": sessDir,
		"WORKDIR": wd, "MODEL": "offline", "MAX_STEPS": "5", "TRACE_FILE": tracePath,
		"MAX_CONTEXT_TOKENS": "128000", "COMPACT_THRESHOLD": "0.8", "TIMEOUT": "5s", "TEMPERATURE": "0.2",
		"MAX_REPEATED_FAILURES": "3",
	} {
		t.Setenv("HARNESS_"+k, v)
	}
}

func TestCLILongRunningEndToEnd(t *testing.T) {
	requests := make(chan llm.ChatRequest, 8)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req llm.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		requests <- req
		last := req.Messages[len(req.Messages)-1]
		if last.Role == llm.RoleUser && last.Content == "init task" {
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"w1","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"progress.json\",\"content\":\"{\\\"goal\\\":\\\"demo\\\",\\\"status\\\":\\\"in_progress\\\"}\"}"}}]},"finish_reason":"tool_calls"}]}`)
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"total_tokens":10}}`)
	}))
	defer server.Close()

	sessDir, wd := t.TempDir(), t.TempDir()
	setTestCLIEnv(t, server.URL, sessDir, wd, "")

	// 1. 首次 --long-running：无 progress.json，引导模型用 write_file 初始化。
	if code := runCLI(t.Context(), []string{"--long-running", "init task"}); code != 0 {
		t.Fatalf("init exit %d, want 0", code)
	}
	reqInit1, reqInit2 := <-requests, <-requests
	if !strings.Contains(reqInit1.Messages[0].Content, "write_file") || strings.Contains(reqInit2.Messages[1].Content, "<workspace_progress") {
		t.Fatalf("unexpected init requests: %+v", reqInit1.Messages)
	}
	entries, err := os.ReadDir(sessDir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("sessions: %v %v", entries, err)
	}
	id := strings.TrimSuffix(entries[0].Name(), ".json")

	// 2. 续跑 --long-running：快照前置合并到本轮用户输入副本中，且不落盘到 Session。
	if code := runCLI(t.Context(), []string{"--session", id, "--long-running", "next feature"}); code != 0 {
		t.Fatalf("resume exit %d, want 0", code)
	}
	reqResume := <-requests
	lastMsg := reqResume.Messages[len(reqResume.Messages)-1]
	if lastMsg.Role != llm.RoleUser || !strings.Contains(lastMsg.Content, `"goal":"demo"`) || !strings.HasSuffix(lastMsg.Content, "\n\nnext feature") {
		t.Fatalf("snapshot not merged before current user prompt: %+v", reqResume.Messages)
	}
	sessRaw, err := os.ReadFile(filepath.Join(sessDir, id+".json"))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(sessRaw, []byte("<workspace_progress")) || bytes.Contains(sessRaw, []byte("[Long-Running Task Mode]")) {
		t.Fatalf("temporary snapshot or long-running guidance leaked into session file:\n%s", sessRaw)
	}

	// 3. 损坏与过大 progress.json 均提前报错且保留原文件；普通模式忽略损坏文件。
	progressPath := filepath.Join(wd, "progress.json")
	if err := os.WriteFile(progressPath, []byte("{corrupted"), 0o600); err != nil {
		t.Fatal(err)
	}
	if code := runCLI(t.Context(), []string{"--session", id, "--long-running", "continue"}); code != 1 || len(requests) != 0 {
		t.Fatalf("corrupted progress: code=%d reqs=%d", code, len(requests))
	}
	if got, _ := os.ReadFile(progressPath); string(got) != "{corrupted" {
		t.Fatalf("corrupted file modified: %q", got)
	}
	if code := runCLI(t.Context(), []string{"--session", id, "normal turn"}); code != 0 {
		t.Fatalf("normal mode exit %d, want 0", code)
	}
	<-requests

	huge := `{"goal":"` + strings.Repeat("大", 900) + `"}`
	if err := os.WriteFile(progressPath, []byte(huge), 0o600); err != nil {
		t.Fatal(err)
	}
	if code := runCLI(t.Context(), []string{"--session", id, "--long-running", "--max-context-tokens", "1000", "continue"}); code != 1 || len(requests) != 0 {
		t.Fatalf("oversized progress: code=%d reqs=%d", code, len(requests))
	}
}

func TestCLIRepeatedFailureSaveAndManualResume(t *testing.T) {
	turn := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req llm.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		turn++
		switch turn {
		case 1:
			// 包含空 ID、碰撞 ID "call_1_1" 与同批第 3 个待跳过调用：验证规范化 ID、熔断与 Session 保存重载。
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","tool_calls":[
				{"id":"","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"missing.txt\"}"}},
				{"id":"call_1_1","type":"function","function":{"name":"read_file","arguments":"{ \"path\" : \"missing.txt\" }"}},
				{"id":"","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"should_not_exist.txt\",\"content\":\"nope\"}"}}
			]},"finish_reason":"tool_calls"}],"usage":{"total_tokens":15}}`)
		case 2:
			// 手动续跑后计数重置：再失败 1 次（< 2）允许继续完成。
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","tool_calls":[
				{"id":"r1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"missing.txt\"}"}}
			]},"finish_reason":"tool_calls"}],"usage":{"total_tokens":10}}`)
		default:
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"resumed ok"},"finish_reason":"stop"}],"usage":{"total_tokens":8}}`)
		}
	}))
	defer server.Close()

	sessDir, wd := t.TempDir(), t.TempDir()
	tracePath := filepath.Join(t.TempDir(), "rf.jsonl")
	setTestCLIEnv(t, server.URL, sessDir, wd, tracePath)
	t.Setenv("HARNESS_MAX_REPEATED_FAILURES", "5")

	if code := runCLI(t.Context(), []string{"--max-repeated-failures", "2", "read missing"}); code != 1 {
		t.Fatalf("repeated failure exit %d, want 1", code)
	}
	if _, err := os.Stat(filepath.Join(wd, "should_not_exist.txt")); !os.IsNotExist(err) {
		t.Fatal("skipped write_file in same batch was unexpectedly executed")
	}

	entries, err := os.ReadDir(sessDir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("sessions: %v %v", entries, err)
	}
	id := strings.TrimSuffix(entries[0].Name(), ".json")
	store := session.Store{Dir: sessDir}
	s, err := store.Load(id)
	if err != nil {
		t.Fatalf("load session after empty-ID repeated_failure: %v", err)
	}
	if s.Status != loop.StopRepeatedFailure || s.LastError == "" || len(s.History) != 6 ||
		s.History[1].ToolCalls[0].ID != "call_1_2" || s.History[1].ToolCalls[2].ID != "call_1_3" ||
		s.History[4].ToolCallID != "call_1_3" || !strings.Contains(s.History[4].Content, "skipped") ||
		s.History[5].Role != llm.RoleAssistant {
		t.Fatalf("unexpected saved session: %+v", s)
	}

	traceBytes, err := os.ReadFile(tracePath)
	if err != nil {
		t.Fatal(err)
	}
	var sawSkipped, sawStop bool
	for _, line := range bytes.Split(bytes.TrimSpace(traceBytes), []byte("\n")) {
		var ev trace.Event
		if err := json.Unmarshal(line, &ev); err != nil {
			t.Fatal(err)
		}
		if ev.Type == trace.EventToolCall && ev.ToolCall != nil && ev.ToolCall.CallID == "call_1_3" && ev.ToolCall.Skipped {
			sawSkipped = true
		}
		if ev.Type == trace.EventRunEnd && ev.RunEnd != nil && ev.RunEnd.StopReason == "repeated_failure" {
			sawStop = true
		}
	}
	if !sawSkipped || !sawStop {
		t.Fatalf("trace missing skipped=%v or repeated_failure=%v", sawSkipped, sawStop)
	}

	if code := runCLI(t.Context(), []string{"--session", id, "--max-repeated-failures", "2", "try again"}); code != 0 {
		t.Fatalf("manual resume exit %d, want 0", code)
	}
	if s, err = store.Load(id); err != nil || s.Status != loop.StopCompleted || s.TurnCount != 2 || s.LastError != "" {
		t.Fatalf("unexpected resumed session: %+v err=%v", s, err)
	}
}

func TestCLIDreamCrossProjectInjectionIsolationAndCompaction(t *testing.T) {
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
		case strings.Contains(req.Messages[0].Content, "全局长期记忆整理者"):
			answer = "# Global Memory\n- Prefer concise Go code.\n- Always verify with go test."
		case req.MaxTokens > 0 && strings.Contains(req.Messages[0].Content, "将已有摘要与历史合并成一份摘要"):
			answer = "压缩摘要正文"
		case strings.Contains(last, "project1"):
			answer = "recorded project1 preference"
		}
		fmt.Fprintf(w, `{"choices":[{"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`, answer)
	}))
	defer server.Close()

	sessDirA := t.TempDir()
	sessDirB := t.TempDir()
	project1 := t.TempDir()
	project2 := t.TempDir()
	if err := os.WriteFile(filepath.Join(project1, "progress.json"), []byte(`{"goal":"project1-only","status":"in_progress"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	setTestCLIEnv(t, server.URL, sessDirA, project1, "")

	// 1. 冲突参数被拒绝，且不发起请求。
	for _, badArgs := range [][]string{
		{"--dream", "unexpected prompt"},
		{"--dream", "--session", "abc"},
		{"--dream", "--long-running"},
	} {
		if code := runCLI(t.Context(), badArgs); code != 2 || len(requests) != 0 {
			t.Fatalf("args %v: code=%d reqs=%d, want code=2 reqs=0", badArgs, code, len(requests))
		}
	}

	// 2. 在 project1 中执行普通任务：尚无 MEMORY.md，不注入记忆，写入 sessDirA 会话 1。
	if code := runCLI(t.Context(), []string{"--workdir", project1, "project1 task: prefer concise Go"}); code != 0 {
		t.Fatalf("project1 run failed: %d", code)
	}
	req1 := <-requests
	if strings.Contains(req1.Messages[0].Content, "<global_memory>") {
		t.Fatalf("unexpected memory before dream: %q", req1.Messages[0].Content)
	}

	// 3. 手动执行 --dream（无需 prompt、Session ID 或 project workdir）：直接调模型、不带工具、不创建新会话。
	if code := runCLI(t.Context(), []string{"--dream", "--session-dir", sessDirA}); code != 0 {
		t.Fatalf("dream exit %d, want 0", code)
	}
	dreamReq := <-requests
	if len(dreamReq.Tools) != 0 || !strings.Contains(dreamReq.Messages[1].Content, "project1 task") {
		t.Fatalf("unexpected dream request: tools=%d body=%q", len(dreamReq.Tools), dreamReq.Messages[1].Content)
	}
	if _, err := os.Stat(filepath.Join(sessDirA, "MEMORY.md")); err != nil {
		t.Fatalf("MEMORY.md missing after dream: %v", err)
	}
	if _, err := os.Stat(filepath.Join(sessDirA, "dream_state.json")); err != nil {
		t.Fatalf("dream_state.json missing after dream: %v", err)
	}

	// 4. 再次执行 --dream：无增量零请求。
	if code := runCLI(t.Context(), []string{"--dream", "--session-dir", sessDirA}); code != 0 || len(requests) != 0 {
		t.Fatalf("second dream: code=%d reqs=%d, want code=0 reqs=0", code, len(requests))
	}

	// 5. 切换到 project2（同一 sessDirA，不传 --session）：新建会话，跨项目注入 MEMORY.md（作为低权限 user 参考，不进 system），且不读取 project1 的 progress.json。
	p2Turn1 := strings.Repeat("材", 2000) + " project2 task"
	if code := runCLI(t.Context(), []string{"--workdir", project2, "--session-dir", sessDirA, p2Turn1}); code != 0 {
		t.Fatalf("project2 run failed: %d", code)
	}
	req2 := <-requests
	if len(req2.Messages) != 4 || req2.Messages[0].Role != llm.RoleSystem || req2.Messages[0].Content != defaultSystemPrompt {
		t.Fatalf("project2 system prompt must stay pure without untrusted memory: %+v", req2.Messages)
	}
	if req2.Messages[1].Role != llm.RoleUser || !strings.Contains(req2.Messages[1].Content, "<global_memory>") || !strings.Contains(req2.Messages[1].Content, "Prefer concise Go code.") {
		t.Fatalf("global memory not injected as low-privilege user reference after system: %+v", req2.Messages[1])
	}
	if req2.Messages[2].Role != llm.RoleAssistant || req2.Messages[3].Role != llm.RoleUser || strings.Contains(req2.Messages[3].Content, "project1-only") {
		t.Fatalf("unexpected message sequence or project1 progress leaked into project2: %+v", req2.Messages)
	}

	// 验证 sessDirA 恰好有 2 个会话文件，且会话文件内不落盘 MEMORY.md 内容。
	var sessIDs []string
	entries, err := os.ReadDir(sessDirA)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".json") && e.Name() != "dream_state.json" {
			sessIDs = append(sessIDs, strings.TrimSuffix(e.Name(), ".json"))
			raw, err := os.ReadFile(filepath.Join(sessDirA, e.Name()))
			if err != nil {
				t.Fatal(err)
			}
			if bytes.Contains(raw, []byte("<global_memory>")) || bytes.Contains(raw, []byte("Prefer concise Go code.")) {
				t.Fatalf("global memory leaked into session file %s:\n%s", e.Name(), raw)
			}
		}
	}
	if len(sessIDs) != 2 {
		t.Fatalf("expected 2 sessions in sessDirA, got %v", sessIDs)
	}

	// 6. 在带 MEMORY.md 的会话中触发压缩：摘要请求不含 memory，主请求将 memory 置于系统后、摘要前，且不污染 Session。
	storeA := session.Store{Dir: sessDirA}
	var p2ID string
	for _, id := range sessIDs {
		s, err := storeA.Load(id)
		if err != nil {
			t.Fatal(err)
		}
		if s.WorkDir == project2 {
			p2ID = id
		}
	}
	if p2ID == "" {
		t.Fatal("project2 session not found")
	}
	if code := runCLI(t.Context(), []string{"--session", p2ID, "--session-dir", sessDirA, "--workdir", project2, "--max-context-tokens", "4096", "--compact-threshold", "0.5", "continue project2"}); code != 0 {
		t.Fatalf("compaction run with memory failed: %d", code)
	}
	sumReq := <-requests
	mainReq := <-requests
	if strings.Contains(sumReq.Messages[1].Content, "<global_memory>") {
		t.Fatalf("memory leaked into compaction summary request: %q", sumReq.Messages[1].Content)
	}
	if len(mainReq.Messages) < 5 ||
		mainReq.Messages[0].Role != llm.RoleSystem || mainReq.Messages[0].Content != defaultSystemPrompt ||
		mainReq.Messages[1].Role != llm.RoleUser || !strings.Contains(mainReq.Messages[1].Content, "<global_memory>") ||
		mainReq.Messages[2].Role != llm.RoleAssistant ||
		mainReq.Messages[3].Role != llm.RoleUser || !strings.Contains(mainReq.Messages[3].Content, "<conversation_summary>") {
		t.Fatalf("unexpected ordering with memory + compaction: %+v", mainReq.Messages)
	}
	p2Sess, err := storeA.Load(p2ID)
	if err != nil || p2Sess.Compaction == nil || strings.Contains(p2Sess.Compaction.Summary, "<global_memory>") {
		t.Fatalf("compaction state invalid or polluted: %+v err=%v", p2Sess, err)
	}

	// 7. --session-dir 隔离：切换到 sessDirB 时不注入 sessDirA 的 MEMORY.md。
	if code := runCLI(t.Context(), []string{"--workdir", project2, "--session-dir", sessDirB, "isolated run"}); code != 0 {
		t.Fatalf("isolated run failed: %d", code)
	}
	isoReq := <-requests
	for _, m := range isoReq.Messages {
		if strings.Contains(m.Content, "<global_memory>") || strings.Contains(m.Content, "Prefer concise Go code.") {
			t.Fatalf("sessDirA memory leaked into isolated sessDirB: %+v", isoReq.Messages)
		}
	}
}

func captureStdout(t *testing.T, fn func()) string {
	t.Helper()
	orig := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	fn()
	_ = w.Close()
	os.Stdout = orig
	var buf bytes.Buffer
	if _, err := buf.ReadFrom(r); err != nil {
		t.Fatal(err)
	}
	_ = r.Close()
	return buf.String()
}

func TestFormatCacheUsageAndCLICacheOutput(t *testing.T) {
	// 1. 终端展示格式：正常命中率、显式 0 命中、显式 0/0 分母为零、缺失、半对缺失。
	cases := []struct {
		u    llm.Usage
		want string
	}{
		{llm.Usage{PromptCacheHitTokens: 900, PromptCacheMissTokens: 200}, "hit=900 miss=200 (81.8%)"},
		{llm.Usage{PromptCacheHitTokens: 0, PromptCacheMissTokens: 100}, "hit=0 miss=100 (0.0%)"},
		{llm.Usage{PromptCacheHitTokens: 0, PromptCacheMissTokens: 0}, "hit=0 miss=0 (N/A)"},
		{llm.NewUsage(), "hit=N/A miss=N/A (N/A)"},
		{llm.Usage{PromptCacheHitTokens: 64, PromptCacheMissTokens: -1}, "hit=N/A miss=N/A (N/A)"},
	}
	for _, tc := range cases {
		if got := formatCacheUsage(tc.u); got != tc.want {
			t.Fatalf("formatCacheUsage(%+v) = %q, want %q", tc.u, got, tc.want)
		}
	}

	// 2. 端到端 CLI：2 步工具调用（0% + 90% => 累计 900/1100 = 81.8%）+ Trace + Session + Dream（缺失缓存 => N/A）。
	step := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req llm.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		if strings.Contains(req.Messages[0].Content, "全局长期记忆整理者") {
			// Dream 响应缺失缓存字段，验证终端展示 N/A。
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"# Memory\n- concise"},"finish_reason":"stop"}],"usage":{"prompt_tokens":40,"completion_tokens":10,"total_tokens":50}}`)
			return
		}
		step++
		if step == 1 {
			fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"note.txt\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":100}}`)
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"all good"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000,"completion_tokens":20,"total_tokens":1020,"prompt_cache_hit_tokens":900,"prompt_cache_miss_tokens":100}}`)
	}))
	defer server.Close()

	sessDir, wd := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(wd, "note.txt"), []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	tracePath := filepath.Join(t.TempDir(), "cache.jsonl")
	setTestCLIEnv(t, server.URL, sessDir, wd, tracePath)

	var exitCode int
	runOut := captureStdout(t, func() {
		exitCode = runCLI(t.Context(), []string{"read note.txt"})
	})
	if exitCode != 0 {
		t.Fatalf("runCLI exit=%d, want 0", exitCode)
	}
	if !strings.Contains(runOut, "tokens: prompt=1100 completion=30 total=1130 | cache: hit=900 miss=200 (81.8%)") {
		t.Fatalf("unexpected CLI summary output:\n%s", runOut)
	}

	// 验证 Trace JSONL 只落盘原始计数。
	traceBytes, err := os.ReadFile(tracePath)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(traceBytes, []byte("hit_rate")) {
		t.Fatalf("trace must not persist percentage fields:\n%s", traceBytes)
	}
	var llmUsages []llm.Usage
	var runEndUsage llm.Usage
	for _, line := range bytes.Split(bytes.TrimSpace(traceBytes), []byte("\n")) {
		var ev trace.Event
		if err := json.Unmarshal(line, &ev); err != nil {
			t.Fatal(err)
		}
		if ev.Type == trace.EventLLMCall && ev.LLMCall != nil {
			llmUsages = append(llmUsages, ev.LLMCall.Usage)
		}
		if ev.Type == trace.EventRunEnd && ev.RunEnd != nil {
			runEndUsage = ev.RunEnd.TotalUsage
		}
	}
	if len(llmUsages) != 2 || llmUsages[0].PromptCacheHitTokens != 0 || llmUsages[0].PromptCacheMissTokens != 100 ||
		llmUsages[1].PromptCacheHitTokens != 900 || llmUsages[1].PromptCacheMissTokens != 100 ||
		runEndUsage.PromptCacheHitTokens != 900 || runEndUsage.PromptCacheMissTokens != 200 {
		t.Fatalf("unexpected trace usages: llm=%+v end=%+v", llmUsages, runEndUsage)
	}

	// 验证 Session turns 原始计数。
	entries, err := os.ReadDir(sessDir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("sessions: %v %v", entries, err)
	}
	sessID := strings.TrimSuffix(entries[0].Name(), ".json")
	s, err := (session.Store{Dir: sessDir}).Load(sessID)
	if err != nil {
		t.Fatal(err)
	}
	if s.Turns[0].Usage != runEndUsage {
		t.Fatalf("session turn usage = %+v, want %+v", s.Turns[0].Usage, runEndUsage)
	}

	// 验证 --dream 缺失缓存字段时展示 hit=N/A miss=N/A (N/A)。
	dreamOut := captureStdout(t, func() {
		exitCode = runCLI(t.Context(), []string{"--dream", "--session-dir", sessDir})
	})
	if exitCode != 0 {
		t.Fatalf("dream exit=%d, want 0", exitCode)
	}
	if !strings.Contains(dreamOut, "tokens: prompt=40 completion=10 total=50 | cache: hit=N/A miss=N/A (N/A)") {
		t.Fatalf("unexpected dream output:\n%s", dreamOut)
	}
}
