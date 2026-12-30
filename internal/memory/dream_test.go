package memory

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/0x6c6868/my-harness/internal/ctxmgr"
	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/loop"
	"github.com/0x6c6868/my-harness/internal/session"
)

type mockDreamClient struct {
	fn       func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error)
	requests []llm.ChatRequest
}

func (m *mockDreamClient) Chat(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
	m.requests = append(m.requests, req)
	return m.fn(ctx, req)
}

func saveSyntheticSession(t *testing.T, dir, id string, created time.Time, turns [][]llm.Message, comp *ctxmgr.CompactionState) *session.Session {
	t.Helper()
	store := session.Store{Dir: dir}
	s := &session.Session{
		Version:      1,
		ID:           id,
		Title:        id,
		CreatedAt:    created,
		Model:        "offline",
		WorkDir:      dir,
		SystemPrompt: "base system",
		Tools:        []string{"read_file"},
	}
	var history []llm.Message
	for i, turn := range turns {
		history = append(history, turn...)
		res := loop.AgentResult{
			RunResult: loop.RunResult{StopReason: loop.StopCompleted, Steps: 1},
			History:   append([]llm.Message(nil), history...),
			RunID:     fmt.Sprintf("run_%s_%d", id, i+1),
		}
		if comp != nil && i == len(turns)-1 {
			res.Compaction = *comp
		}
		ok, err := store.SaveTurn(s, res, nil)
		if !ok || err != nil {
			t.Fatalf("SaveTurn(%s, %d): ok=%v err=%v", id, i+1, ok, err)
		}
	}
	return s
}

func TestStoreLoadSaveAndCap(t *testing.T) {
	dir := t.TempDir()
	store := Store{Dir: dir, MaxTokens: 50}

	// 不存在时返回空且不报错。
	got, truncated, err := store.Load()
	if err != nil || got != "" || truncated {
		t.Fatalf("missing memory: got=%q truncated=%v err=%v", got, truncated, err)
	}

	// 空内容与超限内容被拒绝，且不创建文件。
	if err := store.Save("   \n\t  "); !errors.Is(err, ErrMemoryEmpty) {
		t.Fatalf("empty save: got %v", err)
	}
	if err := store.Save(strings.Repeat("超", 60)); !errors.Is(err, ErrMemoryTooLarge) {
		t.Fatalf("oversized save: got %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, MemoryFileName)); !os.IsNotExist(err) {
		t.Fatalf("unexpected memory file created: %v", err)
	}

	// 正常保存并读取。
	if err := store.Save("# Global Memory\n- Prefer concise Go code."); err != nil {
		t.Fatalf("valid save failed: %v", err)
	}
	got, truncated, err = store.Load()
	if err != nil || truncated || !strings.Contains(got, "Prefer concise Go code.") {
		t.Fatalf("load after save: got=%q truncated=%v err=%v", got, truncated, err)
	}

	// 手工写入超长 MEMORY.md 时，Load 按上限截断。
	huge := "# Memory\n" + strings.Repeat("长", 120)
	if err := os.WriteFile(filepath.Join(dir, MemoryFileName), []byte(huge), 0o600); err != nil {
		t.Fatal(err)
	}
	got, truncated, err = store.Load()
	if err != nil || !truncated || ctxmgr.EstimateTextTokens(got) > 50 {
		t.Fatalf("capped load: len=%d tokens=%d truncated=%v err=%v", len(got), ctxmgr.EstimateTextTokens(got), truncated, err)
	}

	// 路径隔离规则：自定义目录原样返回，默认 ~/.my-harness/sessions 对齐 ~/.my-harness。
	if gotDir := DirForSessionDir(dir); gotDir != dir {
		t.Fatalf("custom session dir: got %q, want %q", gotDir, dir)
	}
	if home, err := os.UserHomeDir(); err == nil {
		wantGlobal := filepath.Join(home, ".my-harness")
		defaultSess := filepath.Join(wantGlobal, "sessions")
		if gotDir := DirForSessionDir(defaultSess); gotDir != wantGlobal {
			t.Fatalf("default session dir: got %q, want %q", gotDir, wantGlobal)
		}
	}
}

func TestDreamNoIncrementalZeroRequests(t *testing.T) {
	missingDir := filepath.Join(t.TempDir(), "does-not-exist")
	client := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			t.Fatal("unexpected LLM call when no sessions exist")
			return llm.ChatResponse{}, nil
		},
	}
	res, err := Dream(context.Background(), client, DreamOptions{
		SessionDir: missingDir,
		Model:      "offline",
	})
	if err != nil || res.Batches != 0 || len(client.requests) != 0 {
		t.Fatalf("missing dir dream: res=%+v reqs=%d err=%v", res, len(client.requests), err)
	}
	if _, err := os.Stat(filepath.Join(missingDir, MemoryFileName)); !os.IsNotExist(err) {
		t.Fatalf("MEMORY.md should not be created when no incremental data exists")
	}
	if _, err := os.Stat(filepath.Join(missingDir, DreamStateFileName)); !os.IsNotExist(err) {
		t.Fatalf("dream_state.json should not be created when no incremental data exists")
	}
}

func TestDreamIncrementalCompactionAndToolPairing(t *testing.T) {
	dir := t.TempDir()
	now := time.Now().UTC().Add(-time.Hour)
	comp := ctxmgr.CompactionState{Summary: "older summary", CompactedCount: 2}
	s := saveSyntheticSession(t, dir, "sess_compacted", now, [][]llm.Message{
		{
			{Role: llm.RoleUser, Content: "Please address me as Huihui and keep Go code minimal."},
			{Role: llm.RoleAssistant, Content: "Understood."},
		},
		{
			{Role: llm.RoleUser, Content: "Check README and remember to run go test."},
			{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "read_file", Arguments: `{"path":"README.md"}`}}}},
			{Role: llm.RoleTool, ToolCallID: "c1", Name: "read_file", Content: "README content"},
			{Role: llm.RoleAssistant, Content: "Checked README."},
		},
	}, &comp)

	client := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			if len(req.Tools) != 0 {
				t.Fatalf("dream must not pass tools: %+v", req.Tools)
			}
			userText := req.Messages[1].Content
			if strings.Contains(userText, "Turn 3") {
				return llm.ChatResponse{
					Message:      llm.Message{Role: llm.RoleAssistant, Content: "# Global Memory\n- Address user as Huihui.\n- Always run go vet before finishing."},
					FinishReason: "stop",
					Usage:        llm.Usage{PromptTokens: 20, CompletionTokens: 10, TotalTokens: 30},
				}, nil
			}
			return llm.ChatResponse{
				Message:      llm.Message{Role: llm.RoleAssistant, Content: "# Global Memory\n- Address user as Huihui."},
				FinishReason: "stop",
				Usage:        llm.Usage{PromptTokens: 30, CompletionTokens: 10, TotalTokens: 40},
			}, nil
		},
	}

	// 1. 首次 dream：即使存在 Compaction，仍能从完整 History 提取 Turn 1 和 Turn 2（含工具配对）。
	res, err := Dream(context.Background(), client, DreamOptions{
		SessionDir: dir,
		Model:      "offline",
	})
	if err != nil {
		t.Fatalf("first dream failed: %v", err)
	}
	if res.Batches != 1 || res.ProcessedTurns != 2 || len(client.requests) != 1 {
		t.Fatalf("unexpected first dream result: %+v reqs=%d", res, len(client.requests))
	}
	req1 := client.requests[0].Messages[1].Content
	if !strings.Contains(req1, "Turn 1") || !strings.Contains(req1, "Turn 2") ||
		!strings.Contains(req1, "[tool_call c1 read_file]") || !strings.Contains(req1, "[tool_result c1 read_file]") {
		t.Fatalf("first dream missed compacted turn or tool pairing:\n%s", req1)
	}

	// 2. 无新增轮次：零请求。
	res2, err := Dream(context.Background(), client, DreamOptions{
		SessionDir: dir,
		Model:      "offline",
	})
	if err != nil || res2.Batches != 0 || len(client.requests) != 1 {
		t.Fatalf("second dream should make zero requests: res=%+v reqs=%d err=%v", res2, len(client.requests), err)
	}

	// 3. 同一会话追加第 3 轮：仅增量发送 Turn 3 + 上一版完整 MEMORY.md。
	store := session.Store{Dir: dir}
	nextHistory := append(append([]llm.Message(nil), s.History...),
		llm.Message{Role: llm.RoleUser, Content: "Always run go vet before finishing."},
		llm.Message{Role: llm.RoleAssistant, Content: "Noted."},
	)
	if ok, err := store.SaveTurn(s, loop.AgentResult{
		RunResult:  loop.RunResult{StopReason: loop.StopCompleted, Steps: 1},
		History:    nextHistory,
		Compaction: comp,
		RunID:      "run_3",
	}, nil); !ok || err != nil {
		t.Fatalf("append turn 3 failed: ok=%v err=%v", ok, err)
	}

	res3, err := Dream(context.Background(), client, DreamOptions{
		SessionDir: dir,
		Model:      "offline",
	})
	if err != nil || res3.Batches != 1 || res3.ProcessedTurns != 1 || len(client.requests) != 2 {
		t.Fatalf("third dream failed: res=%+v reqs=%d err=%v", res3, len(client.requests), err)
	}
	req2 := client.requests[1].Messages[1].Content
	if !strings.Contains(req2, "Address user as Huihui.") || !strings.Contains(req2, "Turn 3") ||
		strings.Contains(req2, "Turn 1") || strings.Contains(req2, "Turn 2") {
		t.Fatalf("incremental dream sent wrong content:\n%s", req2)
	}
	memStore := Store{Dir: dir}
	state, err := memStore.LoadState()
	if err != nil || state.Sessions["sess_compacted"] != 3 {
		t.Fatalf("unexpected dream state: %+v err=%v", state, err)
	}
}

func TestDreamDynamicBatchingRollingAndOversizedTurn(t *testing.T) {
	dir := t.TempDir()
	baseTime := time.Now().UTC().Add(-2 * time.Hour)

	// 会话有 3 轮：Turn 1 正常，Turn 2 在 1200 预算下超限，Turn 3 正常。
	// 验证：Batch 1 正常提交，遇到超限单轮时明确报错提示增大预算、不标已处理且保留 Batch 1 进度；
	// 增大预算后重跑可从 Turn 2 续跑完成并滚动合并。
	saveSyntheticSession(t, dir, "sess_long", baseTime, [][]llm.Message{
		{
			{Role: llm.RoleUser, Content: "T1:" + strings.Repeat("甲", 180)},
			{Role: llm.RoleAssistant, Content: "A1 ok"},
		},
		{
			{Role: llm.RoleUser, Content: "T2_HEAD:" + strings.Repeat("乙", 900) + ":T2_TAIL"},
			{Role: llm.RoleAssistant, Content: "A2 ok"},
		},
		{
			{Role: llm.RoleUser, Content: "T3:" + strings.Repeat("丙", 180)},
			{Role: llm.RoleAssistant, Content: "A3 ok"},
		},
	}, nil)

	batchNum := 0
	client := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			batchNum++
			return llm.ChatResponse{
				Message:      llm.Message{Role: llm.RoleAssistant, Content: fmt.Sprintf("# Memory v%d\n- batch %d done", batchNum, batchNum)},
				FinishReason: "stop",
			}, nil
		},
	}

	res, err := Dream(context.Background(), client, DreamOptions{
		SessionDir:       dir,
		Model:            "offline",
		MaxContextTokens: 1200,
		MaxMemoryTokens:  300,
	})
	if !errors.Is(err, ErrTurnTooLarge) || !strings.Contains(err.Error(), "--max-context-tokens") {
		t.Fatalf("expected ErrTurnTooLarge advising budget increase, got err=%v", err)
	}
	if res.Batches != 1 || res.ProcessedTurns != 1 || len(client.requests) != 1 {
		t.Fatalf("expected batch 1 committed before oversized turn error, got res=%+v reqs=%d", res, len(client.requests))
	}
	memStore := Store{Dir: dir, MaxTokens: 300}
	mem, _, err := memStore.Load()
	if err != nil || !strings.Contains(mem, "# Memory v1") {
		t.Fatalf("batch 1 memory should be preserved: %q err=%v", mem, err)
	}
	state, err := memStore.LoadState()
	if err != nil || state.Sessions["sess_long"] != 1 {
		t.Fatalf("oversized Turn 2 must not be marked processed, got %+v err=%v", state, err)
	}

	// 增大预算后重跑：跳过已完成的 Turn 1，按预算分 2 批滚动处理 Turn 2 和 Turn 3，并携带 Memory v1 滚动更新。
	res2, err := Dream(context.Background(), client, DreamOptions{
		SessionDir:       dir,
		Model:            "offline",
		MaxContextTokens: 1750,
		MaxMemoryTokens:  300,
	})
	if err != nil {
		t.Fatalf("resume after budget increase failed: %v", err)
	}
	if res2.Batches != 2 || res2.ProcessedTurns != 2 {
		t.Fatalf("expected 2 batches for remaining 2 turns, got %+v", res2)
	}
	req2 := client.requests[1].Messages[1].Content
	if strings.Contains(req2, "| Turn 1") || !strings.Contains(req2, "# Memory v1") ||
		!strings.Contains(req2, "T2_HEAD:") || !strings.Contains(req2, ":T2_TAIL") {
		t.Fatalf("resumed batch 2 should carry Memory v1 and full Turn 2:\n%s", req2)
	}
	if !strings.Contains(client.requests[2].Messages[1].Content, "# Memory v2") ||
		!strings.Contains(client.requests[2].Messages[1].Content, "| Turn 3") {
		t.Fatalf("batch 3 should carry Memory v2 and Turn 3:\n%s", client.requests[2].Messages[1].Content)
	}
	mem, _, err = memStore.Load()
	if err != nil || !strings.Contains(mem, "# Memory v3") {
		t.Fatalf("final memory mismatch: %q err=%v", mem, err)
	}
	state, err = memStore.LoadState()
	if err != nil || state.Sessions["sess_long"] != 3 {
		t.Fatalf("final state mismatch: %+v err=%v", state, err)
	}
}

func TestDreamRejectsOversizedExistingMemoryWhenIncrementalExists(t *testing.T) {
	dir := t.TempDir()
	saveSyntheticSession(t, dir, "sess_inc", time.Now().UTC(), [][]llm.Message{
		{
			{Role: llm.RoleUser, Content: "New incremental turn."},
			{Role: llm.RoleAssistant, Content: "Done."},
		},
	}, nil)

	oversized := "# Bloated Memory\n" + strings.Repeat("旧", 120)
	memPath := filepath.Join(dir, MemoryFileName)
	if err := os.WriteFile(memPath, []byte(oversized), 0o600); err != nil {
		t.Fatal(err)
	}

	// 正常消费路径仍可安全截断读取。
	memStore := Store{Dir: dir, MaxTokens: 60}
	loaded, truncated, err := memStore.Load()
	if err != nil || !truncated || ctxmgr.EstimateTextTokens(loaded) > 60 {
		t.Fatalf("normal Load should still truncate oversized memory: truncated=%v tokens=%d err=%v",
			truncated, ctxmgr.EstimateTextTokens(loaded), err)
	}

	// Dream 遇到旧 MEMORY.md 超限且有增量时必须报错、零请求、不覆盖旧文件且不推进状态。
	client := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			t.Fatal("should not call model when existing MEMORY.md exceeds limit")
			return llm.ChatResponse{}, nil
		},
	}
	if _, err := Dream(context.Background(), client, DreamOptions{
		SessionDir:      dir,
		Model:           "offline",
		MaxMemoryTokens: 60,
	}); !errors.Is(err, ErrMemoryTooLarge) {
		t.Fatalf("expected ErrMemoryTooLarge, got %v", err)
	}
	if len(client.requests) != 0 {
		t.Fatalf("expected 0 requests, got %d", len(client.requests))
	}
	if raw, err := os.ReadFile(memPath); err != nil || string(raw) != oversized {
		t.Fatalf("existing oversized MEMORY.md was modified: err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, DreamStateFileName)); !os.IsNotExist(err) {
		t.Fatalf("dream_state.json should not be created or advanced on oversized existing memory")
	}
}

func TestDreamFailureRecoveryAndValidation(t *testing.T) {
	dir := t.TempDir()
	baseTime := time.Now().UTC().Add(-time.Hour)
	saveSyntheticSession(t, dir, "sess_recover", baseTime, [][]llm.Message{
		{
			{Role: llm.RoleUser, Content: "R1:" + strings.Repeat("一", 400)},
			{Role: llm.RoleAssistant, Content: "ok1"},
		},
		{
			{Role: llm.RoleUser, Content: "R2:" + strings.Repeat("二", 400)},
			{Role: llm.RoleAssistant, Content: "ok2"},
		},
	}, nil)

	// 第 1 批成功，第 2 批依次触发：模型报错、空输出、超上限、length 截断，均不应覆盖第 1 批记忆或推进第 2 轮进度。
	failCases := []struct {
		name string
		resp llm.ChatResponse
		err  error
	}{
		{"model_error", llm.ChatResponse{}, errors.New("upstream 503")},
		{"empty_output", llm.ChatResponse{Message: llm.Message{Role: llm.RoleAssistant, Content: "  "}, FinishReason: "stop"}, nil},
		{"over_limit", llm.ChatResponse{Message: llm.Message{Role: llm.RoleAssistant, Content: strings.Repeat("超", 120)}, FinishReason: "stop"}, nil},
		{"truncated_length", llm.ChatResponse{Message: llm.Message{Role: llm.RoleAssistant, Content: "# partial"}, FinishReason: "length"}, nil},
	}

	firstDone := false
	for _, tc := range failCases {
		client := &mockDreamClient{
			fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
				if !firstDone {
					firstDone = true
					return llm.ChatResponse{
						Message:      llm.Message{Role: llm.RoleAssistant, Content: "# Memory Batch 1\n- Turn 1 lesson"},
						FinishReason: "stop",
					}, nil
				}
				return tc.resp, tc.err
			},
		}
		_, err := Dream(context.Background(), client, DreamOptions{
			SessionDir:       dir,
			Model:            "offline",
			MaxContextTokens: 1200,
			MaxMemoryTokens:  80,
		})
		if err == nil {
			t.Fatalf("%s: expected error, got nil", tc.name)
		}
		memStore := Store{Dir: dir, MaxTokens: 80}
		mem, _, loadErr := memStore.Load()
		if loadErr != nil || !strings.Contains(mem, "Turn 1 lesson") {
			t.Fatalf("%s: batch 1 memory lost: %q err=%v", tc.name, mem, loadErr)
		}
		st, stErr := memStore.LoadState()
		if stErr != nil || st.Sessions["sess_recover"] != 1 {
			t.Fatalf("%s: processed turns must remain 1, got %+v err=%v", tc.name, st, stErr)
		}
	}

	// 恢复后再次运行：跳过 Turn 1，仅处理 Turn 2 并更新为 2。
	resumeClient := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			if strings.Contains(req.Messages[1].Content, "| Turn 1") || strings.Contains(req.Messages[1].Content, "R1:") {
				t.Fatalf("resumed dream reprocessed Turn 1:\n%s", req.Messages[1].Content)
			}
			if !strings.Contains(req.Messages[1].Content, "Turn 1 lesson") || !strings.Contains(req.Messages[1].Content, "| Turn 2") {
				t.Fatalf("resumed dream missing batch 1 memory or Turn 2:\n%s", req.Messages[1].Content)
			}
			return llm.ChatResponse{
				Message:      llm.Message{Role: llm.RoleAssistant, Content: "# Memory Batch 2\n- Turn 1 lesson\n- Turn 2 lesson"},
				FinishReason: "stop",
			}, nil
		},
	}
	res, err := Dream(context.Background(), resumeClient, DreamOptions{
		SessionDir:       dir,
		Model:            "offline",
		MaxContextTokens: 1200,
		MaxMemoryTokens:  80,
	})
	if err != nil || res.Batches != 1 || res.ProcessedTurns != 1 {
		t.Fatalf("resume dream failed: res=%+v err=%v", res, err)
	}
	state, err := (Store{Dir: dir}).LoadState()
	if err != nil || state.Sessions["sess_recover"] != 2 {
		t.Fatalf("resumed state mismatch: %+v err=%v", state, err)
	}
}

func TestDreamSkipsCorruptedSessionsAndPreservesBadState(t *testing.T) {
	dir := t.TempDir()
	saveSyntheticSession(t, dir, "sess_good", time.Now().UTC(), [][]llm.Message{
		{
			{Role: llm.RoleUser, Content: "Good session preference."},
			{Role: llm.RoleAssistant, Content: "Got it."},
		},
	}, nil)
	if err := os.WriteFile(filepath.Join(dir, "bad_json.json"), []byte("{broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "bad_schema.json"), []byte(`{"version":99,"id":"bad_schema"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(dir, "nested_dir"), 0o700); err != nil {
		t.Fatal(err)
	}

	var warns bytes.Buffer
	client := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			return llm.ChatResponse{
				Message:      llm.Message{Role: llm.RoleAssistant, Content: "# Memory\n- Good preference"},
				FinishReason: "stop",
			}, nil
		},
	}
	res, err := Dream(context.Background(), client, DreamOptions{
		SessionDir: dir,
		Model:      "offline",
		WarnWriter: &warns,
	})
	if err != nil {
		t.Fatalf("dream should skip bad sessions and succeed: %v", err)
	}
	if res.Batches != 1 || res.ProcessedTurns != 1 ||
		!strings.Contains(warns.String(), "bad_json.json") || !strings.Contains(warns.String(), "bad_schema.json") {
		t.Fatalf("unexpected skip result: %+v warns=%q", res, warns.String())
	}

	// 损坏、负数或旧对象格式的 dream_state.json 均应报错且保留原文件，不静默重置、不发起模型请求。
	zeroClient := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			t.Fatal("should not call model on invalid dream_state.json")
			return llm.ChatResponse{}, nil
		},
	}
	for _, rawState := range []string{
		"{corrupted",
		`{"version":1,"sessions":{"s1":-1}}`,
		`{"version":1,"sessions":{"s1":{"processed_turns":1}}}`,
		`{"version":2,"sessions":{"s1":1}}`,
	} {
		badStateDir := t.TempDir()
		statePath := filepath.Join(badStateDir, DreamStateFileName)
		if err := os.WriteFile(statePath, []byte(rawState), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := Dream(context.Background(), zeroClient, DreamOptions{SessionDir: badStateDir, Model: "offline"}); !errors.Is(err, ErrStateInvalid) {
			t.Fatalf("state %q: expected ErrStateInvalid, got %v", rawState, err)
		}
		if raw, _ := os.ReadFile(statePath); string(raw) != rawState {
			t.Fatalf("invalid state file modified: got %q, want %q", raw, rawState)
		}
	}
}

func TestDreamBudget128kBoundaryAndRollingShrink(t *testing.T) {
	// 1. 默认 128k 窗口不再固定浪费 1/4（~32k）：约 100k tokens 的增量应能单批容纳。
	dir128k := t.TempDir()
	saveSyntheticSession(t, dir128k, "sess_128k", time.Now().UTC(), [][]llm.Message{
		{
			{Role: llm.RoleUser, Content: strings.Repeat("大", 100000)},
			{Role: llm.RoleAssistant, Content: "ok"},
		},
	}, nil)
	client128k := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			if total := ctxmgr.EstimateTokens(req) + req.MaxTokens; total > 128000 {
				t.Errorf("128k request+output overflowed window: %d > 128000", total)
			}
			return llm.ChatResponse{
				Message:      llm.Message{Role: llm.RoleAssistant, Content: "# Memory\n- 128k ok"},
				FinishReason: "stop",
			}, nil
		},
	}
	res128k, err := Dream(context.Background(), client128k, DreamOptions{
		SessionDir: dir128k,
		Model:      "offline",
	})
	if err != nil || res128k.Batches != 1 || res128k.ProcessedTurns != 1 {
		t.Fatalf("128k default window should fit ~100k tokens in 1 batch: res=%+v err=%v", res128k, err)
	}

	// 2. 极小窗口边界：扣除 maxOutputTokens、安全余量与固定开销后预算 <= 0，提前报错且零请求。
	zeroClient := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			t.Fatal("should not call model when window is too small")
			return llm.ChatResponse{}, nil
		},
	}
	if _, err := Dream(context.Background(), zeroClient, DreamOptions{
		SessionDir:       dir128k,
		Model:            "offline",
		MaxContextTokens: 400,
		MaxMemoryTokens:  200,
	}); err != nil {
		// dir128k 已处理完，零增量不触发窗口检查；新建未处理会话验证极小窗口报错。
		t.Fatalf("already processed dir should return nil, got %v", err)
	}
	tinyDir := t.TempDir()
	saveSyntheticSession(t, tinyDir, "sess_tiny", time.Now().UTC(), [][]llm.Message{
		{{Role: llm.RoleUser, Content: "hi"}, {Role: llm.RoleAssistant, Content: "ok"}},
	}, nil)
	if _, err := Dream(context.Background(), zeroClient, DreamOptions{
		SessionDir:       tinyDir,
		Model:            "offline",
		MaxContextTokens: 400,
		MaxMemoryTokens:  200,
	}); err == nil || !strings.Contains(err.Error(), "--max-context-tokens") {
		t.Fatalf("expected small window error, got %v", err)
	}

	// 3. 滚动预算重算：Batch 1 写大 MEMORY.md 后，Batch 2 可用预算动态缩减，
	// 剩余两轮被迫拆成 Batch 2 与 Batch 3，且每批 EstimateTokens(req)+MaxTokens 均不超窗。
	rollDir := t.TempDir()
	saveSyntheticSession(t, rollDir, "sess_roll", time.Now().UTC(), [][]llm.Message{
		{{Role: llm.RoleUser, Content: "T1:" + strings.Repeat("甲", 380)}, {Role: llm.RoleAssistant, Content: "ok1"}},
		{{Role: llm.RoleUser, Content: "T2:" + strings.Repeat("乙", 220)}, {Role: llm.RoleAssistant, Content: "ok2"}},
		{{Role: llm.RoleUser, Content: "T3:" + strings.Repeat("丙", 220)}, {Role: llm.RoleAssistant, Content: "ok3"}},
	}, nil)
	const rollWindow = 1300
	rollCall := 0
	rollClient := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			rollCall++
			if total := ctxmgr.EstimateTokens(req) + req.MaxTokens; total > rollWindow {
				t.Errorf("batch %d overflowed small window: %d > %d", rollCall, total, rollWindow)
			}
			// Batch 1 返回较长（但合法 <= 300 tokens）的 MEMORY.md，压缩后续批次预算。
			if rollCall == 1 {
				return llm.ChatResponse{
					Message:      llm.Message{Role: llm.RoleAssistant, Content: "# Memory\n" + strings.Repeat("记", 240)},
					FinishReason: "stop",
				}, nil
			}
			return llm.ChatResponse{
				Message:      llm.Message{Role: llm.RoleAssistant, Content: fmt.Sprintf("# Memory v%d\n%s", rollCall, strings.Repeat("记", 240))},
				FinishReason: "stop",
			}, nil
		},
	}
	resRoll, err := Dream(context.Background(), rollClient, DreamOptions{
		SessionDir:       rollDir,
		Model:            "offline",
		MaxContextTokens: rollWindow,
		MaxMemoryTokens:  300,
	})
	if err != nil {
		t.Fatalf("rolling budget dream failed: %v", err)
	}
	if resRoll.Batches != 3 || resRoll.ProcessedTurns != 3 {
		t.Fatalf("expected dynamic rolling shrink to produce 3 batches, got %+v", resRoll)
	}
}

func TestDreamCacheUsageAggregation(t *testing.T) {
	// 1. 多批次混合：Batch 1 有效命中，Batch 2 缺失缓存，Batch 3 显式 0 命中。
	dir := t.TempDir()
	saveSyntheticSession(t, dir, "sess_cache", time.Now().UTC(), [][]llm.Message{
		{{Role: llm.RoleUser, Content: "T1:" + strings.Repeat("甲", 260)}, {Role: llm.RoleAssistant, Content: "ok1"}},
		{{Role: llm.RoleUser, Content: "T2:" + strings.Repeat("乙", 260)}, {Role: llm.RoleAssistant, Content: "ok2"}},
		{{Role: llm.RoleUser, Content: "T3:" + strings.Repeat("丙", 260)}, {Role: llm.RoleAssistant, Content: "ok3"}},
	}, nil)

	usages := []llm.Usage{
		{PromptTokens: 100, CompletionTokens: 10, TotalTokens: 110, PromptCacheHitTokens: 64, PromptCacheMissTokens: 36},
		{PromptTokens: 120, CompletionTokens: 12, TotalTokens: 132, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1},
		{PromptTokens: 80, CompletionTokens: 8, TotalTokens: 88, PromptCacheHitTokens: 0, PromptCacheMissTokens: 80},
	}
	idx := 0
	client := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			u := usages[idx]
			idx++
			return llm.ChatResponse{
				Message:      llm.Message{Role: llm.RoleAssistant, Content: fmt.Sprintf("# Memory v%d\n- ok", idx)},
				FinishReason: "stop",
				Usage:        u,
			}, nil
		},
	}
	res, err := Dream(context.Background(), client, DreamOptions{
		SessionDir:       dir,
		Model:            "offline",
		MaxContextTokens: 1200,
		MaxMemoryTokens:  300,
	})
	if err != nil {
		t.Fatalf("Dream failed: %v", err)
	}
	want := llm.Usage{PromptTokens: 300, CompletionTokens: 30, TotalTokens: 330, PromptCacheHitTokens: 64, PromptCacheMissTokens: 116}
	if res.Batches != 3 || res.Usage != want {
		t.Fatalf("res = %+v, want batches=3 usage=%+v", res, want)
	}

	// 2. 全缺失批次保持不可用 (-1, -1)。
	dir2 := t.TempDir()
	saveSyntheticSession(t, dir2, "sess_missing", time.Now().UTC(), [][]llm.Message{
		{{Role: llm.RoleUser, Content: "hello"}, {Role: llm.RoleAssistant, Content: "world"}},
	}, nil)
	missingClient := &mockDreamClient{
		fn: func(ctx context.Context, req llm.ChatRequest) (llm.ChatResponse, error) {
			return llm.ChatResponse{
				Message:      llm.Message{Role: llm.RoleAssistant, Content: "# Memory\n- ok"},
				FinishReason: "stop",
				Usage:        llm.Usage{PromptTokens: 40, CompletionTokens: 10, TotalTokens: 50, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1},
			}, nil
		},
	}
	res2, err := Dream(context.Background(), missingClient, DreamOptions{SessionDir: dir2, Model: "offline"})
	if err != nil {
		t.Fatalf("Dream all-missing failed: %v", err)
	}
	wantMissing := llm.Usage{PromptTokens: 40, CompletionTokens: 10, TotalTokens: 50, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1}
	if res2.Usage != wantMissing || res2.Usage.HasCacheUsage() {
		t.Fatalf("all-missing dream usage = %+v, want %+v", res2.Usage, wantMissing)
	}
}
