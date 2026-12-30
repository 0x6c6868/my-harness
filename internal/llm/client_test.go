package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestOpenAIClientChatTextResponse(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer sk-test-key" {
			t.Errorf("unexpected auth header: %q", got)
		}

		var gotReq ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&gotReq); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		if gotReq.Model != "deepseek-chat" || len(gotReq.Messages) != 1 {
			t.Errorf("unexpected request body: %+v", gotReq)
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices": [{
				"message": {"role": "assistant", "content": "Hello from harness!"},
				"finish_reason": "stop"
			}],
			"usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
		}`))
	}))
	defer srv.Close()

	client, err := NewOpenAIClient(srv.URL, "sk-test-key", srv.Client())
	if err != nil {
		t.Fatal(err)
	}

	resp, err := client.Chat(context.Background(), ChatRequest{
		Model:    "deepseek-chat",
		Messages: []Message{{Role: RoleUser, Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if resp.Message.Role != RoleAssistant || resp.Message.Content != "Hello from harness!" {
		t.Fatalf("unexpected message: %+v", resp.Message)
	}
	if resp.FinishReason != "stop" {
		t.Fatalf("FinishReason = %q, want stop", resp.FinishReason)
	}
	if resp.Usage.TotalTokens != 17 {
		t.Fatalf("TotalTokens = %d, want 17", resp.Usage.TotalTokens)
	}
}

func TestOpenAIClientChatToolCallsResponse(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var gotReq ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&gotReq); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		if len(gotReq.Tools) != 1 || gotReq.Tools[0].Function.Name != "get_weather" {
			t.Errorf("expected tool spec get_weather, got %+v", gotReq.Tools)
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices": [{
				"message": {
					"role": "assistant",
					"content": "",
					"tool_calls": [{
						"id": "call_abc123",
						"type": "function",
						"function": {
							"name": "get_weather",
							"arguments": "{\"city\":\"Shanghai\"}"
						}
					}]
				},
				"finish_reason": "tool_calls"
			}],
			"usage": {"prompt_tokens": 40, "completion_tokens": 18, "total_tokens": 58}
		}`))
	}))
	defer srv.Close()

	client, err := NewOpenAIClient(srv.URL, "sk-test", srv.Client())
	if err != nil {
		t.Fatal(err)
	}

	resp, err := client.Chat(context.Background(), ChatRequest{
		Model:    "deepseek-chat",
		Messages: []Message{{Role: RoleUser, Content: "Shanghai weather?"}},
		Tools: []ToolSpec{{
			Type: "function",
			Function: FunctionToolSpec{
				Name:        "get_weather",
				Description: "Get weather for a city",
				Parameters:  map[string]any{"type": "object"},
			},
		}},
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if resp.FinishReason != "tool_calls" {
		t.Fatalf("FinishReason = %q, want tool_calls", resp.FinishReason)
	}
	if len(resp.Message.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(resp.Message.ToolCalls))
	}
	tc := resp.Message.ToolCalls[0]
	if tc.ID != "call_abc123" || tc.Function.Name != "get_weather" || tc.Function.Arguments != `{"city":"Shanghai"}` {
		t.Fatalf("unexpected tool call: %+v", tc)
	}
}

func TestOpenAIClientAPIError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":{"message":"Incorrect API key provided","type":"invalid_request_error"}}`))
	}))
	defer srv.Close()

	client, err := NewOpenAIClient(srv.URL, "bad-key", srv.Client())
	if err != nil {
		t.Fatal(err)
	}

	_, err = client.Chat(context.Background(), ChatRequest{
		Model:    "deepseek-chat",
		Messages: []Message{{Role: RoleUser, Content: "hi"}},
	})
	if err == nil {
		t.Fatal("expected error for 401 status")
	}
	if !strings.Contains(err.Error(), "401") || !strings.Contains(err.Error(), "Incorrect API key") {
		t.Fatalf("unexpected error message: %v", err)
	}
}

func TestContextLengthExceeded(t *testing.T) {
	for _, tc := range []struct {
		status int
		body   string
		want   bool
	}{
		{400, `{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"too many tokens"}}`, true},
		{422, `{"error":{"type":"context_length_exceeded","code":null}}`, true},
		{400, `{"error":{"message":"This model's maximum context length is 128000 tokens. However, you requested 140000 tokens."}}`, true},
		{400, `{"error":{"message":"invalid tool_call_id","code":123}}`, false},
		{413, "payload too large", false},
		{401, "context_length_exceeded", false},
		{403, "context_length_exceeded", false},
		{429, "context_length_exceeded", false},
		{503, "context_length_exceeded", false},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(tc.status)
			fmt.Fprint(w, tc.body)
		}))
		client, err := NewOpenAIClient(srv.URL, "test", srv.Client())
		if err != nil {
			t.Fatal(err)
		}
		_, err = client.Chat(t.Context(), ChatRequest{})
		srv.Close()
		var api *APIError
		if !errors.As(err, &api) || api.StatusCode != tc.status || IsContextLengthExceeded(fmt.Errorf("wrapped: %w", err)) != tc.want {
			t.Fatalf("status=%d body=%s err=%v", tc.status, tc.body, err)
		}
		if api.Message == "too many tokens" && (api.Code != "context_length_exceeded" || api.Type != "invalid_request_error") {
			t.Fatalf("lost API fields: %+v", api)
		}
		if api.Message == "invalid tool_call_id" && api.Code != "123" {
			t.Fatal(api)
		}
	}
	if IsContextLengthExceeded(nil) || IsContextLengthExceeded(errors.New("context_length_exceeded")) {
		t.Fatal("unstructured errors must not trigger compaction")
	}
}

func TestOpenAIClientContextCancel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(200 * time.Millisecond)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	client, err := NewOpenAIClient(srv.URL, "sk-test", srv.Client())
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()

	_, err = client.Chat(ctx, ChatRequest{
		Model:    "deepseek-chat",
		Messages: []Message{{Role: RoleUser, Content: "hi"}},
	})
	if err == nil {
		t.Fatal("expected context deadline exceeded error")
	}
}

func TestOpenAIClientDebugOutputMasksKey(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer srv.Close()

	secret := "sk-super-secret-value"
	client, err := NewOpenAIClient(srv.URL, secret, srv.Client())
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	client.SetDebugOutput(&buf)

	if _, err := client.Chat(context.Background(), ChatRequest{
		Model:    "deepseek-chat",
		Messages: []Message{{Role: RoleUser, Content: "ping"}},
	}); err != nil {
		t.Fatalf("Chat failed: %v", err)
	}

	out := buf.String()
	if !strings.Contains(out, ">>> POST") || !strings.Contains(out, "<<< HTTP 200") {
		t.Fatalf("missing debug markers in output:\n%s", out)
	}
	if strings.Contains(out, secret) {
		t.Fatalf("debug output leaked api key!")
	}
}

func TestUsageCacheJSONParsingAndClient(t *testing.T) {
	tests := []struct {
		name     string
		raw      string
		want     Usage
		wantHas  bool
		wantRate float64
		wantOK   bool
	}{
		{
			name:     "deepseek_hit_and_miss",
			raw:      `{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_cache_hit_tokens":64,"prompt_cache_miss_tokens":36}`,
			want:     Usage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120, PromptCacheHitTokens: 64, PromptCacheMissTokens: 36},
			wantHas:  true,
			wantRate: 0.64,
			wantOK:   true,
		},
		{
			name:     "explicit_zero_hit",
			raw:      `{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":100}`,
			want:     Usage{PromptTokens: 100, CompletionTokens: 10, TotalTokens: 110, PromptCacheHitTokens: 0, PromptCacheMissTokens: 100},
			wantHas:  true,
			wantRate: 0,
			wantOK:   true,
		},
		{
			name:     "explicit_zero_both",
			raw:      `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":0}`,
			want:     Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15, PromptCacheHitTokens: 0, PromptCacheMissTokens: 0},
			wantHas:  true,
			wantRate: 0,
			wantOK:   false,
		},
		{
			name:    "missing_both_legacy",
			raw:     `{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}`,
			want:    Usage{PromptTokens: 12, CompletionTokens: 5, TotalTokens: 17, PromptCacheHitTokens: CacheTokensUnavailable, PromptCacheMissTokens: CacheTokensUnavailable},
			wantHas: false,
		},
		{
			name:    "null_fields",
			raw:     `{"prompt_tokens":12,"prompt_cache_hit_tokens":null,"prompt_cache_miss_tokens":null}`,
			want:    Usage{PromptTokens: 12, PromptCacheHitTokens: CacheTokensUnavailable, PromptCacheMissTokens: CacheTokensUnavailable},
			wantHas: false,
		},
		{
			name:    "partial_missing_miss",
			raw:     `{"prompt_tokens":100,"prompt_cache_hit_tokens":64}`,
			want:    Usage{PromptTokens: 100, PromptCacheHitTokens: 64, PromptCacheMissTokens: CacheTokensUnavailable},
			wantHas: false,
		},
		{
			name:    "unavailable_sentinel_roundtrip",
			raw:     `{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17,"prompt_cache_hit_tokens":-1,"prompt_cache_miss_tokens":-1}`,
			want:    Usage{PromptTokens: 12, CompletionTokens: 5, TotalTokens: 17, PromptCacheHitTokens: CacheTokensUnavailable, PromptCacheMissTokens: CacheTokensUnavailable},
			wantHas: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var got Usage
			if err := json.Unmarshal([]byte(tc.raw), &got); err != nil {
				t.Fatalf("Unmarshal: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %+v, want %+v", got, tc.want)
			}
			if got.HasCacheUsage() != tc.wantHas {
				t.Fatalf("HasCacheUsage = %v, want %v", got.HasCacheUsage(), tc.wantHas)
			}
			rate, ok := got.CacheHitRate()
			if ok != tc.wantOK || rate != tc.wantRate {
				t.Fatalf("CacheHitRate = (%v, %v), want (%v, %v)", rate, ok, tc.wantRate, tc.wantOK)
			}
		})
	}

	// 验证 HTTP 响应：包含缓存字段、缺失 usage 对象、HTTP 错误无 usage。
	bodies := []struct {
		status int
		body   string
		want   Usage
	}{
		{
			status: http.StatusOK,
			body:   `{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":100}}`,
			want:   Usage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120, PromptCacheHitTokens: 0, PromptCacheMissTokens: 100},
		},
		{
			status: http.StatusOK,
			body:   `{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`,
			want:   NewUsage(),
		},
		{
			status: http.StatusInternalServerError,
			body:   `{"error":{"message":"boom"}}`,
			want:   NewUsage(),
		},
	}
	idx := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		item := bodies[idx]
		idx++
		w.WriteHeader(item.status)
		_, _ = w.Write([]byte(item.body))
	}))
	defer srv.Close()

	client, err := NewOpenAIClient(srv.URL, "sk-test", srv.Client())
	if err != nil {
		t.Fatal(err)
	}
	for i, tc := range bodies {
		resp, err := client.Chat(context.Background(), ChatRequest{Model: "deepseek-chat"})
		if (tc.status >= 400) != (err != nil) {
			t.Fatalf("case %d: err=%v status=%d", i, err, tc.status)
		}
		if resp.Usage != tc.want {
			t.Fatalf("case %d: usage=%+v, want %+v", i, resp.Usage, tc.want)
		}
	}
}

func TestUsageAddZeroAccumulatorMixedAndNested(t *testing.T) {
	// 1. Go 零值累加器全缺失时保持不可用 (-1, -1)，原 token 正常累加。
	var allMissing Usage
	allMissing.Add(Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1})
	allMissing.Add(Usage{PromptTokens: 20, CompletionTokens: 10, TotalTokens: 30, PromptCacheHitTokens: 15, PromptCacheMissTokens: -1}) // 缺一半整对忽略
	allMissing.Add(Usage{})                                                                                                             // 零值子项不污染
	wantMissing := Usage{PromptTokens: 30, CompletionTokens: 15, TotalTokens: 45, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1}
	if allMissing != wantMissing || allMissing.HasCacheUsage() {
		t.Fatalf("allMissing = %+v, want %+v", allMissing, wantMissing)
	}

	// 2. 显式 0/0 与缺失混合：保留显式 0/0，分母为 0 时命中率不可用。
	var zeroMixed Usage
	zeroMixed.Add(Usage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1})
	zeroMixed.Add(Usage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12, PromptCacheHitTokens: 0, PromptCacheMissTokens: 0})
	zeroMixed.Add(Usage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1})
	wantZero := Usage{PromptTokens: 30, CompletionTokens: 6, TotalTokens: 36, PromptCacheHitTokens: 0, PromptCacheMissTokens: 0}
	if zeroMixed != wantZero || !zeroMixed.HasCacheUsage() {
		t.Fatalf("zeroMixed = %+v, want %+v", zeroMixed, wantZero)
	}
	if _, ok := zeroMixed.CacheHitRate(); ok {
		t.Fatal("expected CacheHitRate ok=false for 0/0")
	}

	// 3. 混合累计 + 嵌套汇总：按累计 hit/(hit+miss) 计算，不平均百分比。
	var nestedMissing Usage
	nestedMissing.Add(Usage{PromptTokens: 50, CompletionTokens: 5, TotalTokens: 55, PromptCacheHitTokens: -1, PromptCacheMissTokens: -1})
	var nestedValid Usage
	nestedValid.Add(Usage{PromptTokens: 100, CompletionTokens: 10, TotalTokens: 110, PromptCacheHitTokens: 0, PromptCacheMissTokens: 100}) // 0%
	nestedValid.Add(Usage{PromptTokens: 50, CompletionTokens: 5, TotalTokens: 55, PromptCacheHitTokens: 30, PromptCacheMissTokens: -1})    // 半对忽略

	var outer Usage
	outer.Add(nestedMissing)
	outer.Add(Usage{}) // 空嵌套累加器
	outer.Add(nestedValid)
	outer.Add(Usage{PromptTokens: 1000, CompletionTokens: 20, TotalTokens: 1020, PromptCacheHitTokens: 900, PromptCacheMissTokens: 100}) // 90%

	wantOuter := Usage{PromptTokens: 1200, CompletionTokens: 40, TotalTokens: 1240, PromptCacheHitTokens: 900, PromptCacheMissTokens: 200}
	if outer != wantOuter {
		t.Fatalf("outer = %+v, want %+v", outer, wantOuter)
	}
	rate, ok := outer.CacheHitRate()
	wantRate := 900.0 / 1100.0
	if !ok || rate < wantRate-1e-9 || rate > wantRate+1e-9 {
		t.Fatalf("outer CacheHitRate = (%v, %v), want (%v, true)", rate, ok, wantRate)
	}
}
