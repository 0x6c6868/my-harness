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
