package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/0x6c6868/my-harness/internal/config"
)

const maxResponseBytes = 10 << 20 // 10 MiB

var ErrNoChoices = errors.New("llm: response contains no choices")

// OpenAIClient 使用 Go 标准库实现 OpenAI Chat Completions 兼容协议（默认用于 DeepSeek，也兼容 OpenAI / Gemini 兼容端点等）。
type OpenAIClient struct {
	baseURL    string
	apiKey     string
	httpClient *http.Client
	debugOut   io.Writer
}

// SetDebugOutput 设置调试输出目标；开启后会打印请求与原始响应 JSON（绝不打印 API Key）。
func (c *OpenAIClient) SetDebugOutput(w io.Writer) {
	c.debugOut = w
}

// NewOpenAIClient 创建 OpenAI 兼容协议客户端（适用于 DeepSeek / OpenAI 等）。若 httpClient 为 nil 则使用默认客户端。
func NewOpenAIClient(baseURL, apiKey string, httpClient *http.Client) (*OpenAIClient, error) {
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if baseURL == "" {
		return nil, errors.New("llm: baseURL is required")
	}
	if strings.TrimSpace(apiKey) == "" {
		return nil, errors.New("llm: apiKey is required")
	}
	if httpClient == nil {
		httpClient = &http.Client{}
	}
	return &OpenAIClient{
		baseURL:    baseURL,
		apiKey:     apiKey,
		httpClient: httpClient,
	}, nil
}

// NewClient 根据配置中的 Provider 返回对应的模型客户端实现。
// 默认优先使用 DeepSeek（走 OpenAI Chat Completions 兼容协议）。
func NewClient(cfg config.Config) (Client, error) {
	httpClient := &http.Client{Timeout: cfg.Timeout}
	switch strings.ToLower(strings.TrimSpace(cfg.Provider)) {
	case "", "deepseek", "openai":
		return NewOpenAIClient(cfg.BaseURL, cfg.APIKey, httpClient)
	default:
		return nil, fmt.Errorf("llm: unsupported provider %q", cfg.Provider)
	}
}

type openAIResponse struct {
	Choices []struct {
		Message      Message `json:"message"`
		FinishReason string  `json:"finish_reason"`
	} `json:"choices"`
	Usage *Usage `json:"usage"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    any    `json:"code"`
	} `json:"error,omitempty"`
}

func (r openAIResponse) usage() Usage {
	if r.Usage == nil {
		return NewUsage()
	}
	return *r.Usage
}

// Chat 发送一轮 Chat Completions 请求并解析普通回复或 tool_calls。
func (c *OpenAIClient) Chat(ctx context.Context, req ChatRequest) (ChatResponse, error) {
	payload, err := json.Marshal(req)
	if err != nil {
		return ChatResponse{Usage: NewUsage()}, fmt.Errorf("llm: marshal request: %w", err)
	}

	endpoint := c.baseURL + "/chat/completions"
	if c.debugOut != nil {
		fmt.Fprintf(c.debugOut, ">>> POST %s\n%s\n\n", endpoint, prettyJSON(payload))
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
	if err != nil {
		return ChatResponse{Usage: NewUsage()}, fmt.Errorf("llm: build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)

	httpResp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return ChatResponse{Usage: NewUsage()}, fmt.Errorf("llm: send request: %w", err)
	}
	defer httpResp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(httpResp.Body, maxResponseBytes))
	if err != nil {
		return ChatResponse{Usage: NewUsage()}, fmt.Errorf("llm: read response: %w", err)
	}
	if c.debugOut != nil {
		fmt.Fprintf(c.debugOut, "<<< HTTP %d\n%s\n\n", httpResp.StatusCode, prettyJSON(body))
	}

	var parsed openAIResponse
	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		_ = json.Unmarshal(body, &parsed)
		apiErr := &APIError{StatusCode: httpResp.StatusCode}
		if e := parsed.Error; e != nil {
			apiErr.Type, apiErr.Message = e.Type, e.Message
			if e.Code != nil {
				apiErr.Code = fmt.Sprint(e.Code)
			}
		}
		if apiErr.Message == "" {
			apiErr.Message = strings.TrimSpace(string(body))
			if len(apiErr.Message) > 300 {
				apiErr.Message = apiErr.Message[:300] + "..."
			}
		}
		return ChatResponse{Usage: parsed.usage()}, apiErr
	}

	if err := json.Unmarshal(body, &parsed); err != nil {
		return ChatResponse{Usage: NewUsage()}, fmt.Errorf("llm: decode response: %w", err)
	}
	if len(parsed.Choices) == 0 {
		return ChatResponse{Usage: parsed.usage()}, ErrNoChoices
	}

	choice := parsed.Choices[0]
	return ChatResponse{
		Message:      choice.Message,
		FinishReason: choice.FinishReason,
		Usage:        parsed.usage(),
	}, nil
}

func prettyJSON(raw []byte) string {
	var buf bytes.Buffer
	if err := json.Indent(&buf, raw, "", "  "); err != nil {
		return strings.TrimSpace(string(raw))
	}
	return buf.String()
}
