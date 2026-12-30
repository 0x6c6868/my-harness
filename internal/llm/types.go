package llm

import (
	"context"
	"encoding/json"
)

// Role 表示对话消息角色。
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// FunctionCall 表示模型单次调用工具时输出的函数名与 JSON 参数串。
type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ToolCall 表示模型在运行时发出的一次具体工具调用指令。
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"` // 固定为 "function"
	Function FunctionCall `json:"function"`
}

// Message 表示上下文中的一条消息（兼容 OpenAI Chat Completions 协议）。
type Message struct {
	Role       Role       `json:"role"`
	Content    string     `json:"content,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"` // Role == RoleTool 时必填
	Name       string     `json:"name,omitempty"`
}

// ToolSpec 表示发给模型 API 的单个工具声明（由 tools.Definition 转换而来）。
type ToolSpec struct {
	Type     string           `json:"type"` // 固定为 "function"
	Function FunctionToolSpec `json:"function"`
}

// FunctionToolSpec 描述单个可调用函数的名称、说明与 JSON Schema 参数。
type FunctionToolSpec struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// ChatRequest 表示一次模型调用请求。
type ChatRequest struct {
	Model       string     `json:"model"`
	Messages    []Message  `json:"messages"`
	Tools       []ToolSpec `json:"tools,omitempty"`
	Temperature float64    `json:"temperature,omitempty"`
	MaxTokens   int        `json:"max_tokens,omitempty"`
}

// CacheTokensUnavailable 表示服务端未返回该缓存统计字段（区别于显式返回的 0）。
const CacheTokensUnavailable = -1

// Usage 记录单次模型调用或累计汇总的 Token 消耗。
// PromptCacheHitTokens / PromptCacheMissTokens 对应 DeepSeek 服务端原始字段，
// 字段未返回时为 CacheTokensUnavailable（-1），显式 0 保留。
type Usage struct {
	PromptTokens          int `json:"prompt_tokens"`
	CompletionTokens      int `json:"completion_tokens"`
	TotalTokens           int `json:"total_tokens"`
	PromptCacheHitTokens  int `json:"prompt_cache_hit_tokens"`
	PromptCacheMissTokens int `json:"prompt_cache_miss_tokens"`
}

// NewUsage 返回缓存统计初始化为不可用（-1）的 Usage 累加器。
func NewUsage() Usage {
	return Usage{
		PromptCacheHitTokens:  CacheTokensUnavailable,
		PromptCacheMissTokens: CacheTokensUnavailable,
	}
}

// HasCacheUsage 仅在 hit 与 miss 均为有效非负值（成对存在）时返回 true。
func (u Usage) HasCacheUsage() bool {
	return u.PromptCacheHitTokens >= 0 && u.PromptCacheMissTokens >= 0
}

// CacheHitRate 返回按累计 hit/(hit+miss) 动态计算的命中率（0~1）；
// 缓存字段缺失或分母为 0 时返回 (0, false)。
func (u Usage) CacheHitRate() (float64, bool) {
	if !u.HasCacheUsage() {
		return 0, false
	}
	denom := u.PromptCacheHitTokens + u.PromptCacheMissTokens
	if denom <= 0 {
		return 0, false
	}
	return float64(u.PromptCacheHitTokens) / float64(denom), true
}

// UnmarshalJSON 解析 Token 用量；未返回或为 null 的缓存字段统一置为 -1，显式 0 保留。
func (u *Usage) UnmarshalJSON(data []byte) error {
	var raw struct {
		PromptTokens          int  `json:"prompt_tokens"`
		CompletionTokens      int  `json:"completion_tokens"`
		TotalTokens           int  `json:"total_tokens"`
		PromptCacheHitTokens  *int `json:"prompt_cache_hit_tokens"`
		PromptCacheMissTokens *int `json:"prompt_cache_miss_tokens"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	u.PromptTokens = raw.PromptTokens
	u.CompletionTokens = raw.CompletionTokens
	u.TotalTokens = raw.TotalTokens
	u.PromptCacheHitTokens = CacheTokensUnavailable
	u.PromptCacheMissTokens = CacheTokensUnavailable
	if raw.PromptCacheHitTokens != nil {
		u.PromptCacheHitTokens = *raw.PromptCacheHitTokens
	}
	if raw.PromptCacheMissTokens != nil {
		u.PromptCacheMissTokens = *raw.PromptCacheMissTokens
	}
	return nil
}

// Add 累加主请求、摘要重试或嵌套子汇总的实际消耗。
// 原 prompt/completion/total 不受影响；缓存字段仅累计成对有效非负值，
// 缺失整对忽略；全缺失保持不可用（-1），并兼顾 Go 零值累加器。
func (u *Usage) Add(other Usage) {
	if other == (Usage{}) {
		return
	}
	wasZero := *u == (Usage{})
	u.PromptTokens += other.PromptTokens
	u.CompletionTokens += other.CompletionTokens
	u.TotalTokens += other.TotalTokens

	if other.HasCacheUsage() {
		if wasZero || !u.HasCacheUsage() {
			u.PromptCacheHitTokens = other.PromptCacheHitTokens
			u.PromptCacheMissTokens = other.PromptCacheMissTokens
		} else {
			u.PromptCacheHitTokens += other.PromptCacheHitTokens
			u.PromptCacheMissTokens += other.PromptCacheMissTokens
		}
		return
	}
	if wasZero || !u.HasCacheUsage() {
		u.PromptCacheHitTokens = CacheTokensUnavailable
		u.PromptCacheMissTokens = CacheTokensUnavailable
	}
}

// ChatResponse 表示一次模型调用的结构化结果。
type ChatResponse struct {
	Message      Message
	FinishReason string
	Usage        Usage
}

// Client 定义大模型调用接口，后续可按 Provider 提供不同实现。
type Client interface {
	Chat(ctx context.Context, req ChatRequest) (ChatResponse, error)
}
