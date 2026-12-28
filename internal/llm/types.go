package llm

import "context"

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

// Usage 记录单次模型调用的 Token 消耗。
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// Add 累加主请求和摘要请求的实际消耗。
func (u *Usage) Add(other Usage) {
	u.PromptTokens += other.PromptTokens
	u.CompletionTokens += other.CompletionTokens
	u.TotalTokens += other.TotalTokens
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
