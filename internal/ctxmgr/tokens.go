package ctxmgr

import (
	"encoding/json"
	"unicode/utf8"

	"github.com/0x6c6868/my-harness/internal/llm"
)

// EstimateTextTokens 粗估英文、代码每 3 个 ASCII 字符 1 token，中文等非 ASCII 每字符 1 token。
func EstimateTextTokens(text string) int {
	ascii, other := 0, 0
	for _, ch := range text {
		if ch < utf8.RuneSelf {
			ascii++
		} else {
			other++
		}
	}
	return (ascii+2)/3 + other
}

// PrefixByTokens 按与 EstimateTextTokens 一致的估算规则单遍截取不超过 maxTokens 的最长前缀。
func PrefixByTokens(text string, maxTokens int) string {
	if maxTokens <= 0 {
		return ""
	}
	ascii, other := 0, 0
	for i, ch := range text {
		if ch < utf8.RuneSelf {
			ascii++
		} else {
			other++
		}
		if (ascii+2)/3+other > maxTokens {
			return text[:i]
		}
	}
	return text
}

// EstimateTokens 同时计入工具声明的名称、说明和完整参数 Schema。
func EstimateTokens(req llm.ChatRequest) int {
	total := estimateMessages(req.Messages)
	if len(req.Tools) > 0 {
		data, _ := json.Marshal(req.Tools)
		total += EstimateTextTokens(string(data))
	}
	return total
}

func estimateMessages(messages []llm.Message) int {
	total := 0
	for _, msg := range messages {
		total += 4 + EstimateTextTokens(msg.Content) // 角色及消息分隔符
		total += EstimateTextTokens(msg.Name) + EstimateTextTokens(msg.ToolCallID)
		if len(msg.ToolCalls) > 0 {
			data, _ := json.Marshal(msg.ToolCalls)
			total += EstimateTextTokens(string(data))
		}
	}
	return total
}

// HistoryLen 供主请求记录上次 prompt 的边界，不依赖滑窗后可能变短的消息数。
func (m *Manager) HistoryLen() int { return len(m.history) }

// AddedTokens 只估算上次主请求后追加的回复和工具结果。
func (m *Manager) AddedTokens(start int) int {
	return estimateMessages(m.truncated(m.history[start:]))
}
