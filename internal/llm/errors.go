package llm

import (
	"errors"
	"fmt"
	"net/http"
	"strings"
)

// APIError 保留兼容端点的 HTTP 状态与错误字段，供上层分类处理。
type APIError struct {
	StatusCode int
	Type       string
	Code       string
	Message    string
}

func (e *APIError) Error() string {
	return fmt.Sprintf("llm: api error (status %d, type %q, code %q): %s", e.StatusCode, e.Type, e.Code, e.Message)
}

// IsContextLengthExceeded 只处理请求超窗。限流、鉴权、服务端错误即使带相似文本也不触发重发。
func IsContextLengthExceeded(err error) bool {
	var e *APIError
	if !errors.As(err, &e) {
		return false
	}
	switch e.StatusCode {
	case http.StatusBadRequest, http.StatusRequestEntityTooLarge, http.StatusUnprocessableEntity:
	default:
		return false
	}
	for _, field := range []string{e.Code, e.Type} {
		switch strings.ToLower(strings.TrimSpace(field)) {
		case "context_length_exceeded", "context_window_exceeded":
			return true
		}
	}
	// 部分兼容端点只返回 invalid_request_error 和具体的长度提示。
	msg := strings.ToLower(e.Message)
	return strings.Contains(msg, "context_length_exceeded") ||
		strings.Contains(msg, "context length exceeded") ||
		strings.Contains(msg, "context window exceeded") ||
		(strings.Contains(msg, "maximum context length") &&
			(strings.Contains(msg, "requested") || strings.Contains(msg, "exceed") || strings.Contains(msg, "reduce")))
}
