package trace

import (
	"bufio"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/0x6c6868/my-harness/internal/llm"
)

// EventType 标识 JSONL Trace 中的标准事件。
type EventType string

const (
	EventRunStart   EventType = "run_start"
	EventLLMCall    EventType = "llm_call"
	EventToolCall   EventType = "tool_call"
	EventCompaction EventType = "compaction"
	EventRunEnd     EventType = "run_end"
)

// Event 是写入 JSONL 的单条原始轨迹记录。
// 每条记录均包含公共元信息（ts、run_id、step、type、duration_ms）与对应事件载荷。
type Event struct {
	Timestamp  string          `json:"ts"`
	RunID      string          `json:"run_id"`
	Step       int             `json:"step"`
	Type       EventType       `json:"type"`
	DurationMS int64           `json:"duration_ms"`
	RunStart   *RunStartData   `json:"run_start,omitempty"`
	LLMCall    *LLMCallData    `json:"llm_call,omitempty"`
	ToolCall   *ToolCallData   `json:"tool_call,omitempty"`
	Compaction *CompactionData `json:"compaction,omitempty"`
	RunEnd     *RunEndData     `json:"run_end,omitempty"`
}

// CompactionData 记录一次压缩（含所有摘要重试），耗时沿用 Event.DurationMS。
type CompactionData struct {
	Trigger        string    `json:"trigger"`
	Status         string    `json:"status"`
	BeforeTokens   int       `json:"before_tokens"`
	AfterTokens    int       `json:"after_tokens"`
	BeforeMessages int       `json:"before_messages"`
	AfterMessages  int       `json:"after_messages"`
	CompactedCount int       `json:"compacted_count"`
	SummaryChars   int       `json:"summary_chars"`
	Usage          llm.Usage `json:"usage"`
	Retries        int       `json:"retries"`
	Error          string    `json:"error,omitempty"`
}

// RunStartData 记录一次运行的初始配置（严禁包含 API Key 等敏感信息）。
type RunStartData struct {
	Prompt              string   `json:"prompt"`
	Model               string   `json:"model"`
	Temperature         float64  `json:"temperature,omitempty"`
	MaxSteps            int      `json:"max_steps"`
	MaxRepeatedFailures int      `json:"max_repeated_failures,omitempty"`
	LongRunning         bool     `json:"long_running,omitempty"`
	WorkDir             string   `json:"work_dir,omitempty"`
	Tools               []string `json:"tools,omitempty"`
}

// LLMCallData 记录单轮模型请求的入参、出参、Token 用量与错误。
type LLMCallData struct {
	MessageCount int            `json:"message_count"`
	Messages     []llm.Message  `json:"messages,omitempty"`
	Content      string         `json:"content,omitempty"`
	ToolCalls    []llm.ToolCall `json:"tool_calls,omitempty"`
	FinishReason string         `json:"finish_reason,omitempty"`
	Usage        llm.Usage      `json:"usage"`
	Error        string         `json:"error,omitempty"`
}

// ToolCallData 记录单次工具调用的入参、结果、截断提示与报错标记。
type ToolCallData struct {
	CallID      string `json:"call_id"`
	Name        string `json:"name"`
	Arguments   string `json:"arguments"`
	Output      string `json:"output,omitempty"`
	OutputChars int    `json:"output_chars"`
	Truncated   bool   `json:"truncated,omitempty"`
	IsError     bool   `json:"is_error"`
	Skipped     bool   `json:"skipped,omitempty"`
	Error       string `json:"error,omitempty"`
}

// RunEndData 记录一次运行的最终终止原因、总步数、总耗时与累计 Token。
type RunEndData struct {
	StopReason      string    `json:"stop_reason"`
	TotalSteps      int       `json:"total_steps"`
	TotalDurationMS int64     `json:"total_duration_ms"`
	TotalUsage      llm.Usage `json:"total_usage"`
	Error           string    `json:"error,omitempty"`
}

// Writer 将 Trace 事件以 JSONL 格式逐条写入并立即 Flush。
type Writer struct {
	mu     sync.Mutex
	runID  string
	path   string
	buf    *bufio.Writer
	closer io.Closer
}

// NewRunID 生成带 UTC 时间戳与随机后缀的唯一运行 ID。
func NewRunID() string {
	var b [4]byte
	_, _ = rand.Read(b[:])
	return fmt.Sprintf("run_%s_%s", time.Now().UTC().Format("20060102_150405"), hex.EncodeToString(b[:]))
}

// NewWriter 创建一个写入任意 io.Writer 的 JSONL Writer（便于单测与自定义输出）。
func NewWriter(w io.Writer, runID string) *Writer {
	if strings.TrimSpace(runID) == "" {
		runID = NewRunID()
	}
	return &Writer{
		runID: runID,
		buf:   bufio.NewWriter(w),
	}
}

// OpenFile 打开或创建 JSONL Trace 文件。
// 若 pathOrDir 是已有目录、以路径分隔符结尾或不含扩展名，则自动在该目录下生成 <run_id>.jsonl。
func OpenFile(pathOrDir, runID string) (*Writer, string, error) {
	pathOrDir = strings.TrimSpace(pathOrDir)
	if pathOrDir == "" {
		return nil, "", fmt.Errorf("trace: path is required")
	}
	if strings.TrimSpace(runID) == "" {
		runID = NewRunID()
	}

	targetPath := resolveTracePath(pathOrDir, runID)
	if err := os.MkdirAll(filepath.Dir(targetPath), 0o755); err != nil {
		return nil, "", fmt.Errorf("trace: create dir: %w", err)
	}

	f, err := os.OpenFile(targetPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, "", fmt.Errorf("trace: open file: %w", err)
	}
	return &Writer{
		runID:  runID,
		path:   targetPath,
		buf:    bufio.NewWriter(f),
		closer: f,
	}, targetPath, nil
}

func resolveTracePath(pathOrDir, runID string) string {
	if strings.HasSuffix(pathOrDir, string(os.PathSeparator)) || strings.HasSuffix(pathOrDir, "/") {
		return filepath.Join(pathOrDir, runID+".jsonl")
	}
	if info, err := os.Stat(pathOrDir); err == nil && info.IsDir() {
		return filepath.Join(pathOrDir, runID+".jsonl")
	}
	if filepath.Ext(pathOrDir) == "" {
		return filepath.Join(pathOrDir, runID+".jsonl")
	}
	return pathOrDir
}

// RunID 返回本次运行的唯一标识。
func (w *Writer) RunID() string {
	if w == nil {
		return ""
	}
	return w.runID
}

// Path 返回当前 Trace 文件路径（若通过 NewWriter 创建则为空）。
func (w *Writer) Path() string {
	if w == nil {
		return ""
	}
	return w.path
}

// Write 将单条事件编码为一行 JSON 并立即 Flush，确保中途超时或失败也能完整回溯。
func (w *Writer) Write(ev Event) error {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()

	if ev.Timestamp == "" {
		ev.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	}
	if ev.RunID == "" {
		ev.RunID = w.runID
	}

	line, err := json.Marshal(ev)
	if err != nil {
		return fmt.Errorf("trace: marshal event: %w", err)
	}
	if _, err := w.buf.Write(line); err != nil {
		return fmt.Errorf("trace: write event: %w", err)
	}
	if err := w.buf.WriteByte('\n'); err != nil {
		return fmt.Errorf("trace: write newline: %w", err)
	}
	if err := w.buf.Flush(); err != nil {
		return fmt.Errorf("trace: flush event: %w", err)
	}
	return nil
}

// Close 刷新缓冲并关闭底层文件句柄。
func (w *Writer) Close() error {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()

	flushErr := w.buf.Flush()
	var closeErr error
	if w.closer != nil {
		closeErr = w.closer.Close()
		w.closer = nil
	}
	if flushErr != nil {
		return flushErr
	}
	return closeErr
}
