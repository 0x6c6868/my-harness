// Package session 负责跨轮次保存和恢复对话，循环本身不感知存储。
package session

import (
	"crypto/rand"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/0x6c6868/my-harness/internal/ctxmgr"
	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/loop"
)

const version = 1

type Session struct {
	Version      int              `json:"version"`
	ID           string           `json:"id"`
	Title        string           `json:"title"`
	CreatedAt    time.Time        `json:"created_at"`
	UpdatedAt    time.Time        `json:"updated_at"`
	Model        string           `json:"model"`
	WorkDir      string           `json:"workdir"`
	SystemPrompt string           `json:"system_prompt"`
	Tools        []string         `json:"tools"`
	Status       loop.StopReason  `json:"status"`
	LastError    string           `json:"last_error,omitempty"`
	TurnCount    int              `json:"turn_count"`
	Turns        []Turn           `json:"turns"`
	History      []llm.Message    `json:"history"`
	Compaction   *CompactionState `json:"compaction,omitempty"`
}

// CompactionState 独立保存摘要，游标指向 History 中第一条未压缩消息。
type CompactionState struct {
	Summary        string    `json:"summary"`
	CompactedCount int       `json:"compacted_count"`
	UpdatedAt      time.Time `json:"updated_at"`
}

func (s *Session) compaction() ctxmgr.CompactionState {
	if s.Compaction == nil {
		return ctxmgr.CompactionState{}
	}
	return ctxmgr.CompactionState{
		Summary:        s.Compaction.Summary,
		CompactedCount: s.Compaction.CompactedCount,
	}
}

type Turn struct {
	Index     int             `json:"turn_index"`
	RunID     string          `json:"run_id"`
	Status    loop.StopReason `json:"status"`
	Steps     int             `json:"steps"`
	Usage     llm.Usage       `json:"usage"`
	Error     string          `json:"error,omitempty"`
	Timestamp time.Time       `json:"timestamp"`
}

func New(prompt, system string) *Session {
	title := strings.Join(strings.Fields(prompt), " ")
	r := []rune(title)
	return &Session{Version: version, ID: strings.ToLower(rand.Text()), Title: strings.TrimSpace(string(r[:min(40, len(r))])), CreatedAt: time.Now().UTC(), SystemPrompt: system}
}

// Context 从完整历史恢复工作副本，失败轮次直接丢弃该副本。
func (s *Session) Context() (*ctxmgr.Manager, error) {
	if err := s.validateHistory(); err != nil {
		return nil, err
	}
	mgr := ctxmgr.New(ctxmgr.Options{SystemPrompt: s.SystemPrompt})
	for _, m := range s.History {
		if err := mgr.AddMessage(m); err != nil {
			return nil, err
		}
	}
	if err := mgr.RestoreCompaction(s.compaction()); err != nil {
		return nil, err
	}
	return mgr, nil
}

// 每轮从 user 开始，所有并行工具调用都收到结果后才能再次接收 assistant。
func (s *Session) validateHistory() error {
	want := llm.RoleUser
	pending := map[string]bool{}
	turns := 0
	for i, m := range s.History {
		if m.Role != want {
			return fmt.Errorf("history[%d]: unexpected %q, expected %q (%d pending tool_calls)", i, m.Role, want, len(pending))
		}
		if m.Role != llm.RoleAssistant && len(m.ToolCalls) > 0 || m.Role != llm.RoleTool && m.ToolCallID != "" {
			return fmt.Errorf("history[%d]: invalid tool fields for %s", i, m.Role)
		}
		switch m.Role {
		case llm.RoleUser:
			turns++
			want = llm.RoleAssistant
		case llm.RoleAssistant:
			want = llm.RoleUser
			for _, call := range m.ToolCalls {
				if strings.TrimSpace(call.ID) == "" || pending[call.ID] {
					return fmt.Errorf("history[%d]: empty or duplicate tool_calls id %q", i, call.ID)
				}
				pending[call.ID] = true
				want = llm.RoleTool
			}
		case llm.RoleTool:
			if !pending[m.ToolCallID] {
				return fmt.Errorf("history[%d]: unmatched tool_call_id %q", i, m.ToolCallID)
			}
			delete(pending, m.ToolCallID)
			if len(pending) == 0 {
				want = llm.RoleAssistant
			}
		}
	}
	if want != llm.RoleUser {
		return fmt.Errorf("incomplete history: expected %s (%d pending tool_calls)", want, len(pending))
	}
	if turns != s.TurnCount {
		return fmt.Errorf("history: got %d turns, expected %d", turns, s.TurnCount)
	}
	return s.compaction().Validate(s.History)
}

// SaveTurn 只提交正常完成、耗尽步数或触发连续重复失败保护的轮次。返回值表示是否实际写入。
func (store Store) SaveTurn(s *Session, res loop.AgentResult, runErr error) (bool, error) {
	next := *s
	next.History = res.History
	next.LastError = ""
	switch res.StopReason {
	case loop.StopCompleted:
	case loop.StopMaxSteps, loop.StopRepeatedFailure:
		next.LastError = loop.ErrMaxStepsReached.Error()
		stopNote := "[stopped: max_steps limit reached]"
		if res.StopReason == loop.StopRepeatedFailure {
			next.LastError = loop.ErrRepeatedFailure.Error()
			stopNote = "[stopped: repeated tool failure limit reached]"
		}
		if runErr != nil {
			next.LastError = runErr.Error()
		}
		// 工具结果（含 skipped 补齐）后补齐 assistant，下一轮才可直接追加 user。
		next.History = append(slices.Clip(res.History), llm.Message{Role: llm.RoleAssistant, Content: stopNote})
	default:
		return false, nil
	}
	next.Status = res.StopReason
	next.UpdatedAt = time.Now().UTC()
	if previous := s.compaction(); res.Compaction != previous {
		if res.Compaction.CompactedCount <= previous.CompactedCount {
			return false, fmt.Errorf("compaction: cursor must advance when replacing summary")
		}
		next.Compaction = &CompactionState{
			Summary:        res.Compaction.Summary,
			CompactedCount: res.Compaction.CompactedCount,
			UpdatedAt:      next.UpdatedAt,
		}
	}
	next.TurnCount++
	next.Turns = append(slices.Clip(s.Turns), Turn{
		Index: next.TurnCount, RunID: res.RunID, Status: next.Status,
		Steps: res.Steps, Usage: res.TotalUsage, Error: next.LastError,
		Timestamp: next.UpdatedAt,
	})
	if err := store.save(&next); err != nil {
		return false, err
	}
	*s = next
	return true, nil
}
