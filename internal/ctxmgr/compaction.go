package ctxmgr

import (
	"errors"
	"fmt"
	"strings"

	"github.com/0x6c6868/my-harness/internal/llm"
)

var ErrNoOlderGroups = errors.New("ctxmgr: no older atomic groups to compact")

// CompactionState 是相对于完整原始历史的快照，不含任何合成消息。
type CompactionState struct {
	Summary        string
	CompactedCount int
}

func (s CompactionState) Validate(history []llm.Message) error {
	n := s.CompactedCount
	switch {
	case n < 0 || n > len(history):
		return fmt.Errorf("compaction: compacted_count %d outside history [0, %d]", n, len(history))
	case n > 0 && strings.TrimSpace(s.Summary) == "":
		return errors.New("compaction: summary required for positive compacted_count")
	case n == 0 && s.Summary != "":
		return errors.New("compaction: summary without compacted history")
	case n < len(history) && history[n].Role == llm.RoleTool:
		return fmt.Errorf("compaction: compacted_count %d splits a tool group", n)
	}
	return nil
}

func (m *Manager) Compaction() CompactionState {
	return CompactionState{Summary: m.summary, CompactedCount: m.compactedCount}
}

func (m *Manager) RestoreCompaction(state CompactionState) error {
	if err := state.Validate(m.history); err != nil {
		return err
	}
	m.summary, m.compactedCount = state.Summary, state.CompactedCount
	return nil
}

// CompactionInput 只向摘要器提供上一份摘要和本次新增的旧消息。
type CompactionInput struct {
	PreviousSummary string
	Groups          [][]llm.Message
	system          string
	tail            [][]llm.Message
}

// Preview 用与 Build 一致的规则预估压后请求，失败时无需回滚游标。
func (in CompactionInput) Preview(summary string) []llm.Message {
	return assemble(in.system, summary, in.tail)
}

// Compact 只负责按原子组切分和提交。摘要器由调用方注入，成功前不动原始状态。
func (m *Manager) Compact(thresholdTokens int, emergency bool, summarize func(CompactionInput) (string, error)) error {
	view := m.truncated(m.history[m.compactedCount:])
	groups := splitAtomicGroups(view)
	keep := 2
	if emergency {
		keep = 1
	}
	if len(groups) <= keep {
		return ErrNoOlderGroups
	}

	// 从后往前保留阈值的 25%，至少保留最近 keep 组。硬超限时尽量腾出空间。
	cut := len(groups) - keep
	if !emergency {
		used := 0
		for i := len(groups) - 1; i >= 0; i-- {
			used += estimateMessages(groups[i])
			if used > thresholdTokens/4 {
				break
			}
			cut = min(cut, i)
		}
		if cut == 0 {
			return ErrNoOlderGroups
		}
	}
	// 原子组数与消息数不同，游标必须按原始消息计数。
	count, total := 0, 0
	for i, group := range groups {
		total += len(group)
		if i < cut {
			count += len(group)
		}
	}
	if total != len(view) {
		return errors.New("ctxmgr: cannot compact history with orphan tool messages")
	}
	summary, err := summarize(CompactionInput{
		PreviousSummary: m.summary,
		Groups:          groups[:cut],
		system:          m.systemPrompt,
		tail:            selectRecentGroups(groups[cut:], m.opts.MaxHistoryChars),
	})
	if err != nil {
		return err
	}
	return m.RestoreCompaction(CompactionState{
		Summary: strings.TrimSpace(summary), CompactedCount: m.compactedCount + count,
	})
}
