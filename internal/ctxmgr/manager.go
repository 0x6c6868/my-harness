package ctxmgr

import (
	"errors"
	"strings"

	"github.com/0x6c6868/my-harness/internal/llm"
)

const (
	// DefaultMaxHistoryChars 是 Build 输出历史消息（不含 System Prompt）的默认字符预算。
	// 240,000 字符约对应 60k~80k tokens，足以容纳多文件代码分析，避免过早滑窗淘汰破坏 Prompt Cache。
	DefaultMaxHistoryChars = 240000
)

// Options 配置 ContextManager 的组装与裁剪边界。
// MaxHistoryChars:
//   - 0 表示使用默认值 DefaultMaxHistoryChars
//   - >0 表示启用滑动窗口预算（按原子组淘汰旧历史）
//   - <0 表示不做历史裁剪
type Options struct {
	SystemPrompt       string
	MaxHistoryChars    int
	MaxToolOutputChars int
	TruncateKeywords   []string
}

// Manager 负责管理完整对话历史，并在每次调用模型前组装高信噪比、结构合法的消息视图。
// 设计原则：
//  1. System Prompt 独立存放，Build 时始终置于索引 0，绝不因历史裁剪被误删；
//  2. 内部保留全量原始历史（供 Trace/审计/后续 Compaction 使用），Build 输出裁剪与截断后的视图；
//  3. 历史裁剪以不可拆分的「原子组」为单位，确保 assistant(tool_calls) 与对应 tool 结果成对出现。
type Manager struct {
	systemPrompt    string
	memoryContent   string
	history         []llm.Message
	summary         string
	compactedCount  int // 已摘要的原始消息数，始终落在原子组边界。
	snapshotContent string
	snapshotBefore  int // 临时工作区数据快照插入在本轮用户输入（history[snapshotBefore]）之前，不写入历史或摘要。
	opts            Options
}

func New(opts Options) *Manager {
	if opts.MaxHistoryChars == 0 {
		opts.MaxHistoryChars = DefaultMaxHistoryChars
	}
	if opts.MaxToolOutputChars <= 0 {
		opts.MaxToolOutputChars = DefaultMaxToolOutputChars
	}
	return &Manager{
		systemPrompt: opts.SystemPrompt,
		opts:         opts,
	}
}

// SystemPrompt 返回当前独立的系统提示词。
func (m *Manager) SystemPrompt() string {
	return m.systemPrompt
}

// SetSystemPrompt 更新独立的系统提示词，不影响已有历史消息。
func (m *Manager) SetSystemPrompt(prompt string) {
	m.systemPrompt = prompt
}

// Memory 返回当前临时注入的全局记忆参考文本。
func (m *Manager) Memory() string {
	return m.memoryContent
}

// SetMemory 设置仅在组装请求时临时注入的全局记忆参考（置于基础 System 后、摘要与历史之前，不写入历史、摘要或 Session）。
func (m *Manager) SetMemory(content string) {
	m.memoryContent = content
}

// SetWorkspaceSnapshot 设置仅在组装请求时临时注入的工作区数据快照（不写入历史、摘要或 Session）。
// beforeIndex 是本轮用户输入在原始历史中的索引，运行内快照保持在该位置之前，后续消息追加在其后。
func (m *Manager) SetWorkspaceSnapshot(content string, beforeIndex int) {
	m.snapshotContent = content
	m.snapshotBefore = beforeIndex
}

// ClearWorkspaceSnapshot 清除临时工作区数据快照。
func (m *Manager) ClearWorkspaceSnapshot() {
	m.snapshotContent = ""
	m.snapshotBefore = 0
}

// AddUserMessage 追加一条用户消息。
func (m *Manager) AddUserMessage(content string) {
	m.history = append(m.history, llm.Message{
		Role:    llm.RoleUser,
		Content: content,
	})
}

// AddAssistantMessage 追加一条模型回复消息（可包含普通文本与 ToolCalls）。
func (m *Manager) AddAssistantMessage(msg llm.Message) {
	cp := cloneMessage(msg)
	cp.Role = llm.RoleAssistant
	m.history = append(m.history, cp)
}

// AddToolResult 追加一条工具执行结果（原始完整内容保存在内部历史，Build 时再按预算截断）。
func (m *Manager) AddToolResult(toolCallID, name, content string) error {
	if strings.TrimSpace(toolCallID) == "" {
		return errors.New("ctxmgr: tool_call_id is required for tool result")
	}
	m.history = append(m.history, llm.Message{
		Role:       llm.RoleTool,
		ToolCallID: toolCallID,
		Name:       name,
		Content:    content,
	})
	return nil
}

// AddMessage 通用消息追加入口。为防止 System Prompt 混入历史被裁剪，拒绝接收 RoleSystem。
func (m *Manager) AddMessage(msg llm.Message) error {
	switch msg.Role {
	case llm.RoleSystem:
		return errors.New("ctxmgr: system prompt must be set via Options.SystemPrompt or SetSystemPrompt")
	case llm.RoleTool:
		return m.AddToolResult(msg.ToolCallID, msg.Name, msg.Content)
	case llm.RoleUser, llm.RoleAssistant:
		m.history = append(m.history, cloneMessage(msg))
		return nil
	default:
		return errors.New("ctxmgr: unsupported message role")
	}
}

// History 返回内部保存的全量原始历史副本（不做截断与裁剪）。
func (m *Manager) History() []llm.Message {
	out := make([]llm.Message, len(m.history))
	for i, msg := range m.history {
		out[i] = cloneMessage(msg)
	}
	return out
}

// Build 依次拼接原始 System Prompt、可选的全局记忆参考、可选的滚动摘要、按原子组滑窗的未压缩历史，以及可选的临时工作区数据快照。
func (m *Manager) Build() []llm.Message {
	groups := splitIndexedGroups(m.truncated(m.history[m.compactedCount:]), m.compactedCount)
	budget := m.historyCharBudget()
	return assemble(m.systemPrompt, m.memoryContent, m.summary, m.snapshotContent, m.snapshotBefore, selectRecentGroups(groups, budget))
}

func (m *Manager) historyCharBudget() int {
	if m.opts.MaxHistoryChars < 0 || (m.snapshotContent == "" && m.memoryContent == "") {
		return m.opts.MaxHistoryChars
	}
	remaining := m.opts.MaxHistoryChars - len([]rune(m.snapshotContent)) - len([]rune(m.memoryContent))
	if remaining < 0 {
		return 0
	}
	return remaining
}

// truncated 让摘要输入和主请求遵循相同的工具输出上限，不修改原始历史。
func (m *Manager) truncated(history []llm.Message) []llm.Message {
	truncOpts := TruncateOptions{
		MaxChars: m.opts.MaxToolOutputChars,
		Keywords: m.opts.TruncateKeywords,
	}

	viewHistory := make([]llm.Message, len(history))
	for i, msg := range history {
		cp := cloneMessage(msg)
		if cp.Role == llm.RoleTool {
			cp.Content = TruncateToolOutput(cp.Content, truncOpts)
		}
		viewHistory[i] = cp
	}

	return viewHistory
}

type indexedGroup struct {
	startIndex int
	messages   []llm.Message
}

func assemble(system, memory, summary, snapshot string, snapshotBefore int, groups []indexedGroup) []llm.Message {
	totalMsgs := 0
	for _, g := range groups {
		totalMsgs += len(g.messages)
	}
	result := make([]llm.Message, 0, totalMsgs+6)
	if system != "" {
		result = append(result, llm.Message{Role: llm.RoleSystem, Content: system})
	}

	splitIdx := len(groups)
	if snapshot != "" {
		for i, g := range groups {
			if g.startIndex >= snapshotBefore {
				splitIdx = i
				break
			}
		}
	}
	beforeGroups, afterGroups := groups[:splitIdx], groups[splitIdx:]
	hasFollowingUser := nextRoleIsUser(beforeGroups, snapshot, afterGroups)

	// 全局记忆仅作为低权限 user 参考置于基础 System 后、摘要与历史之前，绝不赋予 system 角色。
	if memory != "" {
		result = append(result, llm.Message{Role: llm.RoleUser, Content: memory})
		if summary != "" || hasFollowingUser {
			result = append(result, llm.Message{Role: llm.RoleAssistant, Content: "已了解全局记忆参考。"})
		}
	}
	if summary != "" {
		result = append(result, llm.Message{
			Role:    llm.RoleUser,
			Content: "<conversation_summary>\n" + summary + "\n</conversation_summary>",
		})
		// 以滑窗后的实际后续消息为准，避免连续 user；确认消息不进入原始历史。
		if hasFollowingUser {
			result = append(result, llm.Message{Role: llm.RoleAssistant, Content: "已了解历史摘要。"})
		}
	}
	for _, g := range beforeGroups {
		result = append(result, g.messages...)
	}
	if snapshot != "" {
		// 若紧随其后是本轮用户消息，则仅在请求副本中将带数据边界的快照前置合并到该消息，不改原始历史，避免多余确认消息。
		if len(afterGroups) > 0 && afterGroups[0].messages[0].Role == llm.RoleUser {
			merged := cloneMessage(afterGroups[0].messages[0])
			merged.Content = snapshot + "\n\n" + merged.Content
			result = append(result, merged)
			result = append(result, afterGroups[0].messages[1:]...)
			afterGroups = afterGroups[1:]
		} else {
			result = append(result, llm.Message{Role: llm.RoleUser, Content: snapshot})
		}
	}
	for _, g := range afterGroups {
		result = append(result, g.messages...)
	}
	return result
}

func nextRoleIsUser(beforeGroups []indexedGroup, snapshot string, afterGroups []indexedGroup) bool {
	switch {
	case len(beforeGroups) > 0:
		return beforeGroups[0].messages[0].Role == llm.RoleUser
	case snapshot != "":
		return true
	case len(afterGroups) > 0:
		return afterGroups[0].messages[0].Role == llm.RoleUser
	default:
		return false
	}
}

// splitIndexedGroups 将扁平消息切片划分为不可拆分的原子组，并记录每组在原始历史中的起始索引：
//   - assistant(含 ToolCalls) + 紧随其后与之对应的所有 tool 结果 → 绑定为同一组；
//   - user / 普通 assistant → 各自成组；
//   - 意外出现的前置孤儿 tool 消息会被直接过滤，防止发给 API 触发 HTTP 400。
func splitIndexedGroups(msgs []llm.Message, baseIndex int) []indexedGroup {
	var groups []indexedGroup
	for i := 0; i < len(msgs); {
		msg := msgs[i]
		if msg.Role == llm.RoleTool {
			// 孤儿 tool 消息没有前置 assistant(tool_calls)，跳过以保护协议合法性。
			i++
			continue
		}
		if msg.Role == llm.RoleAssistant && len(msg.ToolCalls) > 0 {
			expected := make(map[string]struct{}, len(msg.ToolCalls))
			for _, tc := range msg.ToolCalls {
				if tc.ID != "" {
					expected[tc.ID] = struct{}{}
				}
			}
			group := []llm.Message{msg}
			j := i + 1
			for j < len(msgs) && msgs[j].Role == llm.RoleTool {
				if _, ok := expected[msgs[j].ToolCallID]; ok || len(expected) == 0 {
					group = append(group, msgs[j])
				}
				j++
			}
			groups = append(groups, indexedGroup{startIndex: baseIndex + i, messages: group})
			i = j
			continue
		}
		groups = append(groups, indexedGroup{startIndex: baseIndex + i, messages: []llm.Message{msg}})
		i++
	}
	return groups
}

// selectRecentGroups 按预算从最新原子组向前选取，保证顺序不变且至少保留最新 1 组。
func selectRecentGroups(groups []indexedGroup, maxChars int) []indexedGroup {
	if len(groups) == 0 || maxChars < 0 {
		return groups
	}

	used := 0
	startIdx := len(groups)
	for i := len(groups) - 1; i >= 0; i-- {
		size := groupChars(groups[i].messages)
		// 永远至少保留最新 1 组，避免单组超预算时把消息列表删空。
		if i < len(groups)-1 && used+size > maxChars {
			break
		}
		used += size
		startIdx = i
	}
	return groups[startIdx:]
}

func groupChars(group []llm.Message) int {
	total := 0
	for _, msg := range group {
		total += messageChars(msg)
	}
	return total
}

func messageChars(msg llm.Message) int {
	n := len([]rune(msg.Content)) + len([]rune(msg.Name)) + len([]rune(msg.ToolCallID))
	for _, tc := range msg.ToolCalls {
		n += len([]rune(tc.ID)) + len([]rune(tc.Function.Name)) + len([]rune(tc.Function.Arguments))
	}
	return n
}

func cloneMessage(msg llm.Message) llm.Message {
	cp := msg
	if len(msg.ToolCalls) > 0 {
		cp.ToolCalls = make([]llm.ToolCall, len(msg.ToolCalls))
		copy(cp.ToolCalls, msg.ToolCalls)
	}
	return cp
}
