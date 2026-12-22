package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"

	"github.com/0x6c6868/my-harness/internal/llm"
)

// Definition 描述工具的静态能力说明书（启动注册或 MCP tools/list 发现后使用）。
type Definition struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// Tool 定义所有内置工具和外部扩展工具必须实现的最小契约。
type Tool interface {
	Definition() Definition
	Execute(ctx context.Context, args json.RawMessage) (string, error)
}

// Registry 管理已注册的工具集合，并保证导出给 LLM 的工具顺序确定（利于 Prompt Cache）。
type Registry struct {
	items map[string]Tool
}

// NewRegistry 创建一个空工具注册表。
func NewRegistry() *Registry {
	return &Registry{items: make(map[string]Tool)}
}

// Register 注册一个工具；若名称为空或重复注册则返回错误。
func (r *Registry) Register(t Tool) error {
	if t == nil {
		return fmt.Errorf("tools: cannot register nil tool")
	}
	name := t.Definition().Name
	if name == "" {
		return fmt.Errorf("tools: tool name cannot be empty")
	}
	if _, exists := r.items[name]; exists {
		return fmt.Errorf("tools: duplicate tool %q", name)
	}
	r.items[name] = t
	return nil
}

// Get 按名称查找工具。
func (r *Registry) Get(name string) (Tool, bool) {
	t, ok := r.items[name]
	return t, ok
}

// Names 按字典序返回所有已注册工具名称。
func (r *Registry) Names() []string {
	if r == nil {
		return nil
	}
	names := make([]string, 0, len(r.items))
	for name := range r.items {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// Specs 按字典序导出全部工具声明，确保发给 LLM 的 tools 前缀稳定。
func (r *Registry) Specs() []llm.ToolSpec {
	names := r.Names()

	specs := make([]llm.ToolSpec, 0, len(names))
	for _, name := range names {
		def := r.items[name].Definition()
		specs = append(specs, llm.ToolSpec{
			Type: "function",
			Function: llm.FunctionToolSpec{
				Name:        def.Name,
				Description: def.Description,
				Parameters:  def.Parameters,
			},
		})
	}
	return specs
}
