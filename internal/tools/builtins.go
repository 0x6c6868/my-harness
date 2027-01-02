package tools

import "fmt"

// RegisterWithExecutor 让三个内置工具共用同一个执行环境。
func RegisterWithExecutor(r *Registry, executor Executor) error {
	if r == nil || executor == nil {
		return fmt.Errorf("tools: registry and executor are required")
	}
	builtins := []Tool{
		&ReadFileTool{executor: executor},
		&WriteFileTool{executor: executor},
		&RunShellTool{executor: executor},
	}
	for _, t := range builtins {
		if err := r.Register(t); err != nil {
			return err
		}
	}
	return nil
}

// NewDefaultRegistry 创建一个已注册全部内置工具的 Registry。
func NewDefaultRegistry(workDir string) (*Registry, error) {
	executor, err := NewLocalExecutor(workDir)
	if err != nil {
		return nil, err
	}
	r := NewRegistry()
	if err := RegisterWithExecutor(r, executor); err != nil {
		return nil, err
	}
	return r, nil
}
