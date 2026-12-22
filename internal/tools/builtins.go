package tools

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// RegisterBuiltins 将 v0.1 三个内置工具（read_file、write_file、run_shell）一键注册到 Registry。
// workDir 为空时默认使用当前进程工作目录。
func RegisterBuiltins(r *Registry, workDir string) error {
	if r == nil {
		return fmt.Errorf("tools: registry is nil")
	}
	wd, err := normalizeWorkDir(workDir)
	if err != nil {
		return err
	}
	builtins := []Tool{
		NewReadFileTool(wd),
		NewWriteFileTool(wd),
		NewRunShellTool(wd),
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
	r := NewRegistry()
	if err := RegisterBuiltins(r, workDir); err != nil {
		return nil, err
	}
	return r, nil
}

func normalizeWorkDir(workDir string) (string, error) {
	workDir = strings.TrimSpace(workDir)
	if workDir == "" {
		wd, err := os.Getwd()
		if err != nil {
			return "", fmt.Errorf("tools: get working directory: %w", err)
		}
		return wd, nil
	}
	abs, err := filepath.Abs(workDir)
	if err != nil {
		return "", fmt.Errorf("tools: resolve workdir %q: %w", workDir, err)
	}
	return abs, nil
}

// resolvePath 基于工作目录解析相对路径；若目标已是绝对路径则直接规范化返回。
func resolvePath(workDir, target string) (string, error) {
	target = strings.TrimSpace(target)
	if target == "" {
		return "", fmt.Errorf("path is required")
	}
	if filepath.IsAbs(target) {
		return filepath.Clean(target), nil
	}
	if strings.TrimSpace(workDir) == "" {
		var err error
		workDir, err = os.Getwd()
		if err != nil {
			return "", fmt.Errorf("get working directory: %w", err)
		}
	}
	return filepath.Join(workDir, target), nil
}
