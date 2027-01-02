package tools

import (
	"context"
	"errors"
	"io/fs"
)

// Executor 接收工具解析后的参数。路径相对于执行端工作目录，超时由 ctx 传递。
type Executor interface {
	ReadFile(ctx context.Context, path string) ([]byte, error)
	WriteFile(ctx context.Context, path string, data []byte) error
	// 非零退出码属于命令结果。启动失败、取消或超时返回错误，并保留已有输出。
	RunShell(ctx context.Context, command string) (ShellResult, error)
}

type ShellResult struct {
	ExitCode       int
	Stdout, Stderr string
}

var ErrIsDirectory = errors.New("target is a directory")

func fileErrorDetails(path string, err error) (string, string) {
	var pe *fs.PathError
	if errors.As(err, &pe) {
		return pe.Path, pe.Op
	}
	return path, ""
}
