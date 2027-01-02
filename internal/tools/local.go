package tools

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

// LocalExecutor 使用宿主机工作目录，不提供沙箱隔离。
type LocalExecutor struct{ workDir string }

func NewLocalExecutor(workDir string) (*LocalExecutor, error) {
	// 空路径由 filepath.Abs 解析为当前目录，只在初始化时解析一次。
	wd, err := filepath.Abs(strings.TrimSpace(workDir))
	if err != nil {
		return nil, fmt.Errorf("tools: resolve workdir %q: %w", workDir, err)
	}
	return &LocalExecutor{workDir: wd}, nil
}

func (e *LocalExecutor) resolvePath(target string) (string, error) {
	target = strings.TrimSpace(target)
	if target == "" {
		return "", fmt.Errorf("path is required")
	}
	if filepath.IsAbs(target) {
		return filepath.Clean(target), nil
	}
	return filepath.Join(e.workDir, target), nil
}

func (e *LocalExecutor) ReadFile(ctx context.Context, path string) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	fullPath, err := e.resolvePath(path)
	if err != nil {
		return nil, err
	}
	info, err := os.Stat(fullPath)
	if err != nil {
		return nil, err
	}
	if info.IsDir() {
		return nil, ErrIsDirectory
	}
	return os.ReadFile(fullPath)
}

func (e *LocalExecutor) WriteFile(ctx context.Context, path string, data []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	fullPath, err := e.resolvePath(path)
	if err != nil {
		return err
	}
	if info, err := os.Stat(fullPath); err == nil && info.IsDir() {
		return ErrIsDirectory
	}
	if err := os.MkdirAll(filepath.Dir(fullPath), 0o755); err != nil {
		return &os.PathError{Op: "mkdir", Path: fullPath, Err: err}
	}
	return os.WriteFile(fullPath, data, 0o644)
}

func (e *LocalExecutor) RunShell(ctx context.Context, command string) (ShellResult, error) {
	cmd := exec.CommandContext(ctx, "sh", "-c", command)
	cmd.Dir = e.workDir
	// 创建独立进程组并在取消/超时时杀死整个进程组，防止后台子进程残留。
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		err := syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		if errors.Is(err, syscall.ESRCH) {
			return nil
		}
		return err
	}
	cmd.WaitDelay = 500 * time.Millisecond

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	runErr := cmd.Run()

	result := ShellResult{Stdout: stdout.String(), Stderr: stderr.String(), ExitCode: -1}
	if ctx.Err() != nil {
		return result, ctx.Err()
	}
	var exitErr *exec.ExitError
	if errors.As(runErr, &exitErr) {
		result.ExitCode = exitErr.ExitCode()
		return result, nil
	}
	if runErr != nil {
		return result, runErr
	}
	result.ExitCode = 0
	return result, nil
}
