package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"syscall"
	"time"
)

const (
	defaultShellTimeoutSec = 30
	maxShellTimeoutSec     = 120
)

// RunShellTool 在固定工作目录下执行 Shell 命令，使用独立进程组防止超时后子进程残留。
type RunShellTool struct {
	workDir        string
	defaultTimeout time.Duration // 仅用于覆盖默认超时（零值时使用 30s）
}

// NewRunShellTool 创建绑定指定工作目录的 run_shell 工具。
func NewRunShellTool(workDir string) *RunShellTool {
	return &RunShellTool{workDir: workDir}
}

func (t *RunShellTool) Definition() Definition {
	return Definition{
		Name:        "run_shell",
		Description: "Execute a shell command via 'sh -c' in the working directory. Captures exit_code, stdout, and stderr. Timeout defaults to 30s (max 120s).",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"command": map[string]any{
					"type":        "string",
					"description": "Shell command to execute.",
				},
				"timeout_sec": map[string]any{
					"type":        "integer",
					"description": "Optional timeout in seconds (default 30, max 120).",
				},
			},
			"required": []string{"command"},
		},
	}
}

type runShellArgs struct {
	Command    string `json:"command"`
	TimeoutSec *int   `json:"timeout_sec,omitempty"`
}

func (t *RunShellTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}

	var args runShellArgs
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if strings.TrimSpace(args.Command) == "" {
		return "", fmt.Errorf("command is required")
	}

	timeout := t.resolveTimeout(args.TimeoutSec)
	cmdCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	cmd := exec.CommandContext(cmdCtx, "sh", "-c", args.Command)
	cmd.Dir = t.workDir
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

	// 若是父级 ctx 被整体取消或总超时，向上返回让 Harness 生命周期守卫终止循环。
	if ctx.Err() != nil {
		return "", ctx.Err()
	}

	if errors.Is(cmdCtx.Err(), context.DeadlineExceeded) {
		out := formatShellOutput(-1, stdout.String(), stderr.String(),
			fmt.Sprintf("command timed out after %s", timeout))
		return out, fmt.Errorf("command timed out after %s", timeout)
	}

	if runErr != nil {
		var exitErr *exec.ExitError
		if errors.As(runErr, &exitErr) {
			code := exitErr.ExitCode()
			out := formatShellOutput(code, stdout.String(), stderr.String(), "")
			return out, fmt.Errorf("command exited with code %d", code)
		}
		out := formatShellOutput(-1, stdout.String(), stderr.String(), runErr.Error())
		return out, fmt.Errorf("execute command: %w", runErr)
	}

	return formatShellOutput(0, stdout.String(), stderr.String(), ""), nil
}

func (t *RunShellTool) resolveTimeout(timeoutSec *int) time.Duration {
	if timeoutSec != nil && *timeoutSec > 0 {
		sec := *timeoutSec
		if sec > maxShellTimeoutSec {
			sec = maxShellTimeoutSec
		}
		return time.Duration(sec) * time.Second
	}
	if t.defaultTimeout > 0 {
		return t.defaultTimeout
	}
	return defaultShellTimeoutSec * time.Second
}

func formatShellOutput(exitCode int, stdout, stderr, note string) string {
	var b strings.Builder
	if note != "" {
		fmt.Fprintf(&b, "status: %s\n", note)
	}
	fmt.Fprintf(&b, "exit_code: %d\n", exitCode)
	b.WriteString("stdout:\n")
	if stdout != "" {
		b.WriteString(stdout)
		if !strings.HasSuffix(stdout, "\n") {
			b.WriteByte('\n')
		}
	}
	b.WriteString("stderr:\n")
	if stderr != "" {
		b.WriteString(stderr)
		if !strings.HasSuffix(stderr, "\n") {
			b.WriteByte('\n')
		}
	}
	return strings.TrimRight(b.String(), "\n")
}
