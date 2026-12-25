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
		Description: "Execute a non-interactive shell command via 'sh -c' in the configured working directory. Do not run interactive programs (e.g. vim, top, commands waiting for stdin). Prefer read_file/write_file for normal file reads and edits. Captures exit_code and non-empty stdout/stderr. Timeout defaults to 30s (valid range: 1-120s).",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"command": map[string]any{
					"type":        "string",
					"description": "Non-empty shell command to execute (e.g. \"go test ./...\").",
				},
				"timeout_sec": map[string]any{
					"type":        "integer",
					"minimum":     1,
					"maximum":     maxShellTimeoutSec,
					"description": "Optional timeout in seconds (1-120, default 30).",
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
		return "", fmt.Errorf("invalid arguments for run_shell: %w. Expected JSON object with required \"command\" (non-empty string) and optional \"timeout_sec\" (int 1-%d)", err, maxShellTimeoutSec)
	}
	if strings.TrimSpace(args.Command) == "" {
		return "", fmt.Errorf("command is required for run_shell. Pass a non-empty shell command string (e.g. \"go test ./...\")")
	}

	timeout, err := t.resolveTimeout(args.TimeoutSec)
	if err != nil {
		return "", err
	}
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
		note := fmt.Sprintf("command timed out after %s; check for interactive prompts/hanging processes, split the command, or retry with a larger timeout_sec (up to %ds)", timeout, maxShellTimeoutSec)
		out := formatShellOutput(-1, stdout.String(), stderr.String(), note)
		return out, fmt.Errorf("command timed out after %s", timeout)
	}

	if runErr != nil {
		var exitErr *exec.ExitError
		if errors.As(runErr, &exitErr) {
			code := exitErr.ExitCode()
			note := shellExitHint(code, stderr.String())
			out := formatShellOutput(code, stdout.String(), stderr.String(), note)
			return out, fmt.Errorf("command exited with code %d", code)
		}
		out := formatShellOutput(-1, stdout.String(), stderr.String(), runErr.Error())
		return out, fmt.Errorf("execute command: %w", runErr)
	}

	return formatShellOutput(0, stdout.String(), stderr.String(), ""), nil
}

func (t *RunShellTool) resolveTimeout(timeoutSec *int) (time.Duration, error) {
	if timeoutSec != nil {
		sec := *timeoutSec
		if sec < 1 || sec > maxShellTimeoutSec {
			return 0, fmt.Errorf("timeout_sec must be between 1 and %d seconds, got %d. Retry with a value in 1..%d or omit it for the %ds default", maxShellTimeoutSec, sec, maxShellTimeoutSec, defaultShellTimeoutSec)
		}
		return time.Duration(sec) * time.Second, nil
	}
	if t.defaultTimeout > 0 {
		return t.defaultTimeout, nil
	}
	return defaultShellTimeoutSec * time.Second, nil
}

func shellExitHint(code int, stderr string) string {
	switch code {
	case 127:
		return "command not found (exit 127); verify the binary name or PATH before retrying"
	case 126:
		return "permission denied or command not executable (exit 126); check permissions and do not blindly retry"
	}
	if strings.Contains(strings.ToLower(stderr), "permission denied") {
		return "permission denied; check file/command permissions or inform the user"
	}
	return ""
}

func formatShellOutput(exitCode int, stdout, stderr, note string) string {
	var b strings.Builder
	if note != "" {
		fmt.Fprintf(&b, "status: %s\n", note)
	}
	fmt.Fprintf(&b, "exit_code: %d\n", exitCode)
	if stdout == "" && stderr == "" {
		b.WriteString("(no output)")
		return b.String()
	}
	if stdout != "" {
		b.WriteString("stdout:\n")
		b.WriteString(stdout)
		if !strings.HasSuffix(stdout, "\n") {
			b.WriteByte('\n')
		}
	}
	if stderr != "" {
		b.WriteString("stderr:\n")
		b.WriteString(stderr)
		if !strings.HasSuffix(stderr, "\n") {
			b.WriteByte('\n')
		}
	}
	return strings.TrimRight(b.String(), "\n")
}
