package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func testLocalExecutor(t *testing.T, dir string) *LocalExecutor {
	t.Helper()
	e, err := NewLocalExecutor(dir)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func TestLocalExecutorKeepsInitialDirectory(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	e := testLocalExecutor(t, "")
	t.Chdir(t.TempDir())
	if err := e.WriteFile(t.Context(), "sample.txt", []byte("ok")); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "sample.txt"))
	if err != nil || string(data) != "ok" {
		t.Fatalf("initial directory: got %q, err=%v", data, err)
	}
}

func TestRegisterBuiltins(t *testing.T) {
	dir := t.TempDir()
	reg, err := NewDefaultRegistry(dir)
	if err != nil {
		t.Fatalf("NewDefaultRegistry: %v", err)
	}

	got := reg.Names()
	want := []string{"read_file", "run_shell", "write_file"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("Names() = %v, want %v", got, want)
	}
}

func TestReadFileFullAndPagination(t *testing.T) {
	dir := t.TempDir()
	content := "line1\nline2\nline3\nline4\nline5\n"
	if err := os.WriteFile(filepath.Join(dir, "sample.txt"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}

	tool := &ReadFileTool{executor: testLocalExecutor(t, dir)}

	// 1. 不传分页参数时读取全文，带总行数与行号。
	full, err := tool.Execute(t.Context(), json.RawMessage(`{"path":"sample.txt"}`))
	if err != nil {
		t.Fatalf("full read err: %v", err)
	}
	wantFull := "[file: sample.txt | lines 1-5 of 5]\n1: line1\n2: line2\n3: line3\n4: line4\n5: line5"
	if full != wantFull {
		t.Fatalf("full read = %q, want %q", full, wantFull)
	}

	// 2. 按 offset_line + limit_lines 分页读取并标注行范围、行号与总行数。
	paged, err := tool.Execute(t.Context(), json.RawMessage(`{"path":"sample.txt","offset_line":2,"limit_lines":2}`))
	if err != nil {
		t.Fatalf("paged read err: %v", err)
	}
	wantPaged := "[file: sample.txt | lines 2-3 of 5]\n2: line2\n3: line3"
	if paged != wantPaged {
		t.Fatalf("paged = %q, want %q", paged, wantPaged)
	}

	// 3. offset 超出总行数时返回可引导纠偏的错误。
	if _, err := tool.Execute(t.Context(), json.RawMessage(`{"path":"sample.txt","offset_line":10}`)); err == nil || !strings.Contains(err.Error(), "exceeds total_lines=5") {
		t.Fatalf("expected actionable out-of-range error, got: %v", err)
	}

	// 4. 文件不存在时返回含完整路径与排查提示的错误。
	if _, err := tool.Execute(t.Context(), json.RawMessage(`{"path":"missing.txt"}`)); err == nil || !strings.Contains(err.Error(), "not found") || !strings.Contains(err.Error(), "run_shell") {
		t.Fatalf("expected actionable not-found error, got: %v", err)
	}

	// 5. 传入目录时提示改用 run_shell。
	if err := os.Mkdir(filepath.Join(dir, "subdir"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := tool.Execute(t.Context(), json.RawMessage(`{"path":"subdir"}`)); err == nil || !strings.Contains(err.Error(), "directory") || !strings.Contains(err.Error(), "run_shell") {
		t.Fatalf("expected actionable directory error, got: %v", err)
	}
}

func TestWriteFileAutoCreateParentDirs(t *testing.T) {
	dir := t.TempDir()
	tool := &WriteFileTool{executor: testLocalExecutor(t, dir)}

	payload := "package demo\n\nfunc Hi() string { return \"hi\" }\n"
	args, _ := json.Marshal(map[string]any{
		"path":    "nested/deep/demo.go",
		"content": payload,
	})

	out, err := tool.Execute(t.Context(), args)
	if err != nil {
		t.Fatalf("write_file err: %v", err)
	}
	wantConfirm := fmt.Sprintf("wrote %d bytes (3 lines) to nested/deep/demo.go", len(payload))
	if out != wantConfirm {
		t.Fatalf("confirm = %q, want %q", out, wantConfirm)
	}
	if strings.Contains(out, "package demo") {
		t.Fatalf("write_file should not echo full content: %q", out)
	}

	gotBytes, err := os.ReadFile(filepath.Join(dir, "nested", "deep", "demo.go"))
	if err != nil {
		t.Fatalf("read written file: %v", err)
	}
	if string(gotBytes) != payload {
		t.Fatalf("file content = %q, want %q", string(gotBytes), payload)
	}

	// 缺少 content 字段应报错。
	if _, err := tool.Execute(t.Context(), json.RawMessage(`{"path":"a.txt"}`)); err == nil || !strings.Contains(err.Error(), "content is required") {
		t.Fatalf("expected error when content is missing, got: %v", err)
	}

	// 目标是已有目录时应返回清晰纠偏提示。
	if _, err := tool.Execute(t.Context(), json.RawMessage(`{"path":"nested/deep","content":"x"}`)); err == nil || !strings.Contains(err.Error(), "existing directory") {
		t.Fatalf("expected directory target error, got: %v", err)
	}
}

func TestRunShellStdoutStderrAndNonZeroExit(t *testing.T) {
	dir := t.TempDir()
	tool := &RunShellTool{executor: testLocalExecutor(t, dir)}

	// 1. 正常退出且工作目录生效。
	out, err := tool.Execute(t.Context(), json.RawMessage(`{"command":"pwd && echo out_ok && echo err_note >&2"}`))
	if err != nil {
		t.Fatalf("unexpected err: %v (out=%q)", err, out)
	}
	if !strings.Contains(out, "exit_code: 0") || !strings.Contains(out, "out_ok") || !strings.Contains(out, "err_note") {
		t.Fatalf("unexpected output: %q", out)
	}

	// 2. 只有 stdout 时省略空 stderr 段，减少噪音。
	cleanOut, err := tool.Execute(t.Context(), json.RawMessage(`{"command":"echo only_stdout"}`))
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if strings.Contains(cleanOut, "stderr:") {
		t.Fatalf("expected empty stderr section to be omitted, got: %q", cleanOut)
	}

	// 3. 非零退出码：同时返回结构化输出（含 exit_code/stdout/stderr）与非空 error。
	out, err = tool.Execute(t.Context(), json.RawMessage(`{"command":"echo partial_out; echo boom_err >&2; exit 7"}`))
	if err == nil {
		t.Fatal("expected error for non-zero exit code")
	}
	if !strings.Contains(out, "exit_code: 7") || !strings.Contains(out, "partial_out") || !strings.Contains(out, "boom_err") {
		t.Fatalf("non-zero output missing details: %q", out)
	}

	// 4. 非法 timeout_sec（<=0 或 >120）应明确报错，不再静默忽略。
	if _, err := tool.Execute(t.Context(), json.RawMessage(`{"command":"echo hi","timeout_sec":0}`)); err == nil || !strings.Contains(err.Error(), "between 1 and 120") {
		t.Fatalf("expected timeout_sec=0 validation error, got: %v", err)
	}
	if _, err := tool.Execute(t.Context(), json.RawMessage(`{"command":"echo hi","timeout_sec":500}`)); err == nil || !strings.Contains(err.Error(), "between 1 and 120") {
		t.Fatalf("expected timeout_sec=500 validation error, got: %v", err)
	}

	// 5. 命令不存在（127）应附带自纠偏提示。
	notFoundOut, err := tool.Execute(t.Context(), json.RawMessage(`{"command":"definitely_no_such_cmd_xyz"}`))
	if err == nil || !strings.Contains(notFoundOut, "command not found") {
		t.Fatalf("expected exit 127 hint, out=%q err=%v", notFoundOut, err)
	}
}

func TestRunShellTimeoutKillsProcessGroup(t *testing.T) {
	dir := t.TempDir()
	tool := &RunShellTool{executor: testLocalExecutor(t, dir)}
	tool.defaultTimeout = 250 * time.Millisecond

	pidFile := filepath.Join(dir, "child.pid")
	cmd := fmt.Sprintf("sleep 30 & echo $! > %q; wait", pidFile)
	args, _ := json.Marshal(map[string]any{"command": cmd})

	out, err := tool.Execute(context.Background(), args)
	if err == nil {
		t.Fatal("expected timeout error")
	}
	if !strings.Contains(out, "timed out") || !strings.Contains(out, "exit_code: -1") {
		t.Fatalf("unexpected timeout output: %q", out)
	}

	rawPID, readErr := os.ReadFile(pidFile)
	if readErr != nil {
		t.Fatalf("expected child pid file to be written: %v", readErr)
	}
	pid, convErr := strconv.Atoi(strings.TrimSpace(string(rawPID)))
	if convErr != nil || pid <= 0 {
		t.Fatalf("invalid child pid %q: %v", string(rawPID), convErr)
	}

	// 等待内核回收被 SIGKILL 杀死的进程组子进程，验证不存在残留进程。
	deadline := time.Now().Add(1 * time.Second)
	for time.Now().Before(deadline) {
		if killErr := syscall.Kill(pid, 0); killErr == syscall.ESRCH {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	// 如果依然存活则清理并报错。
	_ = syscall.Kill(pid, syscall.SIGKILL)
	t.Fatalf("background child process %d still alive after process-group timeout kill", pid)
}
