package tools

import (
	"context"
	"strings"
	"testing"
)

type fakeExecutor struct {
	path, content, command string
	hasDeadline            bool
}

func (e *fakeExecutor) ReadFile(_ context.Context, path string) ([]byte, error) {
	e.path = path
	return []byte("one\ntwo\nthree"), nil
}

func (e *fakeExecutor) WriteFile(_ context.Context, path string, data []byte) error {
	e.path, e.content = path, string(data)
	return nil
}

func (e *fakeExecutor) RunShell(ctx context.Context, command string) (ShellResult, error) {
	e.command = command
	_, e.hasDeadline = ctx.Deadline()
	return ShellResult{ExitCode: 7, Stdout: "partial", Stderr: "failed"}, nil
}

func TestInjectedExecutor(t *testing.T) {
	r := NewRegistry()
	e := &fakeExecutor{}
	if err := RegisterWithExecutor(r, e); err != nil {
		t.Fatal(err)
	}
	read, _ := r.Get("read_file")
	if _, err := read.Execute(t.Context(), []byte(`{"path":"skip","offset_line":0}`)); err == nil || e.path != "" {
		t.Fatal("invalid arguments must stop before execution")
	}
	out, err := read.Execute(t.Context(), []byte(`{"path":"virtual","offset_line":2,"limit_lines":1}`))
	if err != nil || e.path != "virtual" || out != "[file: virtual | lines 2-2 of 3]\n2: two" {
		t.Fatalf("read: %q %v", out, err)
	}

	write, _ := r.Get("write_file")
	out, err = write.Execute(t.Context(), []byte(`{"path":"copy","content":"two"}`))
	if err != nil || e.path != "copy" || e.content != "two" || out != "wrote 3 bytes (1 lines) to copy" {
		t.Fatalf("write: %q %v", out, err)
	}

	shell, _ := r.Get("run_shell")
	out, err = shell.Execute(t.Context(), []byte(`{"command":"virtual-command"}`))
	if err == nil || !strings.Contains(err.Error(), "code 7") || e.command != "virtual-command" || !e.hasDeadline || out != "exit_code: 7\nstdout:\npartial\nstderr:\nfailed" {
		t.Fatalf("shell: %q %v", out, err)
	}
}
