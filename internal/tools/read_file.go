package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// ReadFileTool 读取工作区内文件内容，支持全文读取或按行分页读取。
type ReadFileTool struct {
	workDir string
}

// NewReadFileTool 创建绑定指定工作目录的 read_file 工具。
func NewReadFileTool(workDir string) *ReadFileTool {
	return &ReadFileTool{workDir: workDir}
}

func (t *ReadFileTool) Definition() Definition {
	return Definition{
		Name:        "read_file",
		Description: "Read a UTF-8 text file relative to the configured working directory (or an absolute path). Do not pass a directory—use run_shell (e.g. ls) to list directories. For large files, paginate with 1-based offset_line and limit_lines (e.g. offset_line=1, limit_lines=200). Returns numbered lines with total line count; oversized outputs are truncated.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{
					"type":        "string",
					"description": "File path to read (relative to the working directory or absolute). Must point to a file, not a directory.",
				},
				"offset_line": map[string]any{
					"type":        "integer",
					"minimum":     1,
					"description": "Optional 1-based starting line number (>= 1). Defaults to 1.",
				},
				"limit_lines": map[string]any{
					"type":        "integer",
					"minimum":     1,
					"description": "Optional maximum number of lines to return (>= 1). Omit to read through end of file.",
				},
			},
			"required": []string{"path"},
		},
	}
}

type readFileArgs struct {
	Path       string `json:"path"`
	OffsetLine *int   `json:"offset_line,omitempty"`
	LimitLines *int   `json:"limit_lines,omitempty"`
}

func (t *ReadFileTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}

	var args readFileArgs
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments for read_file: %w. Expected JSON object with required \"path\" (string) and optional 1-based \"offset_line\" (>= 1), \"limit_lines\" (>= 1)", err)
	}
	if args.OffsetLine != nil && *args.OffsetLine <= 0 {
		return "", fmt.Errorf("offset_line must be >= 1 (1-based), got %d. Use offset_line=1 to start from the first line", *args.OffsetLine)
	}
	if args.LimitLines != nil && *args.LimitLines <= 0 {
		return "", fmt.Errorf("limit_lines must be >= 1, got %d. Pass a positive count (e.g. limit_lines=200) or omit it", *args.LimitLines)
	}

	fullPath, err := resolvePath(t.workDir, args.Path)
	if err != nil {
		return "", fmt.Errorf("read_file: %w. Provide a non-empty file path relative to the working directory", err)
	}

	info, err := os.Stat(fullPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			parent := filepath.Dir(args.Path)
			return "", fmt.Errorf("file %q not found (resolved to %q). Check the path or run_shell with \"ls -la %s\" to inspect the directory", args.Path, fullPath, parent)
		}
		if errors.Is(err, os.ErrPermission) {
			return "", fmt.Errorf("permission denied accessing %q (%q). Do not retry the same path; check permissions or inform the user", args.Path, fullPath)
		}
		return "", fmt.Errorf("stat %q: %w", args.Path, err)
	}
	if info.IsDir() {
		return "", fmt.Errorf("%q is a directory, not a file. Use run_shell (e.g. \"ls -la %s\") to list directory contents", args.Path, args.Path)
	}

	data, err := os.ReadFile(fullPath)
	if err != nil {
		if errors.Is(err, os.ErrPermission) {
			return "", fmt.Errorf("permission denied reading %q (%q). Do not retry the same path; check file permissions or inform the user", args.Path, fullPath)
		}
		return "", fmt.Errorf("read %q: %w", args.Path, err)
	}

	lines := splitLines(string(data))
	totalLines := len(lines)
	if totalLines == 0 {
		return fmt.Sprintf("[file: %s | lines 0-0 of 0]\n", args.Path), nil
	}

	start := 1
	if args.OffsetLine != nil {
		start = *args.OffsetLine
	}
	if start > totalLines {
		return "", fmt.Errorf("offset_line=%d exceeds total_lines=%d for %q. Retry with offset_line between 1 and %d", start, totalLines, args.Path, totalLines)
	}

	end := totalLines
	if args.LimitLines != nil {
		if candidate := start + *args.LimitLines - 1; candidate < end {
			end = candidate
		}
	}

	var b strings.Builder
	fmt.Fprintf(&b, "[file: %s | lines %d-%d of %d]\n", args.Path, start, end, totalLines)
	for i := start; i <= end; i++ {
		if i > start {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "%d: %s", i, lines[i-1])
	}
	return b.String(), nil
}

func splitLines(content string) []string {
	if content == "" {
		return nil
	}
	trimmed := strings.TrimSuffix(content, "\n")
	lines := strings.Split(trimmed, "\n")
	for i, line := range lines {
		lines[i] = strings.TrimSuffix(line, "\r")
	}
	return lines
}
