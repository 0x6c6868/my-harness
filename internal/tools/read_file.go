package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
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
		Description: "Read a text file from disk. Relative paths are resolved against the working directory. Optionally specify 1-based offset_line and limit_lines to read a line range.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{
					"type":        "string",
					"description": "File path to read (relative to working directory or absolute).",
				},
				"offset_line": map[string]any{
					"type":        "integer",
					"description": "Optional 1-based starting line number.",
				},
				"limit_lines": map[string]any{
					"type":        "integer",
					"description": "Optional maximum number of lines to return.",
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
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if args.OffsetLine != nil && *args.OffsetLine <= 0 {
		return "", fmt.Errorf("offset_line must be >= 1, got %d", *args.OffsetLine)
	}
	if args.LimitLines != nil && *args.LimitLines <= 0 {
		return "", fmt.Errorf("limit_lines must be >= 1, got %d", *args.LimitLines)
	}

	fullPath, err := resolvePath(t.workDir, args.Path)
	if err != nil {
		return "", err
	}

	data, err := os.ReadFile(fullPath)
	if err != nil {
		return "", fmt.Errorf("read %q: %w", args.Path, err)
	}
	content := string(data)

	// 未传分页参数时直接返回全文，由 ctxmgr 在送入模型前负责超长截断兜底。
	if args.OffsetLine == nil && args.LimitLines == nil {
		return content, nil
	}

	lines := splitLines(content)
	totalLines := len(lines)
	if totalLines == 0 {
		return fmt.Sprintf("[file: %s | lines 0-0 of 0]\n", args.Path), nil
	}

	start := 1
	if args.OffsetLine != nil {
		start = *args.OffsetLine
	}
	if start > totalLines {
		return fmt.Sprintf("[file: %s | offset_line=%d exceeds total_lines=%d]", args.Path, start, totalLines), nil
	}

	end := totalLines
	if args.LimitLines != nil {
		if candidate := start + *args.LimitLines - 1; candidate < end {
			end = candidate
		}
	}

	slice := lines[start-1 : end]
	return fmt.Sprintf("[file: %s | lines %d-%d of %d]\n%s",
		args.Path, start, end, totalLines, strings.Join(slice, "\n")), nil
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
