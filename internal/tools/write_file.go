package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// WriteFileTool 将完整内容写入目标文件，自动创建缺失父目录，并返回简洁确认信息。
type WriteFileTool struct {
	workDir string
}

// NewWriteFileTool 创建绑定指定工作目录的 write_file 工具。
func NewWriteFileTool(workDir string) *WriteFileTool {
	return &WriteFileTool{workDir: workDir}
}

func (t *WriteFileTool) Definition() Definition {
	return Definition{
		Name:        "write_file",
		Description: "Write full content to a file, creating any missing parent directories automatically. Relative paths are resolved against the working directory.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{
					"type":        "string",
					"description": "Destination file path (relative to working directory or absolute).",
				},
				"content": map[string]any{
					"type":        "string",
					"description": "Complete text content to write to the file.",
				},
			},
			"required": []string{"path", "content"},
		},
	}
}

type writeFileArgs struct {
	Path    string  `json:"path"`
	Content *string `json:"content"`
}

func (t *WriteFileTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}

	var args writeFileArgs
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if args.Content == nil {
		return "", fmt.Errorf("content is required")
	}

	fullPath, err := resolvePath(t.workDir, args.Path)
	if err != nil {
		return "", err
	}

	if err := os.MkdirAll(filepath.Dir(fullPath), 0o755); err != nil {
		return "", fmt.Errorf("create parent directory for %q: %w", args.Path, err)
	}

	data := []byte(*args.Content)
	if err := os.WriteFile(fullPath, data, 0o644); err != nil {
		return "", fmt.Errorf("write %q: %w", args.Path, err)
	}

	return fmt.Sprintf("wrote %d bytes to %s", len(data), args.Path), nil
}
