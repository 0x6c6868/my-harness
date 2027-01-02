package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"strings"
)

// WriteFileTool 将完整内容写入目标文件，自动创建缺失父目录，并返回简洁确认信息。
type WriteFileTool struct {
	executor Executor
}

func (t *WriteFileTool) Definition() Definition {
	return Definition{
		Name:        "write_file",
		Description: "Write full UTF-8 text content to a file, creating missing parent directories automatically. Warning: this overwrites the entire existing file—always call read_file first when editing an existing file and pass the complete updated content (never a partial snippet). Target path must be a file, not a directory.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{
					"type":        "string",
					"description": "Destination file path (relative to the working directory or absolute). Must not be an existing directory.",
				},
				"content": map[string]any{
					"type":        "string",
					"description": "Complete text content to write (replaces entire file). Pass \"\" to write an empty file.",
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
		return "", fmt.Errorf("invalid arguments for write_file: %w. Expected JSON object with required \"path\" (string) and \"content\" (string)", err)
	}
	if args.Content == nil {
		return "", fmt.Errorf("content is required for write_file. Pass the complete file text (or \"\" for an empty file)")
	}

	if strings.TrimSpace(args.Path) == "" {
		return "", fmt.Errorf("write_file: path is required. Provide a non-empty file path relative to the working directory")
	}
	data := []byte(*args.Content)
	if err := t.executor.WriteFile(ctx, args.Path, data); err != nil {
		if errors.Is(err, ErrIsDirectory) {
			return "", fmt.Errorf("cannot write %q: target is an existing directory. Pass a file path inside that directory instead", args.Path)
		}

		fullPath, op := fileErrorDetails(args.Path, err)
		if op == "mkdir" {
			if errors.Is(err, fs.ErrPermission) {
				return "", fmt.Errorf("permission denied creating parent directory for %q (%q). Do not retry the same path; check permissions or inform the user", args.Path, fullPath)
			}
			return "", fmt.Errorf("create parent directory for %q: %w", args.Path, err)
		}

		if errors.Is(err, fs.ErrPermission) {
			return "", fmt.Errorf("permission denied writing %q (%q). Do not retry the same path; check file permissions or inform the user", args.Path, fullPath)
		}
		return "", fmt.Errorf("write %q: %w", args.Path, err)
	}

	return fmt.Sprintf("wrote %d bytes (%d lines) to %s", len(data), len(splitLines(*args.Content)), args.Path), nil
}
