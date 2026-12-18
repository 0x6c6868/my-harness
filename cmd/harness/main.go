package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/0x6c6868/my-harness/internal/config"
	"github.com/0x6c6868/my-harness/internal/llm"
)

func main() {
	demoTool := flag.Bool("demo-tool", false, "attach a sample tool schema to verify tool_calls parsing")
	debug := flag.Bool("debug", false, "print formatted HTTP request and raw response JSON to stderr")
	flag.Parse()

	prompt := strings.TrimSpace(strings.Join(flag.Args(), " "))
	if prompt == "" {
		fmt.Fprintln(os.Stderr, "Usage: harness [--debug] [--demo-tool] <prompt>")
		os.Exit(2)
	}

	cfg := config.FromEnv()
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "configuration error: %v\n", err)
		os.Exit(1)
	}

	client, err := llm.NewClient(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "init llm client: %v\n", err)
		os.Exit(1)
	}
	if *debug {
		if oc, ok := client.(*llm.OpenAIClient); ok {
			oc.SetDebugOutput(os.Stderr)
		}
	}

	req := llm.ChatRequest{
		Model:       cfg.Model,
		Temperature: cfg.Temperature,
		Messages: []llm.Message{
			{Role: llm.RoleSystem, Content: "You are a concise, helpful engineering assistant."},
			{Role: llm.RoleUser, Content: prompt},
		},
	}
	if *demoTool {
		req.Tools = []llm.ToolSpec{{
			Type: "function",
			Function: llm.FunctionToolSpec{
				Name:        "get_weather",
				Description: "Get current weather for a given city.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"city": map[string]any{
							"type":        "string",
							"description": "City name, e.g. Shanghai",
						},
					},
					"required": []string{"city"},
				},
			},
		}}
	}

	ctx, cancel := context.WithTimeout(context.Background(), cfg.Timeout)
	defer cancel()

	resp, err := client.Chat(ctx, req)
	if err != nil {
		fmt.Fprintf(os.Stderr, "chat error: %v\n", err)
		os.Exit(1)
	}

	if resp.Message.Content != "" {
		fmt.Println(resp.Message.Content)
	}
	for _, tc := range resp.Message.ToolCalls {
		fmt.Printf("[tool_call] id=%s name=%s args=%s\n", tc.ID, tc.Function.Name, tc.Function.Arguments)
	}
	fmt.Printf("\n--- finish=%s | tokens: prompt=%d completion=%d total=%d ---\n",
		resp.FinishReason, resp.Usage.PromptTokens, resp.Usage.CompletionTokens, resp.Usage.TotalTokens)
}
