package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/0x6c6868/my-harness/internal/config"
	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/loop"
)

type cliOptions struct {
	cfg      config.Config
	prompt   string
	demoTool bool
	debug    bool
}

func main() {
	opts := parseCLI()

	client, err := newLLMClient(opts.cfg, opts.debug)
	if err != nil {
		fmt.Fprintf(os.Stderr, "init llm client: %v\n", err)
		os.Exit(1)
	}

	req := buildRequest(opts)

	// 监听 Ctrl+C (SIGINT) 与 SIGTERM，中断时立即取消正在进行的请求并优雅退出。
	sigCtx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	// Day 3 单步占位：先验证生命周期守卫（MaxSteps/Timeout/Signal）；Day 5 接入多步工具循环。
	var resp llm.ChatResponse
	runRes, err := loop.RunWithLifecycle(sigCtx, loop.Options{
		MaxSteps: opts.cfg.MaxSteps,
		Timeout:  opts.cfg.Timeout,
	}, func(ctx context.Context, _ int) (bool, error) {
		var callErr error
		resp, callErr = client.Chat(ctx, req)
		if callErr != nil {
			return false, callErr
		}
		return true, nil
	})
	if err != nil {
		exitOnRunError(opts.cfg, runRes, err)
	}

	printResponse(runRes, resp)
}

func parseCLI() cliOptions {
	cfg := config.FromEnv()
	var opts cliOptions

	flag.BoolVar(&opts.demoTool, "demo-tool", false, "attach a sample tool schema to verify tool_calls parsing")
	flag.BoolVar(&opts.debug, "debug", false, "print formatted HTTP request and raw response JSON to stderr")
	flag.StringVar(&cfg.Model, "model", cfg.Model, "model name (overrides HARNESS_MODEL)")
	flag.Float64Var(&cfg.Temperature, "temperature", cfg.Temperature, "sampling temperature 0~2 (overrides HARNESS_TEMPERATURE)")
	flag.IntVar(&cfg.MaxSteps, "max-steps", cfg.MaxSteps, "maximum loop steps (overrides HARNESS_MAX_STEPS)")
	flag.DurationVar(&cfg.Timeout, "timeout", cfg.Timeout, "overall run timeout, e.g. 30s, 2m (overrides HARNESS_TIMEOUT)")
	flag.Parse()

	opts.prompt = strings.TrimSpace(strings.Join(flag.Args(), " "))
	if opts.prompt == "" {
		fmt.Fprintln(os.Stderr, "Usage: harness [--debug] [--demo-tool] [--model M] [--temperature T] [--max-steps N] [--timeout D] <prompt>")
		os.Exit(2)
	}
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "configuration error: %v\n", err)
		os.Exit(1)
	}
	opts.cfg = cfg
	return opts
}

func newLLMClient(cfg config.Config, debug bool) (llm.Client, error) {
	client, err := llm.NewClient(cfg)
	if err != nil {
		return nil, err
	}
	if debug {
		if oc, ok := client.(*llm.OpenAIClient); ok {
			oc.SetDebugOutput(os.Stderr)
		}
	}
	return client, nil
}

func buildRequest(opts cliOptions) llm.ChatRequest {
	req := llm.ChatRequest{
		Model:       opts.cfg.Model,
		Temperature: opts.cfg.Temperature,
		Messages: []llm.Message{
			{Role: llm.RoleSystem, Content: "You are a concise, helpful engineering assistant."},
			{Role: llm.RoleUser, Content: opts.prompt},
		},
	}
	if opts.demoTool {
		req.Tools = []llm.ToolSpec{{
			Type: "function",
			Function: llm.FunctionToolSpec{
				Name:        "get_weather",
				Description: "Only use when the user explicitly asks about weather (temperature, rain, wind). Do NOT use for traffic, news, or other city info.",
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
	return req
}

func exitOnRunError(cfg config.Config, res loop.RunResult, err error) {
	elapsed := res.Duration.Round(10 * time.Millisecond)
	switch {
	case res.StopReason == loop.StopInterrupted || errors.Is(err, context.Canceled):
		fmt.Fprintf(os.Stderr, "\n[interrupted] stopped cleanly after %d step(s) (%s)\n", res.Steps, elapsed)
		os.Exit(130)
	case res.StopReason == loop.StopTimeout || errors.Is(err, context.DeadlineExceeded):
		fmt.Fprintf(os.Stderr, "\n[timeout] exceeded %s after %d step(s)\n", cfg.Timeout, res.Steps)
		os.Exit(124)
	case res.StopReason == loop.StopMaxSteps || errors.Is(err, loop.ErrMaxStepsReached):
		fmt.Fprintf(os.Stderr, "\n[max_steps] reached limit %d (%s)\n", cfg.MaxSteps, elapsed)
		os.Exit(1)
	default:
		fmt.Fprintf(os.Stderr, "chat error (%s): %v\n", res.StopReason, err)
		os.Exit(1)
	}
}

func printResponse(res loop.RunResult, resp llm.ChatResponse) {
	if resp.Message.Content != "" {
		fmt.Println(resp.Message.Content)
	}
	for _, tc := range resp.Message.ToolCalls {
		fmt.Printf("[tool_call] id=%s name=%s args=%s\n", tc.ID, tc.Function.Name, tc.Function.Arguments)
	}
	fmt.Printf("\n--- stop=%s steps=%d elapsed=%s finish=%s | tokens: prompt=%d completion=%d total=%d ---\n",
		res.StopReason, res.Steps, res.Duration.Round(10*time.Millisecond),
		resp.FinishReason, resp.Usage.PromptTokens, resp.Usage.CompletionTokens, resp.Usage.TotalTokens)
}
