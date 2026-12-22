package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/0x6c6868/my-harness/internal/config"
	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/loop"
	"github.com/0x6c6868/my-harness/internal/tools"
	"github.com/0x6c6868/my-harness/internal/trace"
)

const defaultSystemPrompt = `You are a concise, helpful software engineering assistant.
You have access to tools (read_file, write_file, run_shell) operating in the configured working directory.
Use tools to inspect files, make edits, and verify results with commands or tests when appropriate.
When a tool returns an error, read the error carefully and try to recover.`

type cliOptions struct {
	cfg    config.Config
	prompt string
	debug  bool
}

func main() {
	os.Exit(run())
}

func run() int {
	opts, ok := parseCLI()
	if !ok {
		return 2
	}

	workDir, err := resolveWorkDir(opts.cfg.WorkDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "invalid workdir: %v\n", err)
		return 1
	}
	opts.cfg.WorkDir = workDir

	client, err := newLLMClient(opts.cfg, opts.debug)
	if err != nil {
		fmt.Fprintf(os.Stderr, "init llm client: %v\n", err)
		return 1
	}

	registry, err := tools.NewDefaultRegistry(opts.cfg.WorkDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "init tools: %v\n", err)
		return 1
	}

	var tracer *trace.Writer
	var tracePath string
	if strings.TrimSpace(opts.cfg.TraceFile) != "" {
		tracer, tracePath, err = trace.OpenFile(opts.cfg.TraceFile, trace.NewRunID())
		if err != nil {
			fmt.Fprintf(os.Stderr, "init trace: %v\n", err)
			return 1
		}
		defer func() {
			if closeErr := tracer.Close(); closeErr != nil {
				fmt.Fprintf(os.Stderr, "close trace: %v\n", closeErr)
			}
		}()
	}

	agent := loop.NewAgent(client, loop.Options{
		MaxSteps:     opts.cfg.MaxSteps,
		Timeout:      opts.cfg.Timeout,
		Model:        opts.cfg.Model,
		Temperature:  opts.cfg.Temperature,
		SystemPrompt: defaultSystemPrompt,
		WorkDir:      opts.cfg.WorkDir,
		Tools:        registry,
		Trace:        tracer,
	})

	// 监听 Ctrl+C (SIGINT) 与 SIGTERM，中断时立即取消正在进行的请求并优雅退出。
	sigCtx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	result, err := agent.RunPrompt(sigCtx, opts.prompt)
	if err != nil {
		return reportRunError(opts.cfg, result, tracePath, err)
	}

	printResponse(result, tracePath)
	return 0
}

func parseCLI() (cliOptions, bool) {
	cfg := config.FromEnv()
	var opts cliOptions

	flag.BoolVar(&opts.debug, "debug", false, "print formatted HTTP request and raw response JSON to stderr")
	flag.StringVar(&cfg.Model, "model", cfg.Model, "model name (overrides HARNESS_MODEL)")
	flag.Float64Var(&cfg.Temperature, "temperature", cfg.Temperature, "sampling temperature 0~2 (overrides HARNESS_TEMPERATURE)")
	flag.IntVar(&cfg.MaxSteps, "max-steps", cfg.MaxSteps, "maximum loop steps (overrides HARNESS_MAX_STEPS)")
	flag.DurationVar(&cfg.Timeout, "timeout", cfg.Timeout, "overall run timeout, e.g. 30s, 2m (overrides HARNESS_TIMEOUT)")
	flag.StringVar(&cfg.WorkDir, "workdir", cfg.WorkDir, "working directory for tools (overrides HARNESS_WORKDIR)")
	flag.StringVar(&cfg.TraceFile, "trace", cfg.TraceFile, "JSONL trace file path or directory (overrides HARNESS_TRACE_FILE)")
	flag.Parse()

	opts.prompt = strings.TrimSpace(strings.Join(flag.Args(), " "))
	if opts.prompt == "" {
		fmt.Fprintln(os.Stderr, "Usage: harness [--debug] [--workdir DIR] [--trace PATH] [--model M] [--temperature T] [--max-steps N] [--timeout D] <prompt>")
		return opts, false
	}
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "configuration error: %v\n", err)
		return opts, false
	}
	opts.cfg = cfg
	return opts, true
}

func resolveWorkDir(dir string) (string, error) {
	dir = strings.TrimSpace(dir)
	if dir == "" {
		return os.Getwd()
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(abs)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return "", fmt.Errorf("%q is not a directory", abs)
	}
	return abs, nil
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

func reportRunError(cfg config.Config, res loop.AgentResult, tracePath string, err error) int {
	elapsed := res.Duration.Round(10 * time.Millisecond)
	traceSuffix := ""
	if tracePath != "" {
		traceSuffix = fmt.Sprintf(" trace=%s", tracePath)
	}

	switch {
	case res.StopReason == loop.StopInterrupted || errors.Is(err, context.Canceled):
		fmt.Fprintf(os.Stderr, "\n[interrupted] stopped cleanly after %d step(s) (%s)%s\n", res.Steps, elapsed, traceSuffix)
		return 130
	case res.StopReason == loop.StopTimeout || errors.Is(err, context.DeadlineExceeded):
		fmt.Fprintf(os.Stderr, "\n[timeout] exceeded %s after %d step(s)%s\n", cfg.Timeout, res.Steps, traceSuffix)
		return 124
	case res.StopReason == loop.StopMaxSteps || errors.Is(err, loop.ErrMaxStepsReached):
		fmt.Fprintf(os.Stderr, "\n[max_steps] reached limit %d (%s)%s\n", cfg.MaxSteps, elapsed, traceSuffix)
		return 1
	default:
		fmt.Fprintf(os.Stderr, "chat error (%s): %v%s\n", res.StopReason, err, traceSuffix)
		return 1
	}
}

func printResponse(res loop.AgentResult, tracePath string) {
	if res.Response.Message.Content != "" {
		fmt.Println(res.Response.Message.Content)
	}
	fmt.Printf("\n--- stop=%s steps=%d elapsed=%s finish=%s | tokens: prompt=%d completion=%d total=%d ---\n",
		res.StopReason, res.Steps, res.Duration.Round(10*time.Millisecond),
		res.Response.FinishReason, res.TotalUsage.PromptTokens, res.TotalUsage.CompletionTokens, res.TotalUsage.TotalTokens)
	if tracePath != "" {
		fmt.Printf("trace: %s\n", tracePath)
	}
}
