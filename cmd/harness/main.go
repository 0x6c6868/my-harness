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
	"github.com/0x6c6868/my-harness/internal/memory"
	"github.com/0x6c6868/my-harness/internal/session"
	"github.com/0x6c6868/my-harness/internal/tools"
	"github.com/0x6c6868/my-harness/internal/trace"
)

const defaultSystemPrompt = `You are a concise, helpful software engineering assistant.
You have access to tools (read_file, write_file, run_shell) operating in the configured working directory.
Use tools to inspect files, make edits, and verify results with commands or tests when appropriate.
When a tool returns an error, read the error carefully and try to recover.`

type cliOptions struct {
	cfg                          config.Config
	prompt                       string
	debug                        bool
	longRunning                  bool
	dream                        bool
	sessionID                    string
	resume, modelSet, workDirSet bool
}

func main() {
	os.Exit(run())
}

func run() int {
	return runCLI(context.Background(), os.Args[1:])
}

func runCLI(ctx context.Context, args []string) int {
	opts, ok := parseCLI(args)
	if !ok {
		return 2
	}

	store := session.Store{Dir: opts.cfg.SessionDir}
	var sess *session.Session
	if !opts.dream {
		if opts.resume {
			loaded, err := store.Load(opts.sessionID)
			if err != nil {
				fmt.Fprintf(os.Stderr, "load session %q: %v\n", opts.sessionID, err)
				return 1
			}
			sess = loaded
			if !opts.modelSet {
				opts.cfg.Model = sess.Model
			}
			if !opts.workDirSet {
				opts.cfg.WorkDir = sess.WorkDir
			}
		} else {
			sess = session.New(opts.prompt, defaultSystemPrompt)
		}
	}
	if err := opts.cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "configuration error: %v\n", err)
		return 2
	}
	if strings.TrimSpace(opts.cfg.SessionDir) == "" {
		fmt.Fprintln(os.Stderr, "configuration error: session directory is required")
		return 2
	}
	client, err := newLLMClient(opts.cfg, opts.debug)
	if err != nil {
		fmt.Fprintf(os.Stderr, "init llm client: %v\n", err)
		return 1
	}

	// 监听 Ctrl+C (SIGINT) 与 SIGTERM，中断时立即取消正在进行的请求并优雅退出。
	sigCtx, stop := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer stop()

	if opts.dream {
		return runDream(sigCtx, client, opts.cfg)
	}

	mgr, err := sess.Context()
	if err != nil {
		fmt.Fprintf(os.Stderr, "restore session: %v\n", err)
		return 1
	}
	workDir, err := resolveWorkDir(opts.cfg.WorkDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "invalid workdir: %v\n", err)
		return 1
	}
	opts.cfg.WorkDir = workDir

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

	memContent, _, err := (memory.Store{Dir: memory.DirForSessionDir(opts.cfg.SessionDir)}).Load()
	if err != nil {
		fmt.Fprintf(os.Stderr, "load memory: %v\n", err)
		return 1
	}

	agent := loop.NewAgent(client, loop.Options{
		MaxSteps:            opts.cfg.MaxSteps,
		MaxRepeatedFailures: opts.cfg.MaxRepeatedFailures,
		MaxContextTokens:    opts.cfg.MaxContextTokens,
		CompactThreshold:    opts.cfg.CompactThreshold,
		Timeout:             opts.cfg.Timeout,
		Model:               opts.cfg.Model,
		Temperature:         opts.cfg.Temperature,
		SystemPrompt:        sess.SystemPrompt,
		Memory:              memory.FormatForPrompt(memContent),
		WorkDir:             opts.cfg.WorkDir,
		LongRunning:         opts.longRunning,
		Tools:               registry,
		Trace:               tracer,
	})

	sess.Model, sess.WorkDir, sess.Tools = opts.cfg.Model, opts.cfg.WorkDir, registry.Names()
	result, err := agent.RunTurn(sigCtx, mgr, opts.prompt)
	saved, saveErr := store.SaveTurn(sess, result, err)
	if saveErr != nil {
		fmt.Fprintf(os.Stderr, "save session: %v\n", saveErr)
	}
	if saved && err != nil {
		fmt.Fprintln(os.Stderr, "session:", sess.ID)
	}
	if err != nil {
		return reportRunError(opts.cfg, result, tracePath, err)
	}

	printResponse(result, tracePath)
	if !saved {
		return 1
	}
	fmt.Println("session:", sess.ID)
	return 0
}

func runDream(ctx context.Context, client llm.Client, cfg config.Config) int {
	dreamCtx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()

	res, err := memory.Dream(dreamCtx, client, memory.DreamOptions{
		SessionDir:       cfg.SessionDir,
		Model:            cfg.Model,
		Temperature:      cfg.Temperature,
		MaxContextTokens: cfg.MaxContextTokens,
		WarnWriter:       os.Stderr,
	})
	if err != nil {
		switch {
		case errors.Is(err, context.Canceled):
			fmt.Fprintf(os.Stderr, "\n[interrupted] dream stopped cleanly after %d batch(es)\n", res.Batches)
			return 130
		case errors.Is(err, context.DeadlineExceeded):
			fmt.Fprintf(os.Stderr, "\n[timeout] dream exceeded %s after %d batch(es)\n", cfg.Timeout, res.Batches)
			return 124
		default:
			fmt.Fprintf(os.Stderr, "dream error: %v\n", err)
			return 1
		}
	}

	if res.Batches == 0 {
		fmt.Println("dream: up to date (no new turns)")
		return 0
	}
	memDir := memory.DirForSessionDir(cfg.SessionDir)
	fmt.Printf("dream: consolidated batches=%d turns=%d | tokens: prompt=%d completion=%d total=%d | cache: %s\nmemory: %s\nstate: %s\n",
		res.Batches, res.ProcessedTurns,
		res.Usage.PromptTokens, res.Usage.CompletionTokens, res.Usage.TotalTokens,
		formatCacheUsage(res.Usage),
		filepath.Join(memDir, memory.MemoryFileName), filepath.Join(memDir, memory.DreamStateFileName))
	return 0
}

func parseCLI(args []string) (cliOptions, bool) {
	cfg := config.FromEnv()
	var opts cliOptions
	fs := flag.NewFlagSet("harness", flag.ExitOnError)
	fs.StringVar(&opts.sessionID, "session", "", "resume a saved session by ID")
	fs.StringVar(&cfg.SessionDir, "session-dir", cfg.SessionDir, "session directory (overrides HARNESS_SESSION_DIR)")

	fs.BoolVar(&opts.debug, "debug", false, "print formatted HTTP request and raw response JSON to stderr")
	fs.BoolVar(&opts.longRunning, "long-running", false, "enable long-running task mode backed by workspace progress.json")
	fs.BoolVar(&opts.dream, "dream", false, "consolidate incremental global sessions into MEMORY.md")
	fs.StringVar(&cfg.Model, "model", cfg.Model, "model name (overrides HARNESS_MODEL)")
	fs.Float64Var(&cfg.Temperature, "temperature", cfg.Temperature, "sampling temperature 0~2 (overrides HARNESS_TEMPERATURE)")
	fs.IntVar(&cfg.MaxSteps, "max-steps", cfg.MaxSteps, "maximum loop steps (overrides HARNESS_MAX_STEPS)")
	fs.IntVar(&cfg.MaxRepeatedFailures, "max-repeated-failures", cfg.MaxRepeatedFailures, "consecutive identical tool failure limit (overrides HARNESS_MAX_REPEATED_FAILURES)")
	fs.IntVar(&cfg.MaxContextTokens, "max-context-tokens", cfg.MaxContextTokens, "context window in tokens (overrides HARNESS_MAX_CONTEXT_TOKENS)")
	fs.Float64Var(&cfg.CompactThreshold, "compact-threshold", cfg.CompactThreshold, "compaction threshold (0, 1] (overrides HARNESS_COMPACT_THRESHOLD)")
	fs.DurationVar(&cfg.Timeout, "timeout", cfg.Timeout, "overall run timeout, e.g. 30s, 2m (overrides HARNESS_TIMEOUT)")
	fs.StringVar(&cfg.WorkDir, "workdir", cfg.WorkDir, "working directory for tools (overrides HARNESS_WORKDIR)")
	fs.StringVar(&cfg.TraceFile, "trace", cfg.TraceFile, "JSONL trace file path or directory (overrides HARNESS_TRACE_FILE)")
	if err := fs.Parse(args); err != nil {
		return opts, false
	}
	opts.modelSet = strings.TrimSpace(os.Getenv("HARNESS_MODEL")) != ""
	opts.workDirSet = strings.TrimSpace(os.Getenv("HARNESS_WORKDIR")) != ""
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "model":
			opts.modelSet = true
		case "workdir":
			opts.workDirSet = true
		case "session":
			opts.resume = true
		}
	})

	opts.prompt = strings.TrimSpace(strings.Join(fs.Args(), " "))
	if opts.dream {
		if opts.prompt != "" || opts.resume || opts.longRunning {
			fmt.Fprintln(os.Stderr, "Usage: harness --dream [--session-dir DIR] [--model M] [--temperature T] [--max-context-tokens N] [--timeout D] [--debug]")
			fmt.Fprintln(os.Stderr, "error: --dream cannot be combined with a prompt, --session, or --long-running")
			return opts, false
		}
	} else if opts.prompt == "" {
		fmt.Fprintln(os.Stderr, "Usage: harness [--session ID] [--session-dir DIR] [--long-running] [--debug] [--workdir DIR] [--trace PATH] [--model M] [--temperature T] [--max-steps N] [--max-repeated-failures N] [--max-context-tokens N] [--compact-threshold F] [--timeout D] <prompt>")
		fmt.Fprintln(os.Stderr, "       harness --dream [--session-dir DIR] [--model M] [--temperature T] [--max-context-tokens N] [--timeout D] [--debug]")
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
	case res.StopReason == loop.StopRepeatedFailure || errors.Is(err, loop.ErrRepeatedFailure):
		fmt.Fprintf(os.Stderr, "\n[repeated_failure] %v (%s)%s\n", err, elapsed, traceSuffix)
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
	fmt.Printf("\n--- stop=%s steps=%d elapsed=%s finish=%s | tokens: prompt=%d completion=%d total=%d | cache: %s ---\n",
		res.StopReason, res.Steps, res.Duration.Round(10*time.Millisecond),
		res.Response.FinishReason, res.TotalUsage.PromptTokens, res.TotalUsage.CompletionTokens, res.TotalUsage.TotalTokens,
		formatCacheUsage(res.TotalUsage))
	if tracePath != "" {
		fmt.Printf("trace: %s\n", tracePath)
	}
}

func formatCacheUsage(u llm.Usage) string {
	if !u.HasCacheUsage() {
		return "hit=N/A miss=N/A (N/A)"
	}
	rate, ok := u.CacheHitRate()
	if !ok {
		return fmt.Sprintf("hit=%d miss=%d (N/A)", u.PromptCacheHitTokens, u.PromptCacheMissTokens)
	}
	return fmt.Sprintf("hit=%d miss=%d (%.1f%%)", u.PromptCacheHitTokens, u.PromptCacheMissTokens, rate*100)
}
