package loop

import (
	"context"
	"math"
	"strings"

	"github.com/0x6c6868/my-harness/internal/config"
	"github.com/0x6c6868/my-harness/internal/ctxmgr"
	"github.com/0x6c6868/my-harness/internal/llm"
	"github.com/0x6c6868/my-harness/internal/trace"
)

// Agent 保存多次任务可共用的依赖与运行配置。
type Agent struct {
	client llm.Client
	opts   Options
}

func NewAgent(client llm.Client, opts Options) *Agent {
	if opts.MaxRepeatedFailures <= 0 {
		opts.MaxRepeatedFailures = config.DefaultMaxRepeatedFailures
	}
	if opts.MaxContextTokens <= 0 {
		opts.MaxContextTokens = config.DefaultMaxContextTokens
	}
	if !(opts.CompactThreshold > 0 && opts.CompactThreshold <= 1) {
		opts.CompactThreshold = config.DefaultCompactThreshold
	}
	return &Agent{client: client, opts: opts}
}

// AgentResult 同时提供生命周期状态、最后一次模型响应、累计 Token 与完整原始历史。
type AgentResult struct {
	RunResult
	Response   llm.ChatResponse
	TotalUsage llm.Usage
	History    []llm.Message
	Compaction ctxmgr.CompactionState
	RunID      string
}

// RunPrompt 以用户输入启动一次完整的多步 Agent 任务。
// 每次调用都会创建全新的 ctxmgr.Manager，避免不同任务共享对话历史。
func (agent *Agent) RunPrompt(ctx context.Context, prompt string) (AgentResult, error) {
	return agent.RunTurn(ctx, ctxmgr.New(agent.resolveContextOptions("")), prompt)
}

// RunTurn 在调用方提供的历史上追加并执行一轮。
func (agent *Agent) RunTurn(ctx context.Context, mgr *ctxmgr.Manager, prompt string) (AgentResult, error) {
	ctxOpts := agent.resolveContextOptions("")
	return agent.executeRun(ctx, prompt, mgr.HistoryLen(), true, agent.opts.Model, agent.opts.Temperature, mgr, ctxOpts, nil)
}

// Run 兼容直接传入 ChatRequest 的调用方式，并接入 ctxmgr、工具分发与 Trace 日志。
func (a *Agent) Run(ctx context.Context, req llm.ChatRequest) (AgentResult, error) {
	var systemParts []string
	var nonSystem []llm.Message
	var lastUserPrompt string
	lastUserIdx := -1

	for _, msg := range req.Messages {
		if msg.Role == llm.RoleSystem {
			if strings.TrimSpace(msg.Content) != "" {
				systemParts = append(systemParts, msg.Content)
			}
			continue
		}
		if msg.Role == llm.RoleUser {
			lastUserPrompt = msg.Content
			lastUserIdx = len(nonSystem)
		}
		nonSystem = append(nonSystem, msg)
	}

	ctxOpts := a.resolveContextOptions(strings.Join(systemParts, "\n\n"))
	mgr := ctxmgr.New(ctxOpts)
	for _, msg := range nonSystem {
		if err := mgr.AddMessage(msg); err != nil {
			return AgentResult{RunResult: RunResult{StopReason: StopError}}, err
		}
	}
	if lastUserIdx < 0 {
		lastUserIdx = mgr.HistoryLen()
	}

	model := req.Model
	if strings.TrimSpace(model) == "" {
		model = a.opts.Model
	}
	temp := req.Temperature
	if temp == 0 {
		temp = a.opts.Temperature
	}

	return a.executeRun(ctx, lastUserPrompt, lastUserIdx, false, model, temp, mgr, ctxOpts, req.Tools)
}

func (a *Agent) executeRun(
	ctx context.Context,
	prompt string,
	turnStart int,
	addPrompt bool,
	model string,
	temperature float64,
	mgr *ctxmgr.Manager,
	ctxOpts ctxmgr.Options,
	fallbackTools []llm.ToolSpec,
) (AgentResult, error) {
	origMemory := mgr.Memory()
	if strings.TrimSpace(a.opts.Memory) != "" {
		mgr.SetMemory(a.opts.Memory)
	}
	defer mgr.SetMemory(origMemory)

	cleanup, err := a.prepareLongRunning(mgr, prompt, turnStart, fallbackTools)
	if err != nil {
		return AgentResult{
			RunResult:  RunResult{StopReason: StopError},
			History:    mgr.History(),
			Compaction: mgr.Compaction(),
		}, err
	}
	defer cleanup()
	if addPrompt {
		mgr.AddUserMessage(prompt)
	}
	runID := a.opts.Trace.RunID()
	if runID == "" {
		runID = trace.NewRunID()
	}

	maxToolChars := ctxOpts.MaxToolOutputChars
	if maxToolChars <= 0 {
		maxToolChars = ctxmgr.DefaultMaxToolOutputChars
	}

	run := &agentRun{
		runID:               runID,
		client:              a.client,
		model:               model,
		temperature:         temperature,
		ctxMgr:              mgr,
		tools:               a.opts.Tools,
		fallbackTools:       fallbackTools,
		tracer:              a.opts.Trace,
		maxToolChars:        maxToolChars,
		maxContextTokens:    a.opts.MaxContextTokens,
		thresholdTokens:     int(math.Ceil(float64(a.opts.MaxContextTokens) * a.opts.CompactThreshold)),
		maxRepeatedFailures: a.opts.MaxRepeatedFailures,
		totalUsage:          llm.NewUsage(),
	}

	_ = run.tracer.Write(trace.Event{
		RunID: runID,
		Step:  0,
		Type:  trace.EventRunStart,
		RunStart: &trace.RunStartData{
			Prompt:              prompt,
			Model:               model,
			Temperature:         temperature,
			MaxSteps:            a.opts.MaxSteps,
			MaxRepeatedFailures: a.opts.MaxRepeatedFailures,
			LongRunning:         a.opts.LongRunning,
			WorkDir:             a.opts.WorkDir,
			Tools:               run.toolNames(),
		},
	})

	result, err := RunWithLifecycle(ctx, a.opts, run.step)

	_ = run.tracer.Write(trace.Event{
		RunID:      runID,
		Step:       result.Steps,
		Type:       trace.EventRunEnd,
		DurationMS: result.Duration.Milliseconds(),
		RunEnd: &trace.RunEndData{
			StopReason:      traceStopReason(result.StopReason),
			TotalSteps:      result.Steps,
			TotalDurationMS: result.Duration.Milliseconds(),
			TotalUsage:      run.totalUsage,
			Error:           errString(err),
		},
	})

	return AgentResult{
		RunResult:  result,
		Response:   run.response,
		TotalUsage: run.totalUsage,
		History:    mgr.History(),
		Compaction: mgr.Compaction(),
		RunID:      runID,
	}, err
}

func (a *Agent) resolveContextOptions(overrideSystem string) ctxmgr.Options {
	opts := a.opts.Context
	if strings.TrimSpace(overrideSystem) != "" {
		opts.SystemPrompt = overrideSystem
	} else if strings.TrimSpace(opts.SystemPrompt) == "" {
		opts.SystemPrompt = a.opts.SystemPrompt
	}
	return opts
}

func traceStopReason(reason StopReason) string {
	if reason == StopInterrupted {
		return "canceled"
	}
	return string(reason)
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}
