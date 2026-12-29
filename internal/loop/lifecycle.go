package loop

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/0x6c6868/my-harness/internal/ctxmgr"
	"github.com/0x6c6868/my-harness/internal/tools"
	"github.com/0x6c6868/my-harness/internal/trace"
)

// StopReason 明确区分一次 Agent 运行为何结束（Own your control flow）。
type StopReason string

const (
	StopCompleted       StopReason = "completed"
	StopMaxSteps        StopReason = "max_steps"
	StopRepeatedFailure StopReason = "repeated_failure"
	StopTimeout         StopReason = "timeout"
	StopInterrupted     StopReason = "interrupted"
	StopError           StopReason = "error"
)

// ErrMaxStepsReached 表示循环在未自然结束前达到了配置的最大步数上限。
var ErrMaxStepsReached = errors.New("loop: max steps reached")

// ErrRepeatedFailure 表示同工具同参数连续失败达到阈值，循环立即停止。
var ErrRepeatedFailure = errors.New("loop: repeated tool failure limit reached")

// ErrOutputTruncated 表示模型因达到最大输出长度被截断（finish_reason=length），不能视为正常完成。
var ErrOutputTruncated = errors.New("loop: model output truncated (finish_reason=length)")

// StepFunc 表示受控生命周期内的单步执行函数。
// 返回 done=true 表示任务已完成，可以自然结束循环。
type StepFunc func(ctx context.Context, step int) (done bool, err error)

// RunResult 汇总一次受控执行的生命周期状态。
type RunResult struct {
	Steps      int
	StopReason StopReason
	Duration   time.Duration
}

// Options 控制单次运行的生命周期边界与依赖装配。
type Options struct {
	MaxSteps            int
	MaxRepeatedFailures int
	MaxContextTokens    int
	CompactThreshold    float64
	Timeout             time.Duration
	Model               string
	Temperature         float64
	SystemPrompt        string
	Memory              string
	WorkDir             string
	LongRunning         bool
	Tools               *tools.Registry
	Context             ctxmgr.Options
	Trace               *trace.Writer
}

// RunWithLifecycle 在明确的最大步数、超时与外部取消（如 Ctrl+C）守卫下执行多步循环。
// 每一步开始前都会检查 ctx 与 MaxSteps，确保控制流始终由确定性代码掌控。
func RunWithLifecycle(parent context.Context, opts Options, stepFn StepFunc) (RunResult, error) {
	if opts.MaxSteps <= 0 {
		return RunResult{StopReason: StopError}, errors.New("loop: max_steps must be > 0")
	}
	if stepFn == nil {
		return RunResult{StopReason: StopError}, errors.New("loop: stepFn is nil")
	}

	ctx := parent
	var cancel context.CancelFunc
	if opts.Timeout > 0 {
		ctx, cancel = context.WithTimeout(parent, opts.Timeout)
		defer cancel()
	}

	start := time.Now()
	steps := 0

	for {
		if err := ctx.Err(); err != nil {
			reason := classifyContextErr(err)
			return RunResult{Steps: steps, StopReason: reason, Duration: time.Since(start)}, err
		}
		if steps >= opts.MaxSteps {
			return RunResult{
				Steps:      steps,
				StopReason: StopMaxSteps,
				Duration:   time.Since(start),
			}, fmt.Errorf("%w (%d)", ErrMaxStepsReached, opts.MaxSteps)
		}

		steps++
		done, err := stepFn(ctx, steps)
		if err != nil {
			reason := StopError
			if ctxErr := ctx.Err(); ctxErr != nil {
				reason = classifyContextErr(ctxErr)
			} else if errors.Is(err, ErrRepeatedFailure) {
				reason = StopRepeatedFailure
			}
			return RunResult{Steps: steps, StopReason: reason, Duration: time.Since(start)}, err
		}
		if done {
			return RunResult{Steps: steps, StopReason: StopCompleted, Duration: time.Since(start)}, nil
		}
	}
}

func classifyContextErr(err error) StopReason {
	if errors.Is(err, context.DeadlineExceeded) {
		return StopTimeout
	}
	if errors.Is(err, context.Canceled) {
		return StopInterrupted
	}
	return StopError
}
