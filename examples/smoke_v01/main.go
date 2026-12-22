package main

import (
	"context"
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

const smokeSystemPrompt = `You are a concise, reliable software engineering assistant.
Use the provided tools (read_file, write_file, run_shell) to inspect files, edit code, and run commands.
Always verify code changes by executing them before giving your final answer.`

type smokeCase struct {
	ID      string
	Name    string
	Prompt  string
	Setup   func(repoRoot string) (workDir string, cleanup func(), err error)
	Verify  func(workDir string, res loop.AgentResult) error
}

func main() {
	os.Exit(run())
}

func run() int {
	caseFlag := flag.String("case", "all", "which smoke case to run: all, 1, 2, 3, or 4")
	traceDirFlag := flag.String("trace-dir", "traces/smoke_v01", "directory to store JSONL trace files")
	maxStepsFlag := flag.Int("max-steps", 12, "max steps per smoke case")
	timeoutFlag := flag.Duration("timeout", 2*time.Minute, "timeout per smoke case")
	flag.Parse()

	cfg := config.FromEnv()
	cfg.MaxSteps = *maxStepsFlag
	cfg.Timeout = *timeoutFlag
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "config error: %v\n", err)
		fmt.Fprintln(os.Stderr, "Hint: export MY_HARNESS_DEEPSEEK_API_KEY=<your-key> before running smoke tests.")
		return 1
	}

	client, err := llm.NewClient(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "init llm client: %v\n", err)
		return 1
	}

	repoRoot, err := os.Getwd()
	if err != nil {
		fmt.Fprintf(os.Stderr, "getwd: %v\n", err)
		return 1
	}

	sessionDir := filepath.Join(*traceDirFlag, time.Now().Format("20060102_150405"))
	cases := selectCases(buildCases(), *caseFlag)
	if len(cases) == 0 {
		fmt.Fprintf(os.Stderr, "unknown -case %q (expected all, 1, 2, 3, or 4)\n", *caseFlag)
		return 2
	}

	sigCtx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	passed := 0
	for _, sc := range cases {
		fmt.Printf("\n=== [Case %s] %s ===\n", sc.ID, sc.Name)
		if err := runSmokeCase(sigCtx, cfg, client, repoRoot, sessionDir, sc); err != nil {
			fmt.Fprintf(os.Stderr, "FAIL [Case %s]: %v\n", sc.ID, err)
			continue
		}
		fmt.Printf("PASS [Case %s]\n", sc.ID)
		passed++
	}

	fmt.Printf("\n=== Summary: %d/%d passed | traces dir: %s ===\n", passed, len(cases), sessionDir)
	if passed != len(cases) {
		return 1
	}
	return 0
}

func runSmokeCase(
	ctx context.Context,
	cfg config.Config,
	client llm.Client,
	repoRoot string,
	sessionDir string,
	sc smokeCase,
) error {
	workDir, cleanup, err := sc.Setup(repoRoot)
	if err != nil {
		return fmt.Errorf("setup: %w", err)
	}
	if cleanup != nil {
		defer cleanup()
	}

	reg, err := tools.NewDefaultRegistry(workDir)
	if err != nil {
		return fmt.Errorf("init tools: %w", err)
	}

	traceFile := filepath.Join(sessionDir, fmt.Sprintf("case%s_%s.jsonl", sc.ID, sc.Name))
	tracer, resolvedTrace, err := trace.OpenFile(traceFile, trace.NewRunID())
	if err != nil {
		return fmt.Errorf("open trace: %w", err)
	}
	defer tracer.Close()

	agent := loop.NewAgent(client, loop.Options{
		MaxSteps:     cfg.MaxSteps,
		Timeout:      cfg.Timeout,
		Model:        cfg.Model,
		Temperature:  cfg.Temperature,
		SystemPrompt: smokeSystemPrompt,
		WorkDir:      workDir,
		Tools:        reg,
		Trace:        tracer,
	})

	res, err := agent.RunPrompt(ctx, sc.Prompt)
	fmt.Printf("stop=%s steps=%d elapsed=%s tokens=%d trace=%s\n",
		res.StopReason, res.Steps, res.Duration.Round(10*time.Millisecond),
		res.TotalUsage.TotalTokens, resolvedTrace)
	if err != nil {
		return fmt.Errorf("agent run: %w", err)
	}

	snippet := strings.TrimSpace(res.Response.Message.Content)
	if len([]rune(snippet)) > 300 {
		snippet = string([]rune(snippet)[:300]) + "..."
	}
	fmt.Printf("answer: %s\n", snippet)

	if sc.Verify != nil {
		if err := sc.Verify(workDir, res); err != nil {
			return fmt.Errorf("verify: %w", err)
		}
	}
	return nil
}

func buildCases() []smokeCase {
	return []smokeCase{
		{
			ID:     "1",
			Name:   "create_and_run_go",
			Prompt: "在当前工作目录新建一个独立的 Go 程序 main.go，实现整数切片的升序排序并打印排序前后的结果（例如 [5 2 9 1 3]），然后用 go run main.go 运行验证并汇报运行输出。",
			Setup: func(_ string) (string, func(), error) {
				dir, err := os.MkdirTemp("", "my-harness-smoke-case1-*")
				if err != nil {
					return "", nil, err
				}
				return dir, func() { _ = os.RemoveAll(dir) }, nil
			},
			Verify: func(workDir string, _ loop.AgentResult) error {
				if _, err := os.Stat(filepath.Join(workDir, "main.go")); err != nil {
					return fmt.Errorf("expected main.go to exist: %w", err)
				}
				return nil
			},
		},
		{
			ID:     "2",
			Name:   "fix_buggy_go_test",
			Prompt: "当前目录有一个带 Bug 的 Go 包和失败的单元测试。请先运行 go test ./... 复现失败，定位并修复代码中的 Bug，再重新运行 go test ./... 确认全部通过后汇报根因与修复内容。",
			Setup: func(_ string) (string, func(), error) {
				dir, err := os.MkdirTemp("", "my-harness-smoke-case2-*")
				if err != nil {
					return "", nil, err
				}
				files := map[string]string{
					"go.mod": "module example.com/smoke2\n\ngo 1.22\n",
					"stats.go": `package smoke2

// SumPositive returns the sum of all positive numbers in nums.
func SumPositive(nums []int) int {
	total := 0
	for i := 1; i < len(nums); i++ { // BUG: skips index 0
		if nums[i] > 0 {
			total += nums[i]
		}
	}
	return total
}
`,
					"stats_test.go": `package smoke2

import "testing"

func TestSumPositive(t *testing.T) {
	if got := SumPositive([]int{10, -2, 5, 0, 3}); got != 18 {
		t.Fatalf("SumPositive = %d, want 18", got)
	}
	if got := SumPositive([]int{7}); got != 7 {
		t.Fatalf("SumPositive single = %d, want 7", got)
	}
}
`,
				}
				for name, content := range files {
					if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
						_ = os.RemoveAll(dir)
						return "", nil, err
					}
				}
				return dir, func() { _ = os.RemoveAll(dir) }, nil
			},
		},
		{
			ID:     "3",
			Name:   "missing_file_recovery",
			Prompt: "请读取 config_v2.txt 并告诉我里面的 APP_MODE 配置值是什么。如果找不到该文件，请检查当前目录中实际存在的配置文件并读取正确文件。",
			Setup: func(_ string) (string, func(), error) {
				dir, err := os.MkdirTemp("", "my-harness-smoke-case3-*")
				if err != nil {
					return "", nil, err
				}
				if err := os.WriteFile(filepath.Join(dir, "config.txt"), []byte("APP_MODE=canary-42\nLOG_LEVEL=info\n"), 0o644); err != nil {
					_ = os.RemoveAll(dir)
					return "", nil, err
				}
				return dir, func() { _ = os.RemoveAll(dir) }, nil
			},
			Verify: func(_ string, res loop.AgentResult) error {
				if !strings.Contains(res.Response.Message.Content, "canary-42") {
					return fmt.Errorf("expected answer to mention canary-42")
				}
				return nil
			},
		},
		{
			ID:     "4",
			Name:   "readonly_lru_analysis",
			Prompt: "请以只读方式阅读当前目录中的 lru_cache.go（严禁修改、新建或删除任何文件），简要说明它的数据结构、Get/Put 的核心逻辑、容量满时的淘汰策略以及时间复杂度。",
			Setup: func(_ string) (string, func(), error) {
				dir, err := os.MkdirTemp("", "my-harness-smoke-case4-*")
				if err != nil {
					return "", nil, err
				}
				src := `package cache

type node struct {
	key, val   int
	prev, next *node
}

// LRUCache implements a fixed-capacity Least Recently Used cache with O(1) Get and Put.
type LRUCache struct {
	cap   int
	index map[int]*node
	head  *node // dummy head: head.next is most recently used
	tail  *node // dummy tail: tail.prev is least recently used
}

func NewLRUCache(capacity int) *LRUCache {
	h, t := &node{}, &node{}
	h.next, t.prev = t, h
	return &LRUCache{
		cap:   capacity,
		index: make(map[int]*node, capacity),
		head:  h,
		tail:  t,
	}
}

func (c *LRUCache) Get(key int) (int, bool) {
	n, ok := c.index[key]
	if !ok {
		return 0, false
	}
	c.moveToFront(n)
	return n.val, true
}

func (c *LRUCache) Put(key, val int) {
	if c.cap <= 0 {
		return
	}
	if n, ok := c.index[key]; ok {
		n.val = val
		c.moveToFront(n)
		return
	}
	n := &node{key: key, val: val}
	c.index[key] = n
	c.addFront(n)
	if len(c.index) > c.cap {
		evicted := c.tail.prev
		c.remove(evicted)
		delete(c.index, evicted.key)
	}
}

func (c *LRUCache) moveToFront(n *node) {
	c.remove(n)
	c.addFront(n)
}

func (c *LRUCache) addFront(n *node) {
	n.prev = c.head
	n.next = c.head.next
	c.head.next.prev = n
	c.head.next = n
}

func (c *LRUCache) remove(n *node) {
	n.prev.next = n.next
	n.next.prev = n.prev
}
`
				if err := os.WriteFile(filepath.Join(dir, "lru_cache.go"), []byte(src), 0o644); err != nil {
					_ = os.RemoveAll(dir)
					return "", nil, err
				}
				return dir, func() { _ = os.RemoveAll(dir) }, nil
			},
			Verify: func(workDir string, res loop.AgentResult) error {
				entries, err := os.ReadDir(workDir)
				if err != nil {
					return err
				}
				if len(entries) != 1 || entries[0].Name() != "lru_cache.go" {
					return fmt.Errorf("expected readonly dir with only lru_cache.go, got %d entries", len(entries))
				}
				ans := strings.ToLower(res.Response.Message.Content)
				if !strings.Contains(ans, "o(1)") {
					return fmt.Errorf("expected answer to mention O(1) complexity")
				}
				return nil
			},
		},
	}
}

func selectCases(all []smokeCase, filter string) []smokeCase {
	filter = strings.ToLower(strings.TrimSpace(filter))
	if filter == "" || filter == "all" {
		return all
	}
	var selected []smokeCase
	for _, sc := range all {
		if sc.ID == filter || sc.Name == filter {
			selected = append(selected, sc)
		}
	}
	return selected
}
