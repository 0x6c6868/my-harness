package config

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	DefaultMaxContextTokens    = 128000
	DefaultCompactThreshold    = 0.8
	DefaultMaxRepeatedFailures = 3
)

// Config 保存单次 Agent 运行所需的全部配置。
// Provider 用于区分协议实现（默认 "deepseek"，兼容 OpenAI 协议，后续可扩展 "anthropic" / "gemini" 等）。
type Config struct {
	Provider            string
	BaseURL             string
	APIKey              string
	Model               string
	Temperature         float64
	MaxSteps            int
	MaxRepeatedFailures int
	MaxContextTokens    int
	CompactThreshold    float64
	Timeout             time.Duration
	WorkDir             string
	TraceFile           string
	SessionDir          string
}

// Default 返回一组安全、可直接用于本地开发的默认配置（默认指向 DeepSeek，不含密钥）。
func Default() Config {
	wd, _ := os.Getwd()
	var sessions string
	if home, err := os.UserHomeDir(); err == nil {
		sessions = filepath.Join(home, ".my-harness", "sessions")
	}
	return Config{
		SessionDir:          sessions,
		Provider:            "deepseek",
		BaseURL:             "https://api.deepseek.com/v1",
		Model:               "deepseek-chat",
		Temperature:         0.2,
		MaxSteps:            15,
		MaxRepeatedFailures: DefaultMaxRepeatedFailures,
		MaxContextTokens:    DefaultMaxContextTokens,
		CompactThreshold:    DefaultCompactThreshold,
		Timeout:             2 * time.Minute,
		WorkDir:             wd,
	}
}

// FromEnv 在默认值基础上读取环境变量覆盖配置。
// 支持的环境变量：
//   - HARNESS_PROVIDER (默认 deepseek)
//   - HARNESS_BASE_URL / DEEPSEEK_BASE_URL / OPENAI_BASE_URL
//   - HARNESS_API_KEY / MY_HARNESS_DEEPSEEK_API_KEY / OPENAI_API_KEY
//   - HARNESS_MODEL (默认 deepseek-chat)
//   - HARNESS_TEMPERATURE (默认 0.2，范围 0~2)
//   - HARNESS_MAX_STEPS (默认 15)
//   - HARNESS_MAX_REPEATED_FAILURES (默认 3)
//   - HARNESS_MAX_CONTEXT_TOKENS (默认 128000)
//   - HARNESS_COMPACT_THRESHOLD (默认 0.8)
//   - HARNESS_TIMEOUT (默认 2m，支持 Go duration 如 30s / 2m)
//   - HARNESS_WORKDIR
//   - HARNESS_TRACE_FILE
//   - HARNESS_SESSION_DIR
func FromEnv() Config {
	cfg := Default()
	if v := strings.TrimSpace(os.Getenv("HARNESS_PROVIDER")); v != "" {
		cfg.Provider = strings.ToLower(v)
	}
	// 按服务商确定地址与密钥，优先级从左到右：显式 HARNESS_* > 服务商专属变量 > 默认地址（仅 deepseek）。
	switch cfg.Provider {
	case "deepseek":
		cfg.BaseURL = firstNonEmpty(os.Getenv("HARNESS_BASE_URL"), os.Getenv("DEEPSEEK_BASE_URL"), "https://api.deepseek.com/v1")
		cfg.APIKey = firstNonEmpty(os.Getenv("HARNESS_API_KEY"), os.Getenv("MY_HARNESS_DEEPSEEK_API_KEY"))
	case "openai":
		cfg.BaseURL = firstNonEmpty(os.Getenv("HARNESS_BASE_URL"), os.Getenv("OPENAI_BASE_URL"))
		cfg.APIKey = firstNonEmpty(os.Getenv("HARNESS_API_KEY"), os.Getenv("OPENAI_API_KEY"))
	default:
		cfg.BaseURL = strings.TrimSpace(os.Getenv("HARNESS_BASE_URL"))
		cfg.APIKey = strings.TrimSpace(os.Getenv("HARNESS_API_KEY"))
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	if v := strings.TrimSpace(os.Getenv("HARNESS_MODEL")); v != "" {
		cfg.Model = v
	}
	if v := strings.TrimSpace(os.Getenv("HARNESS_TEMPERATURE")); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			cfg.Temperature = f
		}
	}
	if v := strings.TrimSpace(os.Getenv("HARNESS_MAX_STEPS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.MaxSteps = n
		}
	}
	// 无法解析时保留非法值，让 CLI 仍可覆盖，最终由 Validate 统一报错。
	if v := strings.TrimSpace(os.Getenv("HARNESS_MAX_REPEATED_FAILURES")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil {
			n = 0
		}
		cfg.MaxRepeatedFailures = n
	}
	if v := strings.TrimSpace(os.Getenv("HARNESS_MAX_CONTEXT_TOKENS")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil {
			n = 0
		}
		cfg.MaxContextTokens = n
	}
	if v := strings.TrimSpace(os.Getenv("HARNESS_COMPACT_THRESHOLD")); v != "" {
		cfg.CompactThreshold, _ = strconv.ParseFloat(v, 64)
	}
	if v := strings.TrimSpace(os.Getenv("HARNESS_TIMEOUT")); v != "" {
		if d, err := time.ParseDuration(v); err == nil && d > 0 {
			cfg.Timeout = d
		}
	}
	if v := strings.TrimSpace(os.Getenv("HARNESS_WORKDIR")); v != "" {
		cfg.WorkDir = v
	}
	if v := strings.TrimSpace(os.Getenv("HARNESS_TRACE_FILE")); v != "" {
		cfg.TraceFile = v
	}
	cfg.SessionDir = firstNonEmpty(os.Getenv("HARNESS_SESSION_DIR"), cfg.SessionDir)
	return cfg
}

// Validate 校验运行前必须满足的配置项。
func (c Config) Validate() error {
	if strings.TrimSpace(c.Provider) == "" {
		return errors.New("config: provider is required")
	}
	if strings.TrimSpace(c.BaseURL) == "" {
		if c.Provider == "openai" {
			return errors.New("config: base_url is required (set OPENAI_BASE_URL or HARNESS_BASE_URL)")
		}
		return errors.New("config: base_url is required")
	}
	if strings.TrimSpace(c.APIKey) == "" {
		switch c.Provider {
		case "deepseek":
			return errors.New("config: api_key is required (set MY_HARNESS_DEEPSEEK_API_KEY or HARNESS_API_KEY)")
		case "openai":
			return errors.New("config: api_key is required (set OPENAI_API_KEY or HARNESS_API_KEY)")
		}
		return errors.New("config: api_key is required (set HARNESS_API_KEY)")
	}
	if strings.TrimSpace(c.Model) == "" {
		return errors.New("config: model is required")
	}
	if c.Temperature < 0 || c.Temperature > 2 {
		return errors.New("config: temperature must be between 0 and 2")
	}
	if c.MaxSteps <= 0 {
		return errors.New("config: max_steps must be > 0")
	}
	if c.MaxRepeatedFailures <= 0 {
		return errors.New("config: max_repeated_failures must be > 0")
	}
	if c.MaxContextTokens <= 0 {
		return errors.New("config: max_context_tokens must be > 0")
	}
	if !(c.CompactThreshold > 0 && c.CompactThreshold <= 1) {
		return errors.New("config: compact_threshold must be in (0, 1]")
	}
	if c.Timeout <= 0 {
		return errors.New("config: timeout must be > 0")
	}
	return nil
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if s := strings.TrimSpace(v); s != "" {
			return s
		}
	}
	return ""
}
