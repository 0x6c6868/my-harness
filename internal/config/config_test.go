package config

import (
	"strings"
	"testing"
	"time"
)

func TestDefaultAndValidate(t *testing.T) {
	cfg := Default()
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected error when APIKey is empty")
	}

	cfg.APIKey = "test-key"
	if err := cfg.Validate(); err != nil {
		t.Fatalf("unexpected error with valid config: %v", err)
	}

	cfg.Temperature = 2.5
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected error when Temperature > 2")
	}
}

func TestFromEnv(t *testing.T) {
	t.Setenv("HARNESS_PROVIDER", "deepseek")
	t.Setenv("HARNESS_API_KEY", "")
	t.Setenv("MY_HARNESS_DEEPSEEK_API_KEY", "  project-test-key  ")
	t.Setenv("HARNESS_MODEL", "deepseek-chat")
	t.Setenv("HARNESS_TEMPERATURE", "0.7")
	t.Setenv("HARNESS_MAX_STEPS", "20")
	t.Setenv("HARNESS_TIMEOUT", "45s")

	cfg := FromEnv()
	if cfg.Provider != "deepseek" {
		t.Fatalf("Provider = %q, want %q", cfg.Provider, "deepseek")
	}
	if cfg.APIKey != "project-test-key" {
		t.Fatal("expected the project DeepSeek key")
	}
	if cfg.Model != "deepseek-chat" {
		t.Fatalf("Model = %q, want %q", cfg.Model, "deepseek-chat")
	}
	if cfg.Temperature != 0.7 {
		t.Fatalf("Temperature = %v, want 0.7", cfg.Temperature)
	}
	if cfg.MaxSteps != 20 {
		t.Fatalf("MaxSteps = %d, want 20", cfg.MaxSteps)
	}
	if cfg.Timeout != 45*time.Second {
		t.Fatalf("Timeout = %v, want 45s", cfg.Timeout)
	}
}

func TestDeepSeekIgnoresUnrelatedKeys(t *testing.T) {
	t.Setenv("HARNESS_PROVIDER", "")
	t.Setenv("HARNESS_BASE_URL", "")
	t.Setenv("DEEPSEEK_BASE_URL", "")
	t.Setenv("HARNESS_API_KEY", "")
	t.Setenv("MY_HARNESS_DEEPSEEK_API_KEY", " ")
	t.Setenv("DEEPSEEK_API_KEY", "global-test-key")
	t.Setenv("OPENAI_API_KEY", "other-test-key")

	cfg := FromEnv()
	if cfg.APIKey != "" {
		t.Fatal("DeepSeek picked up an unrelated API key")
	}
	if err := cfg.Validate(); err == nil || !strings.Contains(err.Error(), "MY_HARNESS_DEEPSEEK_API_KEY") {
		t.Fatal("expected the missing key error to name the project variable")
	}
}

func TestProviderCredentials(t *testing.T) {
	t.Setenv("HARNESS_BASE_URL", "")
	t.Setenv("HARNESS_API_KEY", "")
	t.Setenv("MY_HARNESS_DEEPSEEK_API_KEY", "project-test-key")
	t.Setenv("DEEPSEEK_BASE_URL", "")
	t.Setenv("OPENAI_API_KEY", "openai-test-key")
	t.Setenv("OPENAI_BASE_URL", "https://openai.example.com/v1/")

	t.Setenv("HARNESS_PROVIDER", "deepseek")
	if cfg := FromEnv(); cfg.APIKey != "project-test-key" || cfg.BaseURL != Default().BaseURL {
		t.Fatal("DeepSeek must ignore OpenAI settings")
	}

	t.Setenv("HARNESS_PROVIDER", "openai")
	if cfg := FromEnv(); cfg.APIKey != "openai-test-key" || cfg.BaseURL != "https://openai.example.com/v1" {
		t.Fatal("OpenAI must ignore the DeepSeek project key")
	}
	t.Setenv("OPENAI_BASE_URL", "")
	if cfg := FromEnv(); cfg.BaseURL != "" || cfg.Validate() == nil {
		t.Fatal("OpenAI must not fall back to the DeepSeek endpoint")
	}

	t.Setenv("HARNESS_PROVIDER", "deepseek")
	t.Setenv("HARNESS_API_KEY", "explicit-test-key")
	if FromEnv().APIKey != "explicit-test-key" {
		t.Fatal("HARNESS_API_KEY should override the provider key")
	}
}
