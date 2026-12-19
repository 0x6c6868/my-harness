package config

import (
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
	t.Setenv("DEEPSEEK_API_KEY", "sk-ds-test")
	t.Setenv("HARNESS_MODEL", "deepseek-chat")
	t.Setenv("HARNESS_TEMPERATURE", "0.7")
	t.Setenv("HARNESS_MAX_STEPS", "20")
	t.Setenv("HARNESS_TIMEOUT", "45s")

	cfg := FromEnv()
	if cfg.Provider != "deepseek" {
		t.Fatalf("Provider = %q, want %q", cfg.Provider, "deepseek")
	}
	if cfg.APIKey != "sk-ds-test" {
		t.Fatalf("APIKey = %q, want %q", cfg.APIKey, "sk-ds-test")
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
