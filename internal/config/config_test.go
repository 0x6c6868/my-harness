package config

import "testing"

func TestDefaultAndValidate(t *testing.T) {
	cfg := Default()
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected error when APIKey is empty")
	}

	cfg.APIKey = "test-key"
	if err := cfg.Validate(); err != nil {
		t.Fatalf("unexpected error with valid config: %v", err)
	}
}

func TestFromEnv(t *testing.T) {
	t.Setenv("HARNESS_PROVIDER", "deepseek")
	t.Setenv("DEEPSEEK_API_KEY", "sk-ds-test")
	t.Setenv("HARNESS_MODEL", "deepseek-chat")
	t.Setenv("HARNESS_MAX_STEPS", "20")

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
	if cfg.MaxSteps != 20 {
		t.Fatalf("MaxSteps = %d, want 20", cfg.MaxSteps)
	}
}
