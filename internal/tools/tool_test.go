package tools

import (
	"context"
	"encoding/json"
	"testing"
)

type stubTool struct {
	name string
}

func (s stubTool) Definition() Definition {
	return Definition{
		Name:        s.name,
		Description: "stub " + s.name,
		Parameters:  map[string]any{"type": "object"},
	}
}

func (s stubTool) Execute(_ context.Context, _ json.RawMessage) (string, error) {
	return "ok", nil
}

func TestRegistryDeterministicSpecs(t *testing.T) {
	r := NewRegistry()
	if err := r.Register(stubTool{name: "write_file"}); err != nil {
		t.Fatal(err)
	}
	if err := r.Register(stubTool{name: "read_file"}); err != nil {
		t.Fatal(err)
	}
	if err := r.Register(stubTool{name: "read_file"}); err == nil {
		t.Fatal("expected duplicate registration error")
	}

	specs := r.Specs()
	if len(specs) != 2 {
		t.Fatalf("len(specs) = %d, want 2", len(specs))
	}
	if specs[0].Function.Name != "read_file" || specs[1].Function.Name != "write_file" {
		t.Fatalf("unexpected spec order: %s, %s", specs[0].Function.Name, specs[1].Function.Name)
	}
}
