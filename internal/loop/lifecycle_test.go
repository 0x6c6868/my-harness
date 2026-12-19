package loop

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestRunWithLifecycleCompleted(t *testing.T) {
	res, err := RunWithLifecycle(context.Background(), Options{
		MaxSteps: 5,
		Timeout:  time.Second,
	}, func(_ context.Context, step int) (bool, error) {
		return step == 3, nil
	})
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if res.StopReason != StopCompleted || res.Steps != 3 {
		t.Fatalf("got %+v, want completed in 3 steps", res)
	}
}

func TestRunWithLifecycleMaxSteps(t *testing.T) {
	res, err := RunWithLifecycle(context.Background(), Options{
		MaxSteps: 2,
		Timeout:  time.Second,
	}, func(_ context.Context, _ int) (bool, error) {
		return false, nil
	})
	if !errors.Is(err, ErrMaxStepsReached) {
		t.Fatalf("err = %v, want ErrMaxStepsReached", err)
	}
	if res.StopReason != StopMaxSteps || res.Steps != 2 {
		t.Fatalf("got %+v, want max_steps after 2 steps", res)
	}
}

func TestRunWithLifecycleTimeout(t *testing.T) {
	res, err := RunWithLifecycle(context.Background(), Options{
		MaxSteps: 10,
		Timeout:  30 * time.Millisecond,
	}, func(ctx context.Context, _ int) (bool, error) {
		select {
		case <-time.After(200 * time.Millisecond):
			return false, nil
		case <-ctx.Done():
			return false, ctx.Err()
		}
	})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want context.DeadlineExceeded", err)
	}
	if res.StopReason != StopTimeout {
		t.Fatalf("StopReason = %q, want %q", res.StopReason, StopTimeout)
	}
}

func TestRunWithLifecycleInterrupted(t *testing.T) {
	parent, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(25 * time.Millisecond)
		cancel()
	}()

	res, err := RunWithLifecycle(parent, Options{
		MaxSteps: 10,
		Timeout:  time.Second,
	}, func(ctx context.Context, _ int) (bool, error) {
		<-ctx.Done()
		return false, ctx.Err()
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if res.StopReason != StopInterrupted {
		t.Fatalf("StopReason = %q, want %q", res.StopReason, StopInterrupted)
	}
}
