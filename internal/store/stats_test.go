package store

import (
	"context"
	"testing"

	"github.com/aptnrg007/AgentForge/internal/message"
)

func TestStatsAggregatesAcrossRunStatesToolsAndTokens(t *testing.T) {
	ctx := context.Background()
	st := openTestStore(t)

	if err := st.EnsureAgentExists(ctx, "agent-a"); err != nil {
		t.Fatalf("EnsureAgentExists: %v", err)
	}

	// run-1: completed, 2 turns, one successful and one failed tool call,
	// with token usage on its assistant message.
	if err := st.CreateRun(ctx, "run-1", "agent-a", "ready_for_model"); err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if err := st.UpdateRun(ctx, "run-1", "completed", 2, 0, nil); err != nil {
		t.Fatalf("UpdateRun: %v", err)
	}
	if _, err := st.AppendMessageWithUsage(ctx, "run-1", message.Text(message.RoleAssistant, "ok"), 100, 20, 50); err != nil {
		t.Fatalf("AppendMessageWithUsage: %v", err)
	}
	if err := st.InsertToolCall(ctx, ToolCall{ID: "tc-1", RunID: "run-1", ToolName: "t.a", ArgsJSON: "{}", Approval: "auto"}); err != nil {
		t.Fatalf("InsertToolCall: %v", err)
	}
	if err := st.UpdateToolCallResult(ctx, "tc-1", "ok", false, 5); err != nil {
		t.Fatalf("UpdateToolCallResult: %v", err)
	}
	if err := st.InsertToolCall(ctx, ToolCall{ID: "tc-2", RunID: "run-1", ToolName: "t.b", ArgsJSON: "{}", Approval: "auto"}); err != nil {
		t.Fatalf("InsertToolCall: %v", err)
	}
	if err := st.UpdateToolCallResult(ctx, "tc-2", "boom", true, 3); err != nil {
		t.Fatalf("UpdateToolCallResult: %v", err)
	}

	// run-2: failed, 4 turns, no tool calls.
	if err := st.CreateRun(ctx, "run-2", "agent-a", "ready_for_model"); err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if err := st.UpdateRun(ctx, "run-2", "failed", 4, 0, nil); err != nil {
		t.Fatalf("UpdateRun: %v", err)
	}

	// run-1b: interrupted, 0 turns (the retry budget ran out before any
	// assistant message was ever produced — see runtime.stepModel).
	if err := st.CreateRun(ctx, "run-1b", "agent-a", "ready_for_model"); err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if err := st.UpdateRun(ctx, "run-1b", "interrupted", 0, 0, nil); err != nil {
		t.Fatalf("UpdateRun: %v", err)
	}

	// run-3: a different agent entirely — must not pollute agent-a's stats.
	if err := st.EnsureAgentExists(ctx, "agent-b"); err != nil {
		t.Fatalf("EnsureAgentExists: %v", err)
	}
	if err := st.CreateRun(ctx, "run-3", "agent-b", "ready_for_model"); err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if err := st.UpdateRun(ctx, "run-3", "completed", 1, 0, nil); err != nil {
		t.Fatalf("UpdateRun: %v", err)
	}

	stats, err := st.Stats(ctx, "agent-a")
	if err != nil {
		t.Fatalf("Stats: %v", err)
	}
	if stats.TotalRuns != 3 {
		t.Errorf("TotalRuns = %d, want 3", stats.TotalRuns)
	}
	if stats.CompletedRuns != 1 || stats.FailedRuns != 1 || stats.CancelledRuns != 0 {
		t.Errorf("CompletedRuns=%d FailedRuns=%d CancelledRuns=%d, want 1,1,0", stats.CompletedRuns, stats.FailedRuns, stats.CancelledRuns)
	}
	if stats.InterruptedRuns != 1 {
		t.Errorf("InterruptedRuns = %d, want 1", stats.InterruptedRuns)
	}
	if stats.OtherRuns != 0 {
		t.Errorf("OtherRuns = %d, want 0 (interrupted must count in InterruptedRuns, not OtherRuns)", stats.OtherRuns)
	}
	if stats.AvgTurns != 2 { // (2 + 4 + 0) / 3
		t.Errorf("AvgTurns = %v, want 2", stats.AvgTurns)
	}
	if stats.TotalToolCalls != 2 || stats.FailedToolCalls != 1 {
		t.Errorf("TotalToolCalls=%d FailedToolCalls=%d, want 2,1", stats.TotalToolCalls, stats.FailedToolCalls)
	}
	if got, want := stats.AvgToolCalls, 2.0/3.0; got != want { // 2 calls / 3 runs
		t.Errorf("AvgToolCalls = %v, want %v", got, want)
	}
	if stats.InputTokens != 100 || stats.OutputTokens != 20 {
		t.Errorf("InputTokens=%d OutputTokens=%d, want 100,20", stats.InputTokens, stats.OutputTokens)
	}
	if got, want := stats.SuccessRate(), 1.0/3.0; got != want {
		t.Errorf("SuccessRate() = %v, want %v", got, want)
	}
	if got := stats.ToolFailureRate(); got != 0.5 {
		t.Errorf("ToolFailureRate() = %v, want 0.5", got)
	}

	all, err := st.Stats(ctx, "")
	if err != nil {
		t.Fatalf("Stats(\"\"): %v", err)
	}
	if all.TotalRuns != 4 {
		t.Errorf("Stats(\"\").TotalRuns = %d, want 4 (every agent)", all.TotalRuns)
	}
}

func TestStatsOnEmptyStoreReportsZeroNotDivideByZero(t *testing.T) {
	st := openTestStore(t)
	stats, err := st.Stats(context.Background(), "")
	if err != nil {
		t.Fatalf("Stats: %v", err)
	}
	if stats.TotalRuns != 0 {
		t.Fatalf("TotalRuns = %d, want 0", stats.TotalRuns)
	}
	if got := stats.SuccessRate(); got != 0 {
		t.Fatalf("SuccessRate() on an empty store = %v, want 0", got)
	}
	if got := stats.ToolFailureRate(); got != 0 {
		t.Fatalf("ToolFailureRate() on an empty store = %v, want 0", got)
	}
}

func TestStatsCountsContextSummaryUsage(t *testing.T) {
	ctx := context.Background()
	st := openTestStore(t)

	for _, agent := range []string{"agent-a", "agent-b"} {
		if err := st.EnsureAgentExists(ctx, agent); err != nil {
			t.Fatalf("EnsureAgentExists: %v", err)
		}
	}
	for run, agent := range map[string]string{"run-a": "agent-a", "run-b": "agent-b"} {
		if err := st.CreateRun(ctx, run, agent, "completed"); err != nil {
			t.Fatalf("CreateRun: %v", err)
		}
		if _, err := st.AppendMessageWithUsage(ctx, run, message.Text(message.RoleAssistant, "ok"), 100, 10, 5); err != nil {
			t.Fatalf("AppendMessageWithUsage: %v", err)
		}
	}
	if err := st.SaveContextSummaryWithUsage(ctx, "run-a", 3, "s1", ContextSummaryUsage{InputTokens: 40, OutputTokens: 7, LatencyMS: 9}); err != nil {
		t.Fatalf("SaveContextSummaryWithUsage: %v", err)
	}
	if err := st.SaveContextSummaryWithUsage(ctx, "run-a", 7, "s2", ContextSummaryUsage{InputTokens: 60, OutputTokens: 8}); err != nil {
		t.Fatalf("SaveContextSummaryWithUsage: %v", err)
	}
	// Plain SaveContextSummary records zero usage.
	if err := st.SaveContextSummary(ctx, "run-b", 3, "s3"); err != nil {
		t.Fatalf("SaveContextSummary: %v", err)
	}

	all, err := st.Stats(ctx, "")
	if err != nil {
		t.Fatalf("Stats: %v", err)
	}
	if all.InputTokens != 200+100 || all.OutputTokens != 20+15 || all.SummaryInputTokens != 100 || all.SummaryOutputTokens != 15 {
		t.Errorf("all agents: in=%d out=%d summary in=%d out=%d; want 300/35 with 100/15 from summaries",
			all.InputTokens, all.OutputTokens, all.SummaryInputTokens, all.SummaryOutputTokens)
	}

	b, err := st.Stats(ctx, "agent-b")
	if err != nil {
		t.Fatalf("Stats(agent-b): %v", err)
	}
	if b.InputTokens != 100 || b.SummaryInputTokens != 0 {
		t.Errorf("agent-b: in=%d summary in=%d; want 100 and 0 (agent-a's summaries must not leak in)", b.InputTokens, b.SummaryInputTokens)
	}
}
