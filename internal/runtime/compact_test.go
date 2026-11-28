package runtime

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"github.com/aptnrg007/AgentForge/internal/message"
	"github.com/aptnrg007/AgentForge/internal/provider"
	"github.com/aptnrg007/AgentForge/internal/store"
)

func TestSummaryCut(t *testing.T) {
	// seqs: 1 user | (2,3) (4,5) (6,7) (8,9) (10,11) (12,13) pairs
	msgs := []message.Message{textMsg(message.RoleUser, "go")}
	for _, id := range []string{"a", "b", "c", "d", "e", "f"} {
		msgs = append(msgs, toolUseMsg(id, 5), toolResultMsg(id, 5))
	}
	if got := summaryCut(msgs, 1); got != 9 {
		t.Errorf("summaryCut from scratch = %d, want 9 (the two newest pairs stay out)", got)
	}
	if got := summaryCut(msgs, 9); got != 0 {
		t.Errorf("summaryCut with nothing new = %d, want 0", got)
	}
	if got := summaryCut(msgs[:5], 1); got != 0 {
		t.Errorf("summaryCut on a short history = %d, want 0", got)
	}
}

func TestClip(t *testing.T) {
	if got := clip("short", 10); got != "short" {
		t.Errorf("clip under the limit = %q", got)
	}
	got := clip(strings.Repeat("é", 10), 5) // 2-byte runes: must not split one
	if !strings.HasPrefix(got, "éé") || !strings.Contains(got, "more bytes") {
		t.Errorf("clip = %q", got)
	}
	for _, r := range got {
		if r == '�' {
			t.Errorf("clip split a rune: %q", got)
		}
	}
}

// compactFixture seeds a run with `pairs` tool-use/tool-result pairs of
// ~500 estimated tokens each, under a compact policy with a 2000-token
// budget — about six pairs overflow it.
func compactFixture(t *testing.T, fp provider.Provider, pairs int) (*Engine, *store.Store, string) {
	t.Helper()
	ctx := context.Background()
	st := openTestStore(t, filepath.Join(t.TempDir(), "test.db"))
	eng := NewEngine(st, fp, Config{
		AgentName: "a", Model: "m", MaxTurns: 100,
		Context: ContextPolicy{MaxInputTokens: 2000, OnOverflow: "compact"},
	})
	runID := "run-compact"
	if err := eng.NewRun(ctx, runID, "please investigate"); err != nil {
		t.Fatalf("NewRun: %v", err)
	}
	appendPairs(t, st, runID, 0, pairs)
	return eng, st, runID
}

func mustAppend(t *testing.T, st *store.Store, runID string, msg message.Message) {
	t.Helper()
	if _, err := st.AppendMessage(context.Background(), runID, msg); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
}

func appendPairs(t *testing.T, st *store.Store, runID string, from, n int) {
	t.Helper()
	ctx := context.Background()
	for i := from; i < from+n; i++ {
		id := "call_" + string(rune('a'+i))
		if _, err := st.AppendMessage(ctx, runID, toolUseMsg(id, 10)); err != nil {
			t.Fatalf("seed tool_use: %v", err)
		}
		if _, err := st.AppendMessage(ctx, runID, toolResultMsg(id, 2000)); err != nil {
			t.Fatalf("seed tool_result: %v", err)
		}
	}
}

func TestEngine_compactSummarizesOnOverflow(t *testing.T) {
	ctx := context.Background()
	fp := &fakeProvider{responses: []*provider.Response{textResponse("SUMMARY-ONE"), textResponse("final answer")}}
	eng, st, runID := compactFixture(t, fp, 6)

	var events []Event
	eng.OnEvent(func(ev Event) { events = append(events, ev) })

	full, _ := st.ListMessages(ctx, runID)
	state, err := eng.Step(ctx, runID)
	if err != nil || state != StateCompleted {
		t.Fatalf("Step = %s, %v; want completed", state, err)
	}
	if len(fp.requests) != 2 {
		t.Fatalf("provider saw %d requests, want 2 (summary, then the real turn)", len(fp.requests))
	}

	sreq := fp.requests[0]
	if len(sreq.Tools) != 0 || sreq.System != summarizerSystem || len(sreq.Messages) != 1 {
		t.Errorf("summarizer request = %+v, want no tools, the summarizer prompt, one message", sreq)
	}
	if !strings.Contains(sreq.Messages[0].Content[0].Text, "please investigate") ||
		!strings.Contains(sreq.Messages[0].Content[0].Text, "ASSISTANT called t with") {
		t.Errorf("summarizer transcript lacks the request or the tool calls: %q", sreq.Messages[0].Content[0].Text[:200])
	}

	real := fp.requests[1].Messages
	if len(real) != 5 { // first (+summary) and the two newest pairs
		t.Fatalf("real request has %d messages, want 5", len(real))
	}
	if len(real[0].Content) != 2 || !strings.Contains(real[0].Content[1].Text, "SUMMARY-ONE") {
		t.Errorf("real request's first message = %+v, want the summary folded in", real[0].Content)
	}

	sum, err := st.LatestContextSummary(ctx, runID)
	if err != nil || sum == nil || sum.ThroughSeq != 9 || sum.Text != "SUMMARY-ONE" {
		t.Fatalf("stored summary = %+v, %v; want through_seq 9", sum, err)
	}

	after, _ := st.ListMessages(ctx, runID)
	if len(after) != len(full)+1 || len(after[0].Content) != 1 {
		t.Errorf("SQLite history was altered: %d messages (want %d)", len(after), len(full)+1)
	}

	var got *Event
	for i := range events {
		if events[i].Kind == EventCompaction {
			got = &events[i]
		}
	}
	if got == nil || got.SummarizedMessages != 8 || got.TokensAfter >= got.TokensBefore {
		t.Errorf("compaction event = %+v, want 8 summarized messages and fewer tokens after", got)
	}
}

func TestEngine_compactRecordsSummarizerUsageInStats(t *testing.T) {
	ctx := context.Background()
	sumResp := textResponse("SUMMARY-ONE")
	sumResp.Usage = provider.Usage{InputTokens: 1234, OutputTokens: 56}
	fp := &fakeProvider{responses: []*provider.Response{sumResp, textResponse("final answer")}}
	eng, st, runID := compactFixture(t, fp, 6)

	if state, err := eng.Step(ctx, runID); err != nil || state != StateCompleted {
		t.Fatalf("Step = %s, %v", state, err)
	}
	stats, err := st.Stats(ctx, "")
	if err != nil {
		t.Fatalf("Stats: %v", err)
	}
	if stats.SummaryInputTokens != 1234 || stats.SummaryOutputTokens != 56 {
		t.Errorf("summary tokens = %d/%d, want 1234/56", stats.SummaryInputTokens, stats.SummaryOutputTokens)
	}
	if stats.InputTokens < 1234 || stats.OutputTokens < 56 {
		t.Errorf("total tokens in=%d out=%d must include the summarizer's", stats.InputTokens, stats.OutputTokens)
	}
}

func TestEngine_compactReusesSummaryAndResumesIdentically(t *testing.T) {
	ctx := context.Background()
	fp := &fakeProvider{responses: []*provider.Response{textResponse("SUMMARY-ONE")}}
	eng, st, runID := compactFixture(t, fp, 6)
	run, _ := st.GetRun(ctx, runID)

	raw, _ := st.ListMessages(ctx, runID)
	first, err := eng.compactHistory(ctx, run, raw)
	if err != nil {
		t.Fatalf("compactHistory: %v", err)
	}
	second, err := eng.compactHistory(ctx, run, raw)
	if err != nil {
		t.Fatalf("compactHistory again: %v", err)
	}
	if fp.calls != 1 {
		t.Errorf("provider called %d times, want 1: the stored summary must be reused", fp.calls)
	}

	// A fresh engine over the same store — a restart — with a provider
	// that would fail any call must rebuild the identical request.
	fresh := NewEngine(st, &fakeProvider{}, eng.cfg)
	third, err := fresh.compactHistory(ctx, run, raw)
	if err != nil {
		t.Fatalf("compactHistory after restart: %v", err)
	}
	for _, other := range [][]message.Message{second, third} {
		if len(other) != len(first) || messageText(other[0]) != messageText(first[0]) {
			t.Errorf("rebuilt request differs from the first: %d vs %d messages", len(other), len(first))
		}
	}
}

func TestEngine_compactRollsSummaryForward(t *testing.T) {
	ctx := context.Background()
	fp := &fakeProvider{responses: []*provider.Response{textResponse("SUMMARY-ONE"), textResponse("SUMMARY-TWO")}}
	eng, st, runID := compactFixture(t, fp, 6)
	run, _ := st.GetRun(ctx, runID)

	raw, _ := st.ListMessages(ctx, runID)
	if _, err := eng.compactHistory(ctx, run, raw); err != nil {
		t.Fatalf("first compaction: %v", err)
	}

	appendPairs(t, st, runID, 6, 4)
	raw, _ = st.ListMessages(ctx, runID)
	next, err := eng.compactHistory(ctx, run, raw)
	if err != nil {
		t.Fatalf("second compaction: %v", err)
	}
	if fp.calls != 2 {
		t.Fatalf("provider called %d times, want 2", fp.calls)
	}
	if !strings.Contains(fp.requests[1].Messages[0].Content[0].Text, "SUMMARY-ONE") {
		t.Error("second summarizer request doesn't carry the first summary forward")
	}
	sum, _ := st.LatestContextSummary(ctx, runID)
	if sum == nil || sum.ThroughSeq != 17 || sum.Text != "SUMMARY-TWO" {
		t.Errorf("latest summary = %+v, want through_seq 17", sum)
	}
	if strings.Contains(messageText(next[0]), "SUMMARY-ONE") || !strings.Contains(messageText(next[0]), "SUMMARY-TWO") {
		t.Errorf("request should carry only the newest summary, got %q", messageText(next[0]))
	}
}

// failFirstProvider fails its first Complete call, like a summarizer
// outage, then behaves as the embedded fakeProvider.
type failFirstProvider struct {
	*fakeProvider
	failed bool
}

func (p *failFirstProvider) Complete(ctx context.Context, r provider.Request) (*provider.Response, error) {
	if !p.failed {
		p.failed = true
		return nil, errors.New("boom")
	}
	return p.fakeProvider.Complete(ctx, r)
}

func TestEngine_compactFallsBackToTruncateWhenSummarizerFails(t *testing.T) {
	ctx := context.Background()
	fp := &failFirstProvider{fakeProvider: &fakeProvider{responses: []*provider.Response{textResponse("final answer")}}}
	eng, st, runID := compactFixture(t, fp, 6)

	full, _ := st.ListMessages(ctx, runID)
	state, err := eng.Step(ctx, runID)
	if err != nil || state != StateCompleted {
		t.Fatalf("Step = %s, %v; want completed despite the summarizer failing", state, err)
	}
	sent := fp.requests[0].Messages
	if estimateTokens(sent) > 2000 || estimateTokens(sent) >= estimateTokens(full) {
		t.Errorf("fallback sent ~%d tokens (full history ~%d, budget 2000): truncation didn't run",
			estimateTokens(sent), estimateTokens(full))
	}
	if sum, _ := st.LatestContextSummary(ctx, runID); sum != nil {
		t.Errorf("a summary was persisted after a failed summarization: %+v", sum)
	}
}

func TestEngine_compactWithNothingEligibleTruncatesWithoutACall(t *testing.T) {
	ctx := context.Background()
	fp := &fakeProvider{responses: []*provider.Response{textResponse("final answer")}}
	// Two huge pairs: over budget, but both are protected tail.
	eng, st, runID := compactFixture(t, fp, 0)
	for _, id := range []string{"x", "y"} {
		mustAppend(t, st, runID, toolUseMsg(id, 10))
		mustAppend(t, st, runID, toolResultMsg(id, 12000))
	}
	state, err := eng.Step(ctx, runID)
	if err != nil || state != StateCompleted {
		t.Fatalf("Step = %s, %v", state, err)
	}
	if len(fp.requests) != 1 {
		t.Errorf("provider saw %d requests, want 1 (no summarizer call)", len(fp.requests))
	}
}

func TestEngine_compactIsInertUnderBudget(t *testing.T) {
	ctx := context.Background()
	fp := &fakeProvider{responses: []*provider.Response{textResponse("final answer")}}
	eng, st, runID := compactFixture(t, fp, 2)
	if _, err := eng.Step(ctx, runID); err != nil {
		t.Fatalf("Step: %v", err)
	}
	if len(fp.requests) != 1 || len(fp.requests[0].Messages) != 5 {
		t.Errorf("under budget: %d requests / %d messages, want 1 / 5", len(fp.requests), len(fp.requests[0].Messages))
	}
	if sum, _ := st.LatestContextSummary(ctx, runID); sum != nil {
		t.Errorf("summary written while under budget: %+v", sum)
	}
}
