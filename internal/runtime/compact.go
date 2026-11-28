package runtime

import (
	"context"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/aptnrg007/AgentForge/internal/message"
	"github.com/aptnrg007/AgentForge/internal/provider"
	"github.com/aptnrg007/AgentForge/internal/store"
)

// summarizerSystem is the system prompt for the summarization call.
const summarizerSystem = `You condense the working history of an AI agent so the agent can continue its task with less context. Write a faithful, compact summary of the part of the history you are given. Preserve: the goal and any change to it; facts, identifiers, file paths, names and values the agent learned; decisions and the reasons for them; actions taken, including tool calls, their outcomes and any errors; open questions and what remains to be done. If an earlier summary is included, merge it into yours so nothing in it is lost. Never invent details, and do not address the user. Output only the summary text.`

const (
	// summaryMaxTokens bounds the summarizer's reply.
	summaryMaxTokens = 2048
	// maxTranscriptField caps each tool call input and tool result in the
	// transcript handed to the summarizer, in bytes, so one huge result
	// can't push the summarization request itself over the model's limit.
	maxTranscriptField = 2000
)

// compactHistory implements on_overflow: compact on the history loaded
// for a run. It returns the messages the rest of stepModel should treat
// as the run's history: raw unchanged for any other policy, otherwise
// raw with the stored summary applied (see applySummary) and, if that is
// still over budget, a newly written summary applied instead.
//
// A summary that can't be written — nothing eligible to summarize, the
// provider call fails, or the result can't be persisted — is logged and
// skipped, never fatal: the caller then runs the same fitHistory
// truncation on_overflow: truncate uses, so compact is truncate plus a
// best-effort upgrade. A summary is applied only once it is in SQLite, so
// a resumed run rebuilds the request this one sent (ground rule 1).
func (e *Engine) compactHistory(ctx context.Context, run *store.Run, raw []message.Message) ([]message.Message, error) {
	pol := e.cfg.Context
	if pol.MaxInputTokens <= 0 || pol.OnOverflow != "compact" {
		return raw, nil
	}

	sum, err := e.store.LatestContextSummary(ctx, run.ID)
	if err != nil {
		return nil, err
	}
	applied := raw
	if sum != nil {
		if a, aerr := applySummary(raw, sum); aerr != nil {
			e.logger.Warn("runtime: ignoring stored context summary that doesn't fit the run's history",
				"run_id", run.ID, "through_seq", sum.ThroughSeq, "error", aerr)
			sum = nil
		} else {
			applied = a
		}
	}

	before := estimateTokens(applied)
	if before <= pol.MaxInputTokens {
		return applied, nil
	}

	prevThrough := 1
	if sum != nil {
		prevThrough = sum.ThroughSeq
	}
	cut := summaryCut(raw, prevThrough)
	if cut == 0 {
		e.logger.Warn("runtime: nothing eligible to summarize, falling back to truncation", "run_id", run.ID)
		return applied, nil
	}

	text, usage, err := e.summarize(ctx, raw, sum, prevThrough, cut)
	if err != nil {
		e.logger.Warn("runtime: summarizing history failed, falling back to truncation", "run_id", run.ID, "error", err)
		return applied, nil
	}
	if err := e.store.SaveContextSummaryWithUsage(ctx, run.ID, cut, text, usage); err != nil {
		e.logger.Warn("runtime: saving context summary failed, falling back to truncation", "run_id", run.ID, "error", err)
		return applied, nil
	}
	next, err := applySummary(raw, &store.ContextSummary{RunID: run.ID, ThroughSeq: cut, Text: text})
	if err != nil {
		// summaryCut only returns cuts applySummary accepts, so this is a bug.
		return nil, fmt.Errorf("runtime: apply new context summary: %w", err)
	}

	after := estimateTokens(next)
	e.logger.Info("runtime: summarized history to fit context budget",
		"run_id", run.ID,
		"through_seq", cut,
		"summarized_messages", cut-prevThrough,
		"tokens_before", before,
		"tokens_after", after,
		"summarizer_input_tokens", usage.InputTokens,
		"summarizer_output_tokens", usage.OutputTokens,
	)
	e.emit(Event{
		Kind:               EventCompaction,
		TokensBefore:       before,
		TokensAfter:        after,
		SummarizedMessages: cut - prevThrough,
	})
	return next, nil
}

// summaryCut picks the through_seq for a new summary: the latest message
// boundary applySummary would accept that is past prevThrough (so there
// is something new to summarize) and leaves the minProtectedUnits newest
// units out of the summary, like fitHistory's protectedUnits. 0 means no
// such boundary exists.
func summaryCut(msgs []message.Message, prevThrough int) int {
	units := splitUnits(msgs)
	for ui := len(units) - 1 - minProtectedUnits; ui >= 1; ui-- {
		n := units[ui].end
		if n <= prevThrough {
			break
		}
		if n >= 2 && n < len(msgs) && msgs[n].Role == message.RoleAssistant {
			return n
		}
	}
	return 0
}

// summarize asks the agent's own model to summarize raw's messages
// prevThrough+1..cut (seq numbering; raw[prevThrough:cut]), folding in
// prev, the earlier summary, if any. The history goes in as one
// transcript message rather than as real turns, so the summarizer sees
// no tool_use/tool_result pairing to get wrong and is offered no tools.
func (e *Engine) summarize(ctx context.Context, raw []message.Message, prev *store.ContextSummary, prevThrough, cut int) (string, store.ContextSummaryUsage, error) {
	var b strings.Builder
	b.WriteString("Original request:\n")
	b.WriteString(messageText(raw[0]))
	if prev != nil {
		b.WriteString("\n\nEarlier summary (covers the conversation before the transcript below):\n")
		b.WriteString(prev.Text)
	}
	b.WriteString("\n\nConversation to summarize:\n")
	b.WriteString(renderTranscript(raw[prevThrough:cut]))

	callStart := time.Now()
	resp, err := e.provider.Complete(ctx, provider.Request{
		Model:     e.cfg.Model,
		System:    summarizerSystem,
		Messages:  []message.Message{message.Text(message.RoleUser, b.String())},
		MaxTokens: summaryMaxTokens,
		NumCtx:    e.cfg.NumCtx,
		Think:     e.cfg.Think,
	})
	if err != nil {
		return "", store.ContextSummaryUsage{}, err
	}
	// Usage is returned even when the text turns out unusable below: the
	// call was still paid for, though a summary that isn't saved has no
	// row to record it on.
	usage := store.ContextSummaryUsage{
		InputTokens:  resp.Usage.InputTokens,
		OutputTokens: resp.Usage.OutputTokens,
		LatencyMS:    time.Since(callStart).Milliseconds(),
	}
	var out strings.Builder
	for _, blk := range resp.Content {
		if blk.Type == message.BlockText {
			out.WriteString(blk.Text)
		}
	}
	text := strings.TrimSpace(out.String())
	if text == "" {
		return "", usage, fmt.Errorf("summarizer returned no text")
	}
	return text, usage, nil
}

func messageText(m message.Message) string {
	var parts []string
	for _, b := range m.Content {
		if b.Type == message.BlockText && b.Text != "" {
			parts = append(parts, b.Text)
		}
	}
	return strings.Join(parts, "\n")
}

// renderTranscript flattens msgs to plain text for the summarizer.
func renderTranscript(msgs []message.Message) string {
	var b strings.Builder
	for _, m := range msgs {
		for _, blk := range m.Content {
			switch blk.Type {
			case message.BlockText:
				if blk.Text == "" {
					continue
				}
				fmt.Fprintf(&b, "%s: %s\n", strings.ToUpper(string(m.Role)), clip(blk.Text, maxTranscriptField))
			case message.BlockToolUse:
				fmt.Fprintf(&b, "ASSISTANT called %s with %s\n", blk.Name, clip(string(blk.Input), maxTranscriptField))
			case message.BlockToolResult:
				label := "TOOL RESULT"
				if blk.IsError {
					label = "TOOL ERROR"
				}
				fmt.Fprintf(&b, "%s: %s\n", label, clip(blk.Content, maxTranscriptField))
			}
		}
	}
	return b.String()
}

// clip truncates s to at most max bytes on a rune boundary.
func clip(s string, max int) string {
	if len(s) <= max {
		return s
	}
	cut := max
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut] + fmt.Sprintf("… [%d more bytes]", len(s)-cut)
}
