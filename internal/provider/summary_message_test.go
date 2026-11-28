package provider

import (
	"strings"
	"testing"

	"github.com/aptnrg007/AgentForge/internal/message"
)

// A compacted request (runtime.applySummary) folds its summary into the
// first user message as a second text block. Every translator must keep
// the original request and the summary both, in order, on that one
// message, without disturbing the roles after it.
func summaryFoldedHistory() []message.Message {
	return []message.Message{
		{Role: message.RoleUser, Content: []message.ContentBlock{
			{Type: message.BlockText, Text: "investigate"},
			{Type: message.BlockText, Text: "\n\n[Summary of the earlier conversation]\nfound X"},
		}},
		{Role: message.RoleAssistant, Content: []message.ContentBlock{
			{Type: message.BlockToolUse, ID: "c1", Name: "t", Input: []byte(`{}`)},
		}},
		{Role: message.RoleTool, Content: []message.ContentBlock{
			{Type: message.BlockToolResult, ToolUseID: "c1", Content: "ok"},
		}},
	}
}

func TestToAnthropicMessages_summaryFoldedIntoFirstMessage(t *testing.T) {
	out := toAnthropicMessages(summaryFoldedHistory())
	if len(out) != 3 || out[0].Role != "user" || out[1].Role != "assistant" || out[2].Role != "user" {
		t.Fatalf("roles = %+v, want user, assistant, user", out)
	}
	if len(out[0].Content) != 2 || out[0].Content[0].Text != "investigate" || !strings.Contains(out[0].Content[1].Text, "found X") {
		t.Errorf("first message content = %+v", out[0].Content)
	}
}

func TestToGeminiContents_summaryFoldedIntoFirstMessage(t *testing.T) {
	out := toGeminiContents(summaryFoldedHistory())
	if len(out) != 3 || out[0].Role != "user" || out[1].Role != "model" || out[2].Role != "user" {
		t.Fatalf("roles = %+v, want user, model, user", out)
	}
	if len(out[0].Parts) != 2 || out[0].Parts[0].Text != "investigate" || !strings.Contains(out[0].Parts[1].Text, "found X") {
		t.Errorf("first content parts = %+v", out[0].Parts)
	}
}

func TestToOpenAIMessages_summaryFoldedIntoFirstMessage(t *testing.T) {
	out := toOpenAIMessages("", summaryFoldedHistory())
	if len(out) != 3 || out[0].Role != "user" || out[1].Role != "assistant" || out[2].Role != "tool" {
		t.Fatalf("roles = %+v, want user, assistant, tool", out)
	}
	c := out[0].Content
	if !strings.HasPrefix(c, "investigate\n\n[Summary") || !strings.Contains(c, "found X") {
		t.Errorf("first message content = %q, want request then summary on separate lines", c)
	}
}

func TestToOllamaMessages_summaryFoldedIntoFirstMessage(t *testing.T) {
	out := toOllamaMessages("", summaryFoldedHistory())
	if len(out) != 3 || out[0].Role != "user" || out[1].Role != "assistant" || out[2].Role != "tool" {
		t.Fatalf("roles = %+v, want user, assistant, tool", out)
	}
	if !strings.HasPrefix(out[0].Content, "investigate\n\n[Summary") || !strings.Contains(out[0].Content, "found X") {
		t.Errorf("first message content = %q, want request then summary on separate lines", out[0].Content)
	}
}
