# AgentForge design notes

Several doc comments in this codebase point at `PLAN.md` — a design document from
early development that was never committed to this repository. Rather than either
deleting those references or inventing a fake history, this file replaces it: same
section numbers the comments already cite, describing the system as it exists today.

## Ground rules

The codebase consistently follows five conventions. They aren't enforced by a linter;
they're conventions a reviewer can check a change against.

1. **Persisted state machine.** Nothing about a run lives only in memory. Every
   `Engine.Step` call loads state from SQLite, performs exactly one transition, and
   writes it back — see §5. This is what makes resume-after-restart free instead of a
   separate feature.
2. **No shell, ever.** A `command:`-backed tool's `argv` is passed to `exec.Command`
   as discrete arguments — never through `/bin/sh -c`. A rendered template value
   containing `;`, spaces, or `$(...)` arrives as one inert argument. See
   `internal/tools/command.go`.
3. **Fail at load time, not at use time.** A missing `${ENV_VAR}`, an invalid schema,
   an unresolvable `api_key` — all of these are load errors. The goal is that a
   misconfigured agent never gets partway into a run before the problem surfaces.
4. **Nothing runs unattended without an explicit policy decision.** Every tool call
   is evaluated against `approvals` before it executes (§5), and command-backed tools
   default to requiring approval even under `approvals.mode: never`, because handing
   a model unguarded process execution isn't a safe default to fall into silently.
5. **Unknown keys are load errors, not silently ignored typos.** Config parsing uses
   `yaml.UnmarshalStrict`; a stray or misspelled key fails the same way a missing
   required field would.

## §4 — YAML agent config schema

`internal/config/schema.go` defines the structs; loading is YAML → JSON (via
`sigs.k8s.io/yaml`) → strict struct decode (`internal/config/load.go`). `${VAR}`
references are resolved by reflecting over every string field (`internal/config/env.go`)
so a typo'd secret fails at load, matching ground rule 3.

Top-level keys: `name`, `model`, `instructions`, `mcp`, `tool_definitions`, `tools`,
`approvals`, `limits`, `output`, `tool_policy`, `retry`. See `README.md`'s
"Agent config" section for the annotated example; `internal/config/validate.go` is the
authoritative source for cross-field rules (duplicate namespaces, literal-host
requirements on templated URLs, provider-specific `api_key` requirements, and so on).

## §5 — The run state machine

`internal/runtime/runtime.go` is the core. States: `ready_for_model`,
`awaiting_approval`, `ready_for_tools`, `completed`, `failed`, `cancelled`,
`interrupted` (§16). `Engine.Step` dispatches to `stepModel`, `stepTools`, or
`stepAwaitingApproval` based on the run's persisted state, and every path ends in
exactly one write to the `runs` table (ground rule 1).

- `stepModel` calls the provider, persists the assistant turn, validates any tool
  calls it made (malformed calls trigger a bounded self-correction loop — see
  `maxRepairAttempts`), evaluates the approval policy per call, and transitions to
  `ready_for_tools` or `awaiting_approval` — or, if the provider call exhausted its
  retry budget (§16), `interrupted` instead of `failed`.
- `stepTools` executes every settled call (respecting `tool_policy` timeouts),
  persists results, and returns to `ready_for_model`.
- `stepAwaitingApproval` is lazy: there is no background timer polling for an
  elapsed approval timeout. Whoever next calls `Step` (a CLI command, an API request)
  discovers the timeout and resolves it, consistent with ground rule 1 — state is
  re-evaluated from persisted data, not ticked by a goroutine.

Callers loop on `Step` until it returns a terminal state, `awaiting_approval`, or
`interrupted`; see `internal/cli/localrun.go`, `internal/api/handlers.go`, and
`internal/api/stream.go` for the three current drive loops.

## §8 — MCP process supervision and namespacing

`internal/mcp/server.go` and `registry.go`. One long-lived subprocess per **unique
config** — keyed by a hash of command + sorted env, not by the `mcp:` entry's name —
so two YAML entries with identical configs share one process instead of spawning a
redundant duplicate. Connection is lazy (first tool call, not agent load) with
exponential backoff on failure.

Tool names are namespaced as `<mcp-entry-name>.<bare-tool-name>` (e.g.
`github.search`) before the model ever sees them. The namespace comes from the
config's `mcp[].name`, not the server's own identity, so the same physical server
connected twice under different names produces two independent tool namespaces with
nothing to reconcile.

## §9 — HTTP API

`internal/api`. Auth is opt-in (`--auth-token`, see §15) — the daemon defaults to
`127.0.0.1` with no token, which is a reasonable boundary on its own as long as it
stays loopback-only. Routes create/list/inspect agents and runs, drive a
run to its next stop point (`POST .../run`), stream progress over SSE
(`POST .../stream`), and resolve pending approvals (`POST /v1/runs/{id}/approve`).
Every handler reconstructs its `runtime.Engine` from the run's persisted YAML
(`buildEngineForRun`) rather than holding one in memory, again per ground rule 1.

## §11 — Testing approach

The dominant pattern is **fixture replay**: a scripted fake implementing
`provider.Provider` (`fakeProvider` in `internal/runtime/runtime_test.go`) returns a
pre-defined sequence of responses, so state-machine behavior — repair loops,
approval evaluation, timeout handling — is tested deterministically and fast,
without a live model. The two "integration" tests
(`internal/runtime/anthropic_integration_test.go`,
`internal/runtime/gemini_integration_test.go`) apply the same idea one level down:
they drive a real `provider.Anthropic`/`provider.Gemini` against an `httptest.Server`
emulating the real wire protocol, rather than the fake `Provider` interface, so a
message-translation bug on a resumed turn — the class of bug most likely to only
appear on the second round trip — actually gets exercised. Neither test requires a
live API key or network access; both run in CI.

Tests that need `npx` (`internal/mcp/mcp_test.go`, `internal/api/api_test.go`)
self-skip when it isn't on `PATH`, so the suite degrades gracefully rather than
failing hard in an environment without Node installed.

## §12 — Eval harness

`internal/eval` + `agentforge eval` apply the same fixture-replay idea from §11
one level up: instead of asserting on `runtime.Engine` behavior from Go, an eval
*suite* (`examples/evals/*.yaml`) names a real agent config and a list of scripted
conversations, and asserts on the same data every run already persists —
`runs.state`, `runs.turn_count`, `runs.repair_count`, `tool_calls.tool_name`, the
final assistant message's text — rather than inventing new runtime machinery to
observe. `internal/provider/replay` (`Provider`/`Recorder`) is `fakeProvider`
promoted out of `_test.go`, so eval and the runtime's own tests share one
scripted-provider implementation.

Two modes: `--replay` (default, and the only mode CI runs) loads a fixture from
`testdata/fixtures/<suite>/<case>.json` for every case's model responses — no live
model, no API key. `--live` drives a real model instead, through the agent
config's own provider unless `--model` overrides it (repeatable, for a
provider/model comparison matrix); `--live --record` saves what it produced as the
fixture a later `--replay` run of the same suite will load. A case's tool calls are
always real — MCP or `tool_definitions:`-backed — even in `--replay` mode: only the
model leg is scripted, so `examples/evals/weather.yaml` still exercises the actual
Open-Meteo HTTP calls its agent makes. That's a real, deliberate CI dependency on
outbound network to a free, keyless API, not an accident — see the "Eval (replay)"
step in `.github/workflows/ci.yml`.

## §13 — Observability

`internal/store/migrate.go` is the schema migration runner: `schema.sql` always
describes the *current* schema, and `CREATE TABLE IF NOT EXISTS` only helps a
brand-new database reach it — an existing one needs `ALTER TABLE`, which
`migrateSchema` applies in order from whatever `schema_version` it's on up to the
binary's `schemaVersion`, opening the database file directly rather than requiring
a separate migration command. `provider.Usage` (input/output tokens) and per-call
latency, both collected by every provider already, are persisted alongside the
assistant message that produced them (`messages.input_tokens/output_tokens/
latency_ms`, via `Store.AppendMessageWithUsage` — every other role's message stays
at 0) rather than discarded once `stepModel` reads them; `tool_calls.duration_ms`
does the same for how long a tool call took to execute. `Store.Stats` aggregates
both across a run's history into what `agentforge runs stats` reports: success
rate, average turns and tool calls per run, tool failure rate, and token spend —
a query layer over data every run already persists, not new tracking. `runs get`
and the HTTP API's run trace (`GET /v1/runs/{id}`) surface the same per-message/
per-call numbers via `Store.ListMessagesDetailed`.

`internal/runtime` previously had no log line anywhere in the run loop. `Engine`
now takes an optional `Config.Logger` (nil defaults to `slog.Default()`, matching
`mcp.NewRegistry`/`api.NewServer`'s existing convention) and logs a run's start and
every state transition — `Step`'s own dispatch, not each of `stepModel`/
`stepTools`/`stepAwaitingApproval` individually, since Step is the one place every
transition already passes through regardless of which of the three actually ran —
with a `run_id` field so a multi-run process's log can be filtered to one run.
`internal/api`'s `Handler()` wraps its mux in a logging middleware
(`logRequests`) that logs method, path, status, and duration for every request,
including streaming ones — `statusWriter` forwards `Flush()` to the underlying
`http.ResponseWriter` specifically so wrapping it doesn't break `handleStreamAgent`'s
SSE responses, which type-assert the writer they're given to `http.Flusher`.

## §14 — Public SDK (`pkg/agentforge`)

Before this, every package was `internal/`, so `agentforge` as a module had zero
importable surface — `internal/cli` and `internal/api` were each their own
independent wiring of `internal/agent.Build` + `internal/runtime.Engine` +
`internal/store`, and nothing outside the module could reach the runtime directly.
`pkg/agentforge` is that same wiring exported: `Load` parses a config and opens the
same local store the CLI uses (`~/.agentforge/agentforge.db` by default), and
`Agent.Run`/`Resume`/`Approve`/`Deny`/`Cancel` map directly onto
`runtime.Engine.Run`/`RecordApproval`/`Cancel` — a fresh `*runtime.Engine` per call
via `agent.Build`, not one cached and shared across calls, since `Engine.OnEvent`
overwrites a single callback field and two concurrent `Agent.Run` calls sharing one
engine would race on it.

Designing this surface is what motivated collapsing the three near-identical drive
loops into `runtime.Engine.Run` (§ the lifecycle-holes work) — the SDK needed
exactly one "step until a stop point" call, and duplicating internal/cli's
bespoke one would have meant a fourth copy, not a third.

## §15 — Security hardening

`internal/mcp/server.go`'s `connect` used to build an MCP subprocess's environment
with `os.Environ()` directly — every MCP server, a process whose behavior a model
influences, inherited every secret the daemon's own environment held. It now uses
the same minimal-environment pattern `internal/tools/command.go` already used for
`command:`-backed tools (`PATH`/`HOME`/`LANG` plus whatever the server config's own
`env:` adds) — same reasoning, independently duplicated rather than shared, since
each package decided it on its own before either was aware of the other and there's
no third caller yet to justify moving it somewhere shared.

`runtime.Engine.RegisterTool` used to silently overwrite a name collision — a
`tool_definitions` entry named e.g. `github.foo` could shadow MCP server
`github`'s `foo` tool (or the reverse, depending on registration order) with no
signal that happened, which is worse than a load-time error: the model believes
it's calling one implementation while a different one actually runs. It now
returns an error on a collision, and `agent.Build` propagates it.

`internal/api`'s auth is bearer-token, opt-in via `--auth-token` /
`api.Serve`'s/`api.NewServer`'s `authToken` parameter — empty (the default)
disables it entirely, matching the daemon's pre-auth behavior exactly.
`Server.requireAuth` wraps the mux (inside `logRequests`, so an unauthenticated
attempt is still logged) and exempts only `/healthz`; the token comparison uses
`crypto/subtle.ConstantTimeCompare` rather than `==`; `Serve` logs a startup
warning when no token is set and `--addr` isn't loopback-only
(`isLoopbackAddr`), since that combination is the one this was actually meant to
prevent.

## §16 — Provider retry and the `interrupted` state

Before this, a run's resumability (ground rule 1) covered a killed *process* but not
a failed *provider call*: any error from `stepModel`'s call to the provider — a 429
rate limit, a momentary 503 — landed the run in `StateFailed`, permanently, even
though every byte needed to continue was already sitting in SQLite. `internal/provider`
had no retry anywhere; `httputil.go`'s `decodeResponse` and each provider's `Complete`/
`Stream` folded every non-200 straight into an untyped `fmt.Errorf`.

**Typed errors.** `internal/provider/errors.go`'s `*Error` (`Provider`, `StatusCode`,
`Message`, `RetryAfter`, `Err`) replaces those `fmt.Errorf` calls, rendering identically
to the old strings (`runs.error` is persisted user-facing text, so this had to be a
provable no-op on its own). `(*Error).Retryable()` treats 408/425/429/500/502/503/504/529
and a transport failure (`StatusCode == 0`) as transient; everything else (400/401/403/
404/413/422) as permanent — retrying a bad API key would just fail identically forever.
`RetryAfter` comes from the `Retry-After` header (Anthropic, OpenAI) or, for Gemini
(which sends the delay in the error body instead, as a `google.rpc.RetryInfo` detail),
`geminiRetryDelay`.

**The retry decorator.** `internal/provider/retry.go`'s `WithRetry(p Provider, pol
RetryPolicy, logger)` wraps a `Provider`, not `Engine.stepModel` and not each provider
individually — a decorator keeps the state machine free of HTTP semantics, and avoids
four near-duplicate retry loops the way `decodeResponse` already avoided four duplicate
status-check tails. Backoff is exponential with equal jitter, capped at `MaxDelay`, and
stops **before** sleeping past `ctx`'s own deadline rather than letting `limits.timeout`
expire mid-sleep and misreport a timeout as the cause instead of the retryable error
that actually triggered it. `MaxAttempts <= 1` is a strict passthrough — no wrapping, no
logging — which is what makes an agent with no `retry:` block (or `max_attempts: 1`)
provably behave exactly as if the decorator weren't there.

Retrying a model call is safe *by construction*: `stepModel`'s provider call is the only
externally-observable action in the run loop with no side effects — tools only execute
after a separate persisted `ready_for_tools` transition (`stepTools`) — so a duplicate
call can never double-execute a tool, only cost extra tokens. That's also why retrying is
on by default (`agent.go`'s `defaultRetryMaxAttempts = 3`, `defaultRetryOnNetworkErr =
true`): unlike `tool_policy` or `output`, which each added a *new* terminal outcome a run
could reach, retry adds none — a run that fails today still fails, just later. Streaming
retries establishment only (the `Stream()` call itself): every provider's `Stream` checks
`StatusCode` before ever constructing a `Stream`, so a retryable failure is always caught
pre-first-token, never mid-stream, which is what makes retrying the call safe without
risking a duplicate token reaching `Engine.emit`.

**`StateInterrupted`.** When a call's retry budget runs out on what looked like a
transient error, `stepModel` lands the run in `StateInterrupted` instead of
`StateFailed` — non-terminal, resumable (`agentforge runs resume`, `POST
/v1/runs/{id}/resume`, `Engine.Run`/`Step`), since the condition may have cleared by
the time someone looks again. `Step`'s dispatch treats it exactly like
`ready_for_model` (one shared `case`), which is the entire resume mechanism — there's
no assistant message to redo, since the interrupted call never produced one. That's
also why `stepModel` deliberately does *not* increment `run.TurnCount` for an
interrupted call: charging a turn against `limits.max_turns` for a call that never
reached the model would erode a resumable run's turn budget across repeated outages.
A run stays cancellable while interrupted (`endRun`'s terminal switch deliberately
excludes it) — an outage a user doesn't want to wait out shouldn't require
resume-then-cancel just to stop. `Config.OnRetriesExhausted` (`retry.on_exhausted` in
YAML) is the opt-out: `"fail"` restores the pre-retry behavior of ending the run
outright instead.

No migration was needed for the new state value — `runs.state` is a plain `TEXT`
column with no `CHECK` constraint (`schema.sql`) — but `schemaVersion` still bumped to
3 with an empty-`stmts` migration, purely so an older binary opening a database that
already has `interrupted` runs in it gets `migrateSchema`'s existing "newer than this
binary supports" error instead of hot-looping forever on a state its own `Step`/`Run`
predate.

## §17 — Context budget (`limits.context`)

§16 closed the gap between a run's resumability (ground rule 1) and a *transient*
provider failure. It left a second gap untouched: `stepModel` sends `ListMessages`'
entire history to the provider every turn with no budget at all, so a tool-heavy run
grows its own request until it hits a context-length rejection — and that rejection is
**permanent** (`(*provider.Error).Retryable()` doesn't cover 400), so it lands in
`StateFailed`, not `StateInterrupted`, despite every byte needed to continue already
being in SQLite, same as the problem §16 solved, just one layer earlier. On Ollama —
the default provider in every example config — there's no error at all: it silently
truncates at `model.num_ctx`, so the model quietly loses the start of the conversation
with no signal to the operator.

**The policy.** `internal/runtime/context.go`'s `ContextPolicy{MaxInputTokens,
OnOverflow}` is `agent.Build`'s translation target for `limits.context`
(`config.ContextConfig`), same shape as `ApprovalPolicy`/`ToolPolicy`. The zero value
(`MaxInputTokens` 0) is a no-op by construction — `fitHistory` and
`Engine.enforceContextBudget` both short-circuit on it before doing anything — so an
agent with no `limits.context` block gets byte-for-byte identical behavior to a build
of agentforge that never had this field at all, the same bar §16's retry passthrough
(`MaxAttempts <= 1`) and ground rule 3's validate-at-load discipline both hold
elsewhere in this codebase.

**No real tokenizer.** `estimateTokens` is a character-ratio estimate
(`charsPerToken = 4`, rounded up), not an exact count: `CGO_ENABLED=0` rules out the
cgo-backed tokenizers, and a single exact count isn't available anyway across four
providers with four different vocabularies. Rounding up is deliberate — undercounting
chars-per-token overcounts tokens, the safe direction for a budget whose only job is
to stay under a limit, not to bill precisely. Image bytes are excluded from the
estimate: `anthropicToolResultContent`'s `keepImages` (`internal/provider/
anthropic.go`) already collapses a tool result's images to a text summary on every
message but the newest, so at most one turn ever carries real image bytes, and that
turn's actual vision-token cost doesn't scale linearly with base64 length anyway —
counting it would misestimate without meaningfully improving the budget's actual job,
catching accumulated tool-result text.

**The two-pass elision policy.** `fitHistory` operates on `unit`s — a contiguous
one- or two-message run that must be kept or dropped together, because in settled
history (the only kind `stepModel` ever calls it on) an assistant message with a
`tool_use` is always immediately followed by the `RoleTool` message carrying its
result. Splitting the two would orphan one side of that pairing, which every
provider's translator either hard-rejects (`toGeminiContents`' `functionResponse.name`
lookup — "a hard 400 if empty") or silently mistranslates. `protectedUnits` marks the
very first unit (the run's original request) and the `minProtectedUnits` most recent
ones as permanently off-limits, so the model never loses the thread of what it was
just doing even under an aggressive budget. Within what's left, elision runs in two
passes, oldest-eligible-first: shrink a `tool_result` body down to a byte-count marker
in place first (every pairing stays present, just smaller — cheaper to the model's
continuity than losing a turn outright), and only drop whole units outright if
shrinking wasn't enough (a large plain-text assistant reply with no tool call has
nothing for the shrink pass to touch). Dropping a unit never happens if shrinking it
already reached budget — `fitHistory`'s `fits()` check runs before each unit is even
considered.

**`on_overflow: fail` skips elision entirely**, by design: it's for an operator who
wants to know a run can't continue under its configured budget, not have agentforge
decide what to drop on its own behalf. `Engine.enforceContextBudget` checks the raw
estimate against the budget *before* ever calling `fitHistory`, and ends the run in
`StateFailed` — not `StateInterrupted` — if it's over. This is §16's argument applied
in reverse: `interrupted` exists for a condition that may clear by the time someone
looks again, whereas resuming an over-budget run would rebuild the identical
oversized request and fail identically; there's nothing to wait out.

**SQLite is never touched.** `fitHistory` takes the slice `ListMessages` already
returned and returns a new one; it has no store handle, can't acquire one, and
`stepModel` only ever reassigns its local `msgs` variable with the result. The
persisted history a resumed run rebuilds its request from, and everything `runs
get`/`GET /v1/runs/{id}` show, is exactly what actually happened — a compaction
shrinks what the provider receives this turn, never what's on disk. `EventCompaction`
(`internal/runtime/events.go`) reports when that happened, flowing through the same
`OnEvent` mechanism `token`/`tool_call`/`tool_result` already use — out through
`handleStreamAgent`'s SSE switch (`internal/api/stream.go`, unlabeled frames an older
client can't parse are simply events it never subscribed to) and `pkg/agentforge`'s
`WithEvents` — plus one `Config.Logger` line, matching §13's per-transition logging
convention.

**`on_overflow: compact`.** LLM-generated summarization, built on top of `truncate`
rather than beside it. `Engine.compactHistory` (`internal/runtime/compact.go`) runs ahead
of `enforceContextBudget`: it applies the run's latest stored summary, and only if the
result is still over budget does it write a new one. `summaryCut` picks the newest message
boundary that keeps `minProtectedUnits` units out of the summary, leaves the very first
message alone, and is followed by an assistant message. The last condition is what lets
`applySummary` fold the summary into the *first* user message as an extra text block
instead of inserting a message of its own: the request's role alternation then stays
exactly what the stored history's would be with the middle removed, which Anthropic and
Gemini require and OpenAI/Ollama tolerate.

The summary is persisted (ground rule 1) in its own table, `context_summaries`
(schema version 4), keyed `(run_id, through_seq)` — a table rather than a column on
`runs` because summaries stack: a later one is written from the earlier summary plus the
messages after it, and the highest `through_seq` wins. It is saved *before* it is applied,
and rows are append-only, so a resumed run rebuilds the request the interrupted one sent
instead of paying for a different summary. `messages` is never touched; `runs get` still
shows everything.

The summarizer is the agent's own provider and model, called once with no tools and the
older history rendered as a plain-text transcript in a single user message (each tool
input/result clipped to 2000 bytes so the summarization request itself can't overflow).
Handing it the history as real turns would reintroduce the tool_use/tool_result pairing
constraint for no benefit. Any failure — no eligible cut, the call, the save — logs and
falls through to `fitHistory`, so compact is `truncate` plus a best-effort upgrade and
never fails a run `truncate` would have fit; a stored summary that doesn't fit the history
it's applied to is ignored the same way, since failing would fail identically on every
resume. The summarizer call's token usage and latency are stored on the summary row itself
(schema version 5 adds the columns, via `addColumnIfMissing` because a database older
than v4 already gets them from `schema.sql`) and `Stats` adds them to a run's totals,
broken out separately. A call whose result is discarded has no row to carry its usage, so
it goes uncounted. Known gap: `on_overflow: compact` has no separate summarizer-model
setting.
