# PLAN.md — `limits.context.on_overflow: compact`

Goal: when a run's history exceeds `limits.context.max_input_tokens`, replace the
older part of it with an LLM-written summary instead of mechanically shrinking or
dropping it (`truncate`). Today `compact` is accepted by `ContextConfig.validate`
(`internal/config/validate.go:350`) but rejected with "not yet supported".

## Decisions already made

- **Summarizer:** the agent's own provider and model. There is no new config field.
- **Scope:** summarize the units between the first unit (the original request) and the
  `minProtectedUnits` (2) newest units. These are the same units `protectedUnits`
  (`internal/runtime/context.go`) already refuses to touch.
- **On summarization failure:** fall back to `truncate` for that turn, log a warning, and
  carry on. The run does not fail.

## Constraints from the existing design (`docs/DESIGN.md`, context-budget section)

1. **Resume must be deterministic.** A run resumed after a restart must rebuild the same
   request it would have built before. So the summary is persisted and never recomputed.
2. **SQLite keeps the full history.** `ListMessages` and `runs get` still show everything
   that happened. Compaction changes only the outbound request.
3. **Validate at load time.** A config the engine can't honor is rejected when loaded.
   Ground rule 3 is why `compact` is rejected today.
4. **`MaxInputTokens == 0` stays a byte-for-byte no-op.**
5. **Tool-call pairing.** An assistant `tool_use` is never separated from its `tool_result`.
   `splitUnits` encodes this, so a summary boundary must fall on a unit boundary.

## Unfamiliar territory

Nothing outside the stack the repo already uses. The only new pieces are:
- **A schema migration with real DDL.** Versions 2 and 3 in `internal/store/migrate.go` are
  the precedent. Version 2 added columns, and version 3 was an empty bump. This will be
  version 4, and it needs an `ALTER`/`CREATE` plus matching `schema.sql` changes.
- **Role alternation for the summary message.** Anthropic and Gemini are strict about
  consecutive same-role messages, and each provider translator handles it differently.
  Phase 2 settles this per provider before anything depends on it.

## Phase 1 — Persist summaries (storage only, no behavior change)

- Bump `schemaVersion` to 4 and add a migration plus `schema.sql` entry for a
  `context_summaries` table: `run_id`, `through_seq` (the last message seq the summary
  covers), `text`, `created_at`. `PRIMARY KEY (run_id, through_seq)`.
  - This is a table rather than the single column `docs/DESIGN.md` mentions, because
    summaries stack. A later compaction summarizes the earlier summary plus newer units,
    and the latest row wins. Update DESIGN.md to say so.
- Add Store methods in `internal/store/store.go`: save a summary, and fetch the latest one
  for a run (nil if none).
- Tests in `store_test.go` and `migrate_test.go`: round-trip, latest-wins, an old DB migrates
  cleanly, and `TestMigrationsAreOrdered` still passes.
- **Done:** `go test -race ./...` is green, and an existing v3 database opens and migrates.
  The engine ignores the new table, so there is no user-visible change.
- Ships alone safely. An older binary opening a v4 DB gets the existing "newer than this
  binary supports" error.

## Phase 2 — Apply a stored summary when building the request

- In `stepModel` (`internal/runtime/runtime.go:709`), after `ListMessages`, load the latest
  summary. Build the request as: first unit, then the summary, then units after `through_seq`.
  This is a pure function of persisted state, like `fitHistory`, so it is deterministic on resume.
- Add a pure function next to `fitHistory` in `context.go` that does the substitution.
  It validates that `through_seq` lies on a unit boundary and returns an error if not.
- Decide how the summary is injected (a user message with a clear marker prefix, or folded
  into the first user message). Check this against each translator: `anthropic.go`,
  `openai.go`, `gemini.go` and `ollama.go`.
- `fitHistory` still runs afterward as a safety net.
- Tests in `context_test.go`: substitution, boundary validation, and idempotence (the same
  input gives the same output). Add a provider-translation test per provider for the
  summary message's shape. Use the `replay` provider where possible.
- **Done:** a hand-seeded summary row changes the request a run sends, `runs get` still shows
  full history, and each provider translator accepts the resulting message sequence.

## Phase 3 — Generate summaries on overflow

- In `enforceContextBudget` (`context.go:263`), add an `OnOverflow == "compact"` branch.
  - If the estimate is under budget, do nothing.
  - Otherwise select the eligible units with `splitUnits` and `protectedUnits`, and call
    the engine's provider once. The prompt asks for a faithful summary of the facts,
    decisions and tool results that later turns depend on.
  - Persist the summary with `through_seq`, then rebuild the request via Phase 2's function.
- Use a dedicated provider request: no tools, a modest `MaxTokens`, and the same
  retry/backoff path as `e.complete`.
- On summarizer error, fall back to `fitHistory` (truncate), log a warning, and persist
  nothing. A cancelled or timed-out context still propagates as usual.
- Emit `EventCompaction`, extended with a kind or flag so consumers can tell summary from
  truncate. Update the SSE switch in `internal/api/stream.go`, `pkg/agentforge/events.go`
  and the CLI printer.
- Remove the load-time rejection in `config/validate.go`, update the doc comment in
  `config/schema.go:160`, and flip the `config_test.go:803` case into an accept case.
- Tests in `context_test.go` and `runtime_test.go`, using the replay provider: overflow
  triggers one summary call, the next turn reuses it with no extra call, a second overflow
  produces a rolling summary, a failing summarizer falls back to truncate, and a resume mid-run
  rebuilds an identical request.
- **Done:** an agent with `on_overflow: compact` completes a long tool-heavy run (an
  `examples/` agent such as log-investigator) under a small budget. It makes a bounded
  number of summary calls, and `go test -race ./...` and the golangci-lint CI job are green.

## Phase 4 — Docs

- README's limits section and the "Not yet" paragraph (`README.md:516`) lose `compact`.
- `docs/DESIGN.md`: replace the Phasing paragraph with the real design (table rather than
  column, the fallback, how the summary is injected).
- Add a `compact` example to one of the `examples/` agents.
- **Done:** the docs match behavior, and the example loads via `agentforge agents`/`run`.

## Deferred

- **Separate summarizer model** (`summary_model`): the same-model choice is simpler, and the
  field can be added later without breaking anything.
- **Exact token counting for the summary:** the estimator stays character-based
  (`charsPerToken = 4`), as in the existing design.
- **Compacting inside a single oversized turn:** a lone huge tool result still goes through
  the shrink pass. Summarizing within a unit would break the tool-call pairing.
- **User-tunable protected-unit count:** keep `minProtectedUnits = 2` until real use shows it
  needs to change.
- **Re-summarizing from the full history on a changed prompt:** summaries are append-only
  and never regenerated, to preserve deterministic resume.
