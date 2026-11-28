# AgentForge

![AgentForge](generated-image.png)

A single-binary runtime that turns a YAML file into a running AI agent with MCP tools, an HTTP API, and human approval gates — on your own machine, no cloud account required.

## Quickstart

```
ollama pull qwen2.5-coder:14b
ollama serve

go build -o agentforge ./cmd/agentforge
./agentforge run examples/minimal.yaml -m "what tools do you have?"
```

No signup, no API key, nothing to configure — the config file *is* the agent.

## Why

Every run is a persisted state machine, not a `for` loop: state, messages, and every tool call live in SQLite from the first line of code. That's what makes the rest of this possible without a rewrite —

- **Resumable.** Kill the process mid-run and it picks back up exactly where it left off.
- **Inspectable.** `agentforge runs get <id>` shows the full trace: every message (with its token cost and latency), every tool call (with how long it took), who approved it, what came back. `agentforge runs stats` aggregates that across every run: success rate, avg turns, tool-failure rate, token spend.
- **Gated.** Put a tool behind `approvals.require` and the run pauses until a human says yes — denial doesn't kill the run, it feeds an error back to the model so it can try something else.

```
$ agentforge chat examples/everything-demo.yaml
chatting with everything-demo (ctrl+c to quit)
you: what's the sum of 2 and 40?
agent: calling everything.get-sum({"a":2,"b":40})

approval needed (1/1): everything.get-sum
  args: {"a":2,"b":40}
[y]es  [n]o  [e]dit  [a]pprove all remaining
```

`e` lets you fix sloppy arguments before they run — the thing that makes a 14B local model actually survivable as a tool caller.

## Agent config

```yaml
name: github-assistant

model:
  provider: ollama              # ollama | anthropic | openai | gemini
  name: qwen2.5-coder:14b
  temperature: 0.2
  # api_key: ${ANTHROPIC_API_KEY}   # anthropic/openai/gemini; same ${VAR} resolution as GITHUB_TOKEN below
  # base_url: https://api.groq.com/openai/v1   # openai only — any OpenAI-compatible endpoint
  #                                             # (Groq, Together, xAI/Grok, vLLM, llama.cpp, ...); api_key
  #                                             # is only required when base_url is left unset
  #                                             # (gemini always requires api_key — no self-hosted/no-auth case)

instructions: |
  You are a GitHub assistant. Use the available tools to answer questions
  about repositories.

mcp:
  - name: github
    transport: stdio
    command: ["npx", "-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_TOKEN: ${GITHUB_TOKEN}   # resolved from the environment at load time

tools:
  - "github.*"                  # namespaced glob filter over the MCP tool list

approvals:
  mode: annotated                # never | annotated | always
  require:
    - "github.create_issue"
  auto_approve:
    - "github.get_*"
  timeout: 30m
  on_timeout: deny

# output:                         # optional: validate the final answer against a JSON Schema
#   schema: ./schemas/issue-list.json
#   on_invalid: retry              # retry | fail
#   max_retries: 2

# tool_policy:                     # optional: bound how long a single tool call may run
#   timeout: 30s                   # default for every tool; absent = unbounded (today's behavior)
#   on_timeout: error              # error (default, feed it back to the model) | fail (end the run)
#   overrides:                     # ordered — first matching pattern wins
#     - tools: ["github.*"]
#       timeout: 90s

limits:
  max_turns: 10
  max_tokens: 4096
  # context:                       # optional: a proactive token budget for the
  #   max_input_tokens: 100000      # history sent to the model each turn, so a
  #   on_overflow: truncate         # tool-heavy run shrinks its own request instead
  #                                 # of growing it until a provider rejects it
  #                                 # outright (or, on Ollama, silently truncates at
  #                                 # num_ctx with no error at all). truncate (default)
  #                                 # shrinks/drops the oldest history to fit; fail
  #                                 # ends the run immediately, naming the budget and
  #                                 # the estimate, instead of deciding what to drop.
  #                                 # The full history always stays in SQLite — `runs
  #                                 # get` still shows everything; only the outbound
  #                                 # request shrinks.
```

Unknown keys are load errors, not silently ignored typos. A missing `${GITHUB_TOKEN}` (or `${ANTHROPIC_API_KEY}`) fails at load time with a clear message, not the first time a tool tries to use it — and `provider: anthropic`/`provider: openai`/`provider: gemini` without an `api_key` fails the same way, before any request goes out (an `openai` config with `base_url` set is the one exception — see `examples/openai.yaml`, or `examples/anthropic.yaml`/`examples/gemini.yaml` for the matching Anthropic/Gemini configs). See `examples/minimal.yaml` and `examples/everything-demo.yaml` for working configs — the latter uses the public `@modelcontextprotocol/server-everything` reference server, so it runs with zero credentials. Point any of them at Anthropic, OpenAI, or Gemini instead of Ollama by swapping `model.provider`/`model.name`/`model.api_key`; nothing else in the config changes. `examples/github-assistant.yaml` is this config, runnable as-is with a real `GITHUB_TOKEN`.

## Real agents

Configs against real, credential-free MCP servers, for actually using this rather than kicking the tires:

```
export AGENTFORGE_FS_ROOT=$(pwd)
./agentforge chat examples/filesystem-assistant.yaml   # @modelcontextprotocol/server-filesystem, writes gated behind approval

export AGENTFORGE_MEMORY_PATH=/tmp/notes.json
./agentforge run examples/notes-assistant.yaml -m "remember that I like tea"   # @modelcontextprotocol/server-memory, ungated
./agentforge run examples/codebase-notes.yaml -m "what does this repo do?"     # both servers above, at once — see below

./agentforge run examples/weather.yaml -m "what's the weather in Lisbon?"      # mcp-server-fetch + Open-Meteo, no key
./agentforge run examples/article-digest.yaml -m "digest https://modelcontextprotocol.io/introduction"   # same server, structured output

./agentforge run examples/weather-http.yaml -m "what's the weather in Lisbon?"  # same agent, zero MCP servers — see below
./agentforge run examples/repo-assistant.yaml -m "find every TODO in this repo"  # pauses for approval before running rg
./agentforge run examples/notifier.yaml -m "notify topic agentforge-demo titled Hi saying it works"  # a POST tool_definitions tool — see below

sqlite3 /tmp/shop.db < examples/data/shop.sql
export AGENTFORGE_SQLITE_DB=/tmp/shop.db
./agentforge run examples/sql-analyst.yaml -m "which customer has spent the most?"  # generate SQL, pauses for approval before running it

./agentforge run examples/log-investigator.yaml -m "why did the service start returning 500s?"  # multi-step log investigation, no setup needed

./agentforge run examples/diff-reviewer.yaml -m "review my changes against HEAD"  # three git tools composed on one task
```

The filesystem/notes pair makes a deliberate contrast: the filesystem agent gates every mutating tool (`write_file`, `edit_file`, `move_file`, `create_directory`) behind `approvals.require`; the notes agent has no `approvals` section at all, because gating writes to a local knowledge-graph file would just be friction. `codebase-notes.yaml` puts both of those servers in one config instead of picking one — `fs.*` and `memory.*` are namespaced by each server's own `mcp: name`, so there's nothing to reconcile even though "read a file" and "save a note" come from two unrelated processes; it reads files (read-only tools only, no write/edit/move/create) and records what it learned in the memory graph for a later run to recall.

The weather and digest agents both use the official reference fetch server, which is Python rather than npm — install `uv` once (`curl -LsSf https://astral.sh/uv/install.sh | sh`) and `uvx` runs it with no separate install step. They also make their own contrast, over the same server: `weather.yaml` passes `--ignore-robots-txt` because Open-Meteo's API disallows crawlers by default even though it's a free, key-less API meant for exactly this kind of programmatic call; `article-digest.yaml` fetches whatever URL a user hands it, so it deliberately leaves that flag off and honors each site's robots.txt like a normal browser would.

`weather-http.yaml` is the same agent as `weather.yaml` with no MCP server at all — see "Defining your own tools" below for why. `repo-assistant.yaml` is the `command:` counterpart: it wraps `rg` and `git log` directly, and demonstrates the approval gate every `command:`-backed tool gets by default. `notifier.yaml` is the third corner of `http:` tool_definitions neither of those cover: a `method: POST` with a templated `body:` and header, posting to [ntfy.sh](https://ntfy.sh) — a free, no-signup push-notification service. A topic name is an unauthenticated public channel, not a secret, so pick something distinctive rather than something you'd mind a stranger guessing.

`sql-analyst.yaml`, `log-investigator.yaml`, and `diff-reviewer.yaml` are three more `command:`-only agents, each demonstrating a shape the ones above don't. `sql-analyst.yaml` is the classic tool-plus-reasoning loop — discover schema, generate SQL, execute, interpret — over a local SQLite database (seed one from `examples/data/shop.sql`); `db.tables`/`db.schema` are auto-approved like `repo.log`, but `db.query` stays gated even with `sqlite3 -readonly` making it harmless, because a human should read the model's SQL before it runs. `log-investigator.yaml` is autonomous multi-step investigation over a synthetic incident at `examples/data/service.log` — no setup, no credentials — searching for errors, pulling surrounding context, and correlating timestamps into a root cause; its `logs.window` tool types its line-range arguments as `integer` in `input_schema`, which is what keeps a `sed` range immune to `e`-command shell-out tricks, since input is validated against the schema before any template renders. `diff-reviewer.yaml` shows composition instead of gating: `git.status`, `git.diff`, and `git.show` are all genuinely read-only, so all three are auto-approved, and the interesting part is three tools cooperating on one review rather than any one of them alone.

## Defining your own tools

Every tool an agent can call comes from one of two places: an MCP server (`mcp:` +
`tools:` as a namespaced glob filter over what it advertises), or a `tool_definitions:`
block that declares the tool directly in the config — no server process, no extra
dependency. Reach for a definition when a tool is "make one HTTP call" or "run one
command"; reach for an MCP server when you want something stateful, reusable across
agents, or that exposes many tools behind one connection.

A definition has a `name`, `description`, and `input_schema` — the model sees these
exactly as it would an MCP tool — plus exactly one backend:

```yaml
tool_definitions:
  - name: weather.current
    description: Current conditions for a latitude/longitude.
    input_schema:
      type: object
      required: ["latitude", "longitude"]
      properties:
        latitude: {type: number}
        longitude: {type: number}
    http:                                    # OR command: — never both
      url: https://api.open-meteo.com/v1/forecast
      query:
        latitude: "{{.latitude}}"            # every string field here is a text/template
        longitude: "{{.longitude}}"          # against the tool call's input
        current: temperature_2m,weather_code

  - name: repo.grep
    description: Search the repository for a literal pattern.
    input_schema:
      type: object
      required: ["pattern"]
      properties:
        pattern: {type: string}
    command:
      argv: ["rg", "--json", "--", "{{.pattern}}"]   # exec'd directly — no shell, ever
```

A few things worth knowing before writing one:

- **Templates use `missingkey=error`**: a placeholder the model's input doesn't cover is a
  tool-call error, not a silent empty string — which also means a field referenced in a
  template should be `required` in `input_schema`, or an omitted optional field breaks the
  call. `examples/repo-assistant.yaml`'s `repo.log` requires `path` for exactly this reason.
- **`command:` runs `argv` directly via `exec.Command`** — a rendered value containing
  `;`, spaces, or `$(...)` arrives as one inert argument, never shell-interpreted. `argv[0]`
  (the binary) must be a literal in the config; only later elements may be templated. The
  child process gets a minimal environment (`PATH`/`HOME`/`LANG`), not the daemon's full
  one — add anything else explicitly via `command.env`.
- **`command:`-backed tools are approval-gated by default**, regardless of
  `approvals.mode` — handing the model process execution with no gate isn't a safe
  default. Opt a specific one out with `approvals.auto_approve` (see `repo.log` in
  `examples/repo-assistant.yaml`, which does this because it's read-only in practice).
  `http:`-backed tools follow the normal approval rules.
- **A definition's `url` host must be literal** — a placeholder there would let the model
  retarget the request at an arbitrary server. Placeholders in the path and query are fine.
- **`http:` isn't only GET+query** — `method` (default `GET`), `headers`, and `body` are all
  templated the same way as `query:`, so a `method: POST` with a templated `body:` works
  exactly like you'd expect. See `examples/notifier.yaml`.
- Both backends respect `tool_policy` timeouts and truncate their output the same way
  (default 64 KiB, `max_response_bytes`/`max_output_bytes` to change it).

`examples/weather-http.yaml` and `examples/repo-assistant.yaml` are full working
configs — the `http:` and `command:` sides of the same feature. `examples/notifier.yaml`
adds the `method:`/`body:` corner neither of those exercises.

## Structured output

Point `output.schema` at a JSON Schema file and a run's final answer (not tool calls — a
turn that calls a tool is never validated) has to conform to it before the run completes:

```
./agentforge run examples/structured-output.yaml -m "a story about a lighthouse keeper"
```

`examples/structured-output.yaml` has no tools, to keep the example minimal — for the more
common shape, tools *and* a schema together, see `examples/article-digest.yaml`, which
fetches a page and answers with structured JSON.

If the model's answer violates the schema, the error is fed back as a normal user turn and
the model gets another shot — the same self-correction loop already used for a malformed
tool call, sharing its retry counter (see `runs get`, which shows both kinds of retry in
the trace by their message shape). Three numbers interact:

| | scope | default |
|---|---|---|
| `limits.max_turns` | every model call in the run | 10 |
| `output.max_retries` | consecutive schema violations | 2 |
| (tool-call repair, not configurable) | consecutive malformed tool calls | 2 |

Every retry burns a turn, so `max_turns` is the hard ceiling regardless of how generous
`max_retries` is — a run that keeps violating its schema past `max_turns` fails with "max
turns exceeded," not a schema error. `max_retries: 0` behaves like `on_invalid: fail`: one
attempt, no second chance.

Native enforcement varies by provider: Ollama enforces the schema (via `format`) only when
the agent has no tools registered — constrained decoding makes tool calls impossible on
that turn, so a tool-using agent on Ollama always takes the fallback below, same as
Anthropic and Gemini (neither has native support yet — Gemini's `responseSchema` is an
OpenAPI-subset dialect that would need its own translation layer). OpenAI is the exception: `response_format`
composes with `tools` on the same request, so an OpenAI-backed agent gets native
enforcement *and* tool use together — the one combination nothing else here can do yet.
Wherever native enforcement doesn't apply, validation happens by inspecting the model's
text after the fact instead — same guarantee, one extra round trip on a violation.

**Structured output only gates one-shot runs** (`run`, the HTTP API) — `chat` never
validates, since forcing every conversational reply to conform to a schema would make an
interactive session unusable.

A relative `output.schema` path resolves against the config file's own directory — but
only when the config was loaded from a file directly (`run`, `chat`). A run resumed from
the daemon or `runs approve`/`resume` reconstructs its config from the copy stored in
SQLite, which has no source directory; use an absolute path if the agent might run that
way. The error message says so if you get it wrong.

## Tool timeouts

With no `tool_policy` block, a tool call has no deadline of its own — a hung MCP server (a
stdio child that accepts a request and never answers) wedges the run forever, with no
config knob to bound it. `tool_policy` closes that gap:

```yaml
tool_policy:
  timeout: 30s          # default applied to every tool call
  on_timeout: error      # error (default) | fail
  overrides:              # ordered — first matching pattern wins
    - tools: ["github.*"]
      timeout: 90s
    - tools: ["render.video", "build.*"]
      timeout: 10m
```

`on_timeout: error` (the default) feeds the timeout back to the model as a tool-result
error, exactly like a denied call — the run survives and the agent gets to try something
else. `on_timeout: fail` ends the run instead, the same as an exhausted schema-retry
budget. There is no implicit default: a config with no `tool_policy` at all keeps every
tool unbounded, unchanged from before this existed — opting in is explicit.

A timed-out call also forces the MCP server it belongs to to reconnect on its next use
(`internal/mcp` drops any session that returns an error, deadline included — abandoning a
request mid-flight would desync a stdio JSON-RPC stream), so a tool that repeatedly times
out restarts its server each time.

`examples/weather.yaml` (and its `tool_definitions:`-based twin, `examples/weather-http.yaml`)
are live examples: both set `tool_policy.timeout: 20s` around a network call, exactly the
kind of call that can hang. Drop it to `1ms` and rerun to watch a run survive its own tool
timing out — `runs get` shows the call as an error reading `tool "web.fetch" timed out
after 1ms` (or the equivalent for `geo.search`) instead of the run hanging or failing.

The `overrides:` shown above isn't hypothetical either — `examples/github-assistant.yaml`
uses that exact `github.*`/`90s` override for real, because a GitHub API call is a slower
round trip than the 30s default.

`limits.timeout` bounds the whole run, not just a single tool call: it's a deadline anchored to
the run's creation time, checked by every `Step` call regardless of whether the run is currently
waiting on the model or a tool. A run that outlives it ends `failed` with `run exceeded its time
limit` (or `cancelled`, if the same deadline fired as an external cancellation instead) — either
way the run always lands in a terminal state, never stranded.

## Provider retries

A rate limit or a momentary server error is retried with backoff by default — a 429 or a
503 no longer kills the run:

```yaml
retry:
  max_attempts: 3          # total attempts including the first; 1 disables retries
  initial_delay: 1s        # before the first retry; roughly doubles (with jitter) after that
  max_delay: 30s           # cap on a single backoff sleep
  max_elapsed: 2m          # cap on total time spent retrying one call
  on_network_error: true   # also retry a dropped connection, not just an HTTP status
  on_exhausted: interrupt  # interrupt (default) | fail
```

Every field defaults to the values shown above — a config with no `retry:` block at all still
gets them; write one only to change something, same as `tool_policy`. `retry.max_attempts: 1`
restores the exact behavior from before retries existed: fail on the first error, no backoff.

What actually gets retried: 408/425/429/500/502/503/504/529, plus a transport failure
(dropped connection, DNS failure — only with `on_network_error: true`). A 400/401/403/404
isn't retried at all — a bad request or a bad API key will fail identically forever, so there's
nothing to wait out. Retrying is safe by construction: the model call `retry` wraps is the only
part of a run with no side effects — tools only run after a separate, later step — so a retried
call can never double-execute a tool, only cost a duplicate call's worth of tokens.

If the retry budget runs out on what still looks transient, the run lands in `interrupted`
rather than `failed` — non-terminal, and resumable once the condition has cleared:

```
$ agentforge run examples/minimal.yaml -m "hi"
run run_a1b2c3d4 was interrupted: anthropic: status 503: overloaded (resume with: agentforge runs resume run_a1b2c3d4)
$ agentforge runs resume run_a1b2c3d4
```

`agentforge runs list`/`runs stats` show `interrupted` runs as their own count, distinct from
both `failed` and still-in-flight; the HTTP API's `POST .../run` and `.../stream` report it as
202 with `"resumable": true`, the same "not done yet" shape `awaiting_approval` already uses.
Set `retry.on_exhausted: fail` to go back to ending the run outright instead, matching every
other kind of provider failure.

## Context budget

With no `limits.context` block, every byte of a run's history is sent to the model every
turn, unbounded — a tool-heavy run grows its own request until a provider rejects it
outright with a context-length error (which, unlike a rate limit, is permanent: it fails
the run immediately, not `interrupted`), or, on Ollama, silently truncates at `model.num_ctx`
with no error at all. `limits.context` closes that gap:

```yaml
limits:
  context:
    max_input_tokens: 100000   # an estimate, not an exact token count — see below
    on_overflow: truncate       # truncate (default) | fail | compact
```

There's no real tokenizer behind `max_input_tokens` — a single exact count isn't available
anyway across four providers with four different vocabularies — so it's a conservative,
character-based estimate with headroom built in; leave some margin below the provider's
actual context window rather than setting this to its exact limit.

`on_overflow: truncate` shrinks the oldest tool-result bodies in place first (keeping every
tool call paired with its result, just smaller), then drops whole oldest turns outright only
if shrinking wasn't enough — the first message and the most recent turn or two are never
touched either way. `on_overflow: fail` skips all of that and ends the run immediately,
naming the budget and the estimate, for a config author who wants to know the run can't
continue rather than have agentforge decide what to drop on its own behalf.

`on_overflow: compact` summarizes instead of discarding. When the history is still over budget,
the agent's own model is asked (one extra call, no tools) to write a summary of everything older
than the last two tool-call pairs; that summary replaces those messages in the request, folded into
the first message after your original request. The summary is saved in SQLite as soon as it's
written, so a resumed or restarted run rebuilds the identical request without another model call,
and when the budget overflows again the next summary absorbs the previous one rather than stacking
beside it. If summarizing isn't possible — nothing old enough to summarize, the summarizer call
fails, or the summary can't be saved — that turn falls back to `truncate` and logs a warning; a
summarization failure never fails the run. The cost is one extra model call per overflow; its
tokens are recorded with the summary and counted in `runs stats`, which shows them as a
"of which context summaries" line under the token total. (A summarizer call whose result is
discarded — an empty reply, a failed save — is paid for but has no row to record it on, so
it isn't counted.)

Either way, **SQLite keeps the full, untouched history** — `agentforge runs get` shows
every tool call in full regardless of what the provider actually received that turn; only
the outbound request shrinks. A compaction shows up live too, the same way a tool call
does:

```
agent: calling logs.search({"pattern":"500","context":5})
context: compacted history to fit budget (5274 -> 1765 est. tokens, 4 block(s) elided, 4 turn(s) dropped)
agent: the root cause is connection pool exhaustion...
```

With `on_overflow: compact` the line reads instead:

```
context: summarized 8 earlier message(s) to fit budget (5274 -> 1650 est. tokens)
```

## Evals

The reliability machinery above — repair loops, approval gates, tool-call retries —
is only as credible as the evidence that it actually works. `agentforge eval` runs
a suite of scripted conversations against a real agent config and checks the
outcome against an `expect:` block, using the same data every run already persists
(`runs.state`, `tool_calls.tool_name`, `runs.repair_count`, ...) rather than new
runtime machinery:

```yaml
# examples/evals/weather.yaml
agent: ../weather-http.yaml
cases:
  - name: resolves a city to coordinates
    input: "What's the weather in Lisbon?"
    expect:
      final_state: completed
      tool_called: ["geo.search", "weather.current"]
      output_contains: ["Lisbon"]
      max_turns: 6
      no_repairs: true
```

```
agentforge eval examples/evals                 # every suite, --replay (the default): scripted model responses, no API key
agentforge eval examples/evals/weather.yaml --live --model qwen3:8b --model qwen3:14b   # a real model, once per --model, as a comparison
agentforge eval examples/evals/weather.yaml --live --record                              # save what --live produced as the replay fixture
```

`--replay` fakes only the model leg (from a fixture under `testdata/fixtures/`) —
tool calls are real, so `weather.yaml`'s case above makes an actual (free, keyless)
call to Open-Meteo every time it runs; this is what CI runs on every push. `--live`
drives a real model through the agent config's own provider, or `--model`'s
override(s) — repeatable, so one command produces a matrix across local and hosted
models. See `docs/DESIGN.md` section 12.

## CLI

```
agentforge run <agent.yaml> -m "<message>" [--server URL]        # one-shot; embedded engine, or a running daemon
agentforge chat <agent.yaml>                                      # interactive REPL with approval prompts
agentforge serve [--addr 127.0.0.1:8080]                          # the HTTP daemon
agentforge agents list|get|delete [--server URL]                   # local store or daemon
agentforge runs list [--agent NAME] [--limit N] [--server URL]     # most recent first
agentforge runs get <id> [--server URL]                            # full trace: messages, tool calls, who approved
agentforge runs approve|deny <id> <call-id> [--reason TEXT]        # decide a pending call and continue the run
agentforge runs resume <id> [--server URL]                         # continue a run whose calls are already decided
agentforge runs cancel <id> [--server URL]                         # stop a non-terminal run immediately
agentforge runs stats [--agent NAME]                                # success rate, avg turns/tool calls, token spend (local --db only)
agentforge eval <suite.yaml | dir> [--live [--model P]... [--record]]  # run a scripted eval suite; see "Evals" below
```

`run` and the `agents`/`runs` commands work standalone against a local SQLite file (`~/.agentforge/agentforge.db` by default, override with `--db`), or against a running daemon via `--server` — same config, same behavior, either way. `agentforge run` exits non-zero when the run fails or hits an unhandled error, so it's safe to chain in a script; a run that pauses for approval prints the pending call IDs and exits 0 — decide with `runs approve`/`deny`.

`run`, `runs approve`, `runs deny`, and `runs resume` all take `-m`/`--message` as `@path`
to read it from a file instead of the command line (`run script-agent.yaml -m
@beat-sheet.txt` — `-m` itself is `run`-only, since the others are just continuing an
in-progress run), and `--output-format json --output PATH` to write a
`{run_id, state, output, tool_calls_count, duration_ms}` envelope instead of the usual
human-readable trace — `output` is a nested JSON value when the agent's `output.schema` is
set, a plain string otherwise:

```
./agentforge run examples/structured-output.yaml -m @prompt.txt --output-format json --output spec.json
jq .output.beats spec.json
```

In JSON mode, progress lines move to stderr so stdout carries only the envelope and can be
piped straight into `jq`; in text mode (the default) nothing changes.

## HTTP API

`agentforge serve` binds `127.0.0.1:8080` by default. Auth is opt-in:
`--auth-token TOKEN` requires `Authorization: Bearer TOKEN` on every request but
`/healthz`; with no token set, every request is unauthenticated, which is only a
reasonable posture while `--addr` stays loopback-only (`serve` logs a warning at
startup if it isn't). Set a token before pointing `--addr` at anything else.
`run`/`runs`/`agents`'s own `--auth-token` (or `$AGENTFORGE_AUTH_TOKEN`) is the client
side of the same flag, for talking to a daemon that was started with one via `--server`.

```
POST   /v1/agents                    # create/update from a YAML body
GET    /v1/agents                    GET /v1/agents/{name}    DELETE /v1/agents/{name}
GET    /v1/agents/{name}/tools       # resolved, filtered, namespaced tool list

POST   /v1/agents/{name}/run         # 200 with a result, or 202 (pending approvals, or interrupted+resumable)
POST   /v1/agents/{name}/stream      # same, but Server-Sent Events: token/tool_call/tool_result as they happen
GET    /v1/runs                      # most recent first; ?agent=name and ?limit=n
GET    /v1/runs/{id}                 # full trace
POST   /v1/runs/{id}/approve         # {call_id, decision: "approved"|"denied", reason?}
POST   /v1/runs/{id}/resume          # drive the run forward after approving/denying
POST   /v1/runs/{id}/cancel          # stop a non-terminal run immediately; 409 if it's already terminal

GET    /healthz
```

## Go SDK

Every other entry point — the CLI, the HTTP daemon — is a thin wrapper over the
same `internal/agent.Build` + `internal/runtime.Engine` + `internal/store` this
package uses; `pkg/agentforge` is that wiring, exported, so an agent can be run
in-process from Go code without a daemon:

```go
import "github.com/aptnrg007/AgentForge/pkg/agentforge"

ag, err := agentforge.Load("agent.yaml")
if err != nil {
    log.Fatal(err)
}
defer ag.Close()

run, err := ag.Run(context.Background(), "Find the latest issues")
if err != nil {
    log.Fatal(err)
}
fmt.Println(run.Output)
```

A run that stops at `run.State == "awaiting_approval"` is resolved the same way the
CLI resolves it — `ag.Approve`/`ag.Deny` a pending call (`run.Pending`), then
`ag.Resume` — and `ag.Cancel` stops a non-terminal run immediately. `WithEvents`
subscribes to the same token/tool_call/tool_result events `agentforge chat` and the
HTTP API's `/stream` endpoint use. Runs started through the SDK use the same local
SQLite store as the CLI (`~/.agentforge/agentforge.db` by default, override with
`agentforge.WithDB`), so they show up in `agentforge runs list` and vice versa.

## What's here (and what isn't)

Built so far: the persisted run state machine with tool-call repair, an MCP client with process supervision and crash recovery, YAML config with env interpolation, the HTTP daemon, the full CLI (including driving a run through an approval gate and back, and listing runs, from the command line — not just from `chat`), approval gates with timeouts, per-tool timeouts (`tool_policy`) with pattern overrides, in-config tool definitions (`tool_definitions:` — HTTP requests or exec'd commands, no MCP server required) with a default approval gate on command-backed ones, a chat REPL for driving all of it interactively, SSE streaming on `/v1/agents/{name}/stream`, and that same token/tool_call/tool_result stream wired into every CLI path that drives a run — the embedded-engine paths (`run`, `chat`, `runs approve|deny|resume`) print an agent's reply as it's generated instead of only once the run stops, `chat`'s REPL doing the same live inside its transcript, and `run --server` consumes the daemon's own `/stream` endpoint the same way (`runs approve|deny|resume --server` still call the atomic `/approve`/`/resume` endpoints — there's no streaming equivalent of those on the daemon side); four providers behind one `Provider` interface — Ollama, Anthropic, OpenAI, and Gemini (native `generateContent`, so its thinking models' function-call `thoughtSignature` round-trips correctly across multi-turn tool loops — plus anything OpenAI-compatible via `base_url`: Groq, Together, xAI/Grok, vLLM, llama.cpp, ...) — with the same approval/denial/resume flow regardless of which; schema-validated structured output (`output.schema`) with automatic self-correction, native alongside tool use on OpenAI, native with no tools on Ollama, a validate-and-retry fallback everywhere else; structured run output (`--output-format json`, `--output PATH`, `-m @file`) for scripting `run`/`runs approve|deny|resume`; and provider retries (`retry:`, on by default) that leave a run whose retry budget runs out `interrupted` — resumable, not failed outright — closing the gap where a transient 429/503 used to permanently kill a run despite every byte needed to continue already being in SQLite; and a proactive context budget (`limits.context`) that shrinks/drops the oldest history, or summarizes it with the agent's own model (`on_overflow: compact`), to fit before a tool-heavy run's own request grows past what the provider will accept — the one failure mode retries couldn't help with, since a context-length rejection is permanent, not transient, closing the gap where it used to end the run outright (or, on Ollama, silently truncate history with no error at all) despite the full, untouched trace still sitting in SQLite the whole time.

Not yet: native structured output on Anthropic (forced tool-use — fallback validation works today, just costs an extra round trip on a violation), OpenAI's `strict:true` schema mode (would need a conformance check against the schema subset it requires), and everything explicitly deferred — dashboard, Kubernetes, multi-tenancy, Postgres/Redis, RAG, multi-agent workflows, and a visual builder. `tool_definitions:` covers the narrow one-request/one-command case; MCP remains the extension mechanism for anything stateful or multi-tool, so there's still no separate plugin SDK beyond it. None of that is missing by accident.

## Installing

Three ways to get the binary, in order of least setup:

```
# 1. A prebuilt release — no Go toolchain needed. Download the
#    agentforge_<version>_<os>_<arch>.tar.gz for your platform from:
#    https://github.com/aptnrg007/AgentForge/releases/latest

# 2. go install, if you have a Go 1.25+ toolchain
go install github.com/aptnrg007/AgentForge/cmd/agentforge@latest

# 3. From a clone (what the rest of this README assumes)
git clone https://github.com/aptnrg007/AgentForge && cd AgentForge
go build -o agentforge ./cmd/agentforge
```

`agentforge --version` reports the exact tag, commit, and Go toolchain a binary was built from — releases and `go install` both embed this via `-ldflags`; a plain `go build` from a clone prints `dev`/`unknown` instead, which is expected (see `internal/cli/version.go` and `.github/workflows/release.yml` for the flags, if you want a local build to carry real version info too).

## Building

```
CGO_ENABLED=0 go build -o agentforge ./cmd/agentforge
```

Pure Go throughout (including SQLite, via `modernc.org/sqlite`) — no cgo, so this produces a genuinely static, single-file binary that runs on a machine with no Go toolchain installed. `cmd/agentforge` and `pkg/agentforge` are the only public surface this module promises — everything under `internal/` can change shape between releases without that counting as a breaking change.

## Docker

`docker build -t agentforge .` produces an image with the binary plus every dependency
`examples/*.yaml` shells out to — Node (`npx`, for the filesystem/memory/github/everything
MCP servers), `uv`/`uvx` (for `mcp-server-fetch`, used by `weather.yaml`/`article-digest.yaml`),
`git` and `ripgrep` (`repo-assistant.yaml`, `diff-reviewer.yaml`), and `sqlite3`
(`sql-analyst.yaml`) — none of which need to be on the host. The image bakes in this repo's
own `examples/` directory, so paths from the rest of this README work unmodified inside it.

The MCP servers themselves are installed at build time too, not fetched on first use — the
npm ones via `npm install -g`, `mcp-server-fetch` via `uv tool install` — so a `--rm`
container doesn't re-download them on every run. CI asserts this with
`uvx --offline mcp-server-fetch`, which fails if a download would be needed.

```
docker build -t agentforge .

# Ollama runs on the host, not in the container — --network host puts the
# container on the host's network namespace so the default
# http://localhost:11434 an agent config expects just works, no base_url
# edit needed. (Linux only; see below for Docker Desktop.)
docker run --rm --network host \
  -v agentforge-db:/home/agentforge/.agentforge \
  agentforge run examples/weather-http.yaml -m "what's the weather in Lisbon?"

docker run --rm --network host \
  -v agentforge-db:/home/agentforge/.agentforge \
  agentforge chat examples/everything-demo.yaml

docker run --rm --network host \
  -v agentforge-db:/home/agentforge/.agentforge \
  agentforge serve --addr 127.0.0.1:8080   # --network host: already on the host's port 8080, no -p needed
```

The `agentforge-db` volume is `~/.agentforge/agentforge.db` — mount it (or don't, for a
throwaway run) the same way you'd choose to persist any container's state; without it, run
and approval history disappears when the container exits.

`--network host` isn't available on Docker Desktop (Mac/Windows); use
`--add-host=host.docker.internal:host-gateway` and point `model.base_url` at
`http://host.docker.internal:11434` in a copy of the config instead — `model.base_url`
isn't Ollama-specific despite the name (see `internal/agent/agent.go`), so this works the
same way `examples/openai.yaml`'s `base_url` does for OpenAI-compatible endpoints.

Two things worth knowing about what's baked in vs. mounted:

- `filesystem-assistant.yaml`/`codebase-notes.yaml` need `AGENTFORGE_FS_ROOT` to point at a
  path *inside the container* — bind-mount a host directory to that path, e.g.
  `-v $(pwd):/home/agentforge/project -e AGENTFORGE_FS_ROOT=/home/agentforge/project`.
- `repo-assistant.yaml` and `diff-reviewer.yaml` run `git`/`rg` against the config file's own
  directory (`workdir: .` resolves against `SourceDir`, i.e. wherever the `.yaml` lives) — the
  baked-in copies operate on the repo *as of the image build*, not your live working tree. To
  review real uncommitted changes, bind-mount your working repo and copy the config to its
  root first, so `SourceDir` resolves there instead of `examples/`:
  ```
  cp examples/diff-reviewer.yaml /path/to/your/repo/
  docker run --rm --network host \
    -v /path/to/your/repo:/home/agentforge/repo \
    agentforge run /home/agentforge/repo/diff-reviewer.yaml -m "review my changes against HEAD"
  ```
