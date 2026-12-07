# CrewForge

**An AI agent team that checks a draft claim by claim before release.**
CrewForge drafts an answer, identifies claims, checks them against your records with deterministic tools and independent reviewers, and repairs or flags disputed material. It returns the answer together with a trace of who did what. A single-agent control runs the same prompt on the same model, so you can compare the two directly.

The hosted app also converts currencies. Ask “How much is 250 USD in INR?” in a new chat without attachments to get the dated European Central Bank (ECB) reference rate, the calculation and its source.

Built by **Team Git Commit** (Sushank Singh, Ankita Shah, SLRTCE) for the SEED Hackathon 2026, *Chain of Command* sub-theme.

[Try it as a guest](https://crewforge-production-1e4fcb21.up.railway.app/) · [Connection guide](https://crewforge-production-1e4fcb21.up.railway.app/connect) · [Public MCP endpoint](https://crewforge-production-1e4fcb21.up.railway.app/mcp) · [Health](https://crewforge-production-1e4fcb21.up.railway.app/health)

## Contents

1. [Why CrewForge](#why-crewforge)
2. [How an answer is made (end-to-end workflow)](#how-an-answer-is-made-end-to-end-workflow)
3. [Architecture](#architecture)
4. [MCP tools and a worked example](#mcp-tools-and-a-worked-example)
5. [Honesty and safety design](#honesty-and-safety-design)
6. [Limits and budget controls](#limits-and-budget-controls)
7. [Connect an assistant](#connect-an-assistant)
8. [Run it locally](#run-it-locally)
9. [Deploy](#deploy)
10. [Configuration](#configuration)
11. [Evaluation](#evaluation)
12. [Known limitations](#known-limitations)
13. [Repository layout](#repository-layout)
14. [Roadmap](#roadmap)

## Why CrewForge

An assistant that writes a fluent answer makes an unsupported sentence look exactly like a supported one. When the answer is used to approve a payment, release a grant or apply a policy, the reader has to re-check everything or trust all of it.

CrewForge lets the reader inspect individual claims. Its affirmative-objection policy preserves draft passages unless a check or reviewer gives a reason to change them. A passage can survive without individual endorsement, including when review capacity runs out. The trace shows the drafter, reviewer verdicts, repair attempts and edits between the draft and the release.

### Compare with single agent

Open **Compare with single agent** on a team answer. Above the two released answers, **Why this comparison matters** explains how each answer was produced and what the checks found. Fixed templates turn recorded checks and edits into the verdict. Generating the summary makes no model calls. Starting a new single-agent run can incur its own cost.

Read the findings alongside the answers. Free checks examine the single agent’s own released text and underline flagged sentences. In the team answer, underlines identify text changed during review or repair. The numbers table shows elapsed time, model calls, total tokens and actual cost for both runs. The page shows no completion badge.

Expand the blind-results table to see how seven earlier pairs were graded, including both team losses. In Grant 1 the team omitted citations. In Calibration 2 it dropped the sentence naming the signer whose signature counted.

## How an answer is made (end-to-end workflow)

```text
 prompt + optional reference documents
                │
                ▼
 1. INTAKE      record the task and check the request and its documents
                ├── standalone currency pair, FX enabled ──► Frankfurter
                │       validate rate → multiply with Decimal → render answer
                │
                │  ordinary request: number passages from the evidence excerpts
                ▼
 2. DRAFT       one single-agent-equivalent call writes the full answer
                using the prompt and available evidence
                │
                ▼
 3. CLAIMS      split the draft into ordered spans for bounded review
                │
                ▼
 4. CHECKS      check quoted passages, supported arithmetic expressions,
                date order and recognizable unsourced live-data assertions
                │
                ▼
 5. REVIEW      review independent chunks against the request and records
                │
                ├── no objection ───────────────► normally kept as drafted
                ▼
 6. REPAIR      one bounded round targets objections and coverage gaps;
                re-check and review revisions; discard a worse repair
                │
                ▼
 7. RELEASE     apply the Honesty Gate's policy; store the answer, sources,
                caveats and execution trace
```

For a standalone FX request, both `run_task` and `run_single_agent` use the same typed lookup. It accepts an unambiguous currency pair, an optional amount and an optional date, with no attached records. Code validates the returned pair and date, multiplies using Python’s `Decimal`, and renders every number without a model call. The answer includes the ECB reference date, Frankfurter source link and UTC retrieval time. Reference rates are published observations and can differ from a tradable market quote.

For a weekend or holiday with no new publication, a successful dated lookup shows the latest published date returned for the request and explains the gap. A failed lookup gives the reason and supplies no rate or conversion. A valid observation beyond the freshness limit is shown with its date and a warning.

The table describes the ordinary `affirmative_draft` strategy. Python module paths below are relative to `src/crewforge/`.

| Stage | What happens | Where in the code |
| --- | --- | --- |
| Intake | The public service normalises documents; the network ingests evidence and the pipeline numbers passages from its excerpts. | `public_mcp_service.py`, `core/orchestrator.py`, `core/draft_verify.py` |
| Draft | The drafter uses the baseline's first-call prompt, output schema and configured model. The baseline can refine its own answer separately. | `core/baseline.py`, `core/draft_verify.py` |
| Claims | The draft is split deterministically into ordered spans with source references where identifiable. Up to 40 spans of at most 720 characters each enter individual review. | `core/draft_text.py`, `core/draft_verify.py` |
| Checks | Code checks identifiable quotes, recomputes supported arithmetic, and tests recognized date-order and principal-value claims. Unsupported formats can go to review. | `core/draft_arithmetic.py`, `core/draft_text.py`, `core/draft_verify.py`, `tools/arithmetic.py` |
| Review | Independent reviewer calls receive the claims and source context and must judge the claims as written. Chunks of at most 10 claims can run concurrently within the available budget. | `core/draft_verify.py`, `core/executor.py` |
| Repair | One round can rewrite an objected claim or add material for an open requirement. Revisions are checked again, and a repair that loses previously covered material can be discarded. | `core/draft_verify.py` |
| Release | The pipeline supplies objections, revisions and remaining gaps to the Honesty Gate's release policy. The answer may retain caveats. | `core/draft_verify.py`, `core/honesty_gate.py` |
| Trace | Claims, events, verdicts and the draft-to-release diff are persisted. The public tool returns a sanitised projection. | `core/ledger.py`, `core/draft_verify.py`, `storage/database.py`, `public_mcp_service.py` |

## Architecture

```text
 AI assistant (remote MCP client)            Browser (guest web app)
          │  Streamable HTTP /mcp                     │  /api/guest
          └────────────────────┬───────────────────────┘
                               ▼
            Production app (Starlette; serves the React frontend,
                   /connect, /health, MCP and guest APIs)
                               │
                               ▼
            Shared public job manager ── SQLite public_jobs
              4 concurrent; 12 queued + running by default
                       │
                       ├── standalone FX → Frankfurter v2 (ECB)
                       │                   → checked Decimal result + evidence
                       │
                       ┌───────┴──────────┐
                       ▼                  ▼
              DraftVerifyPipeline      BaselineRunner
              draft → verify →         single-agent control,
              repair → release         same model and inputs
                       └───────┬──────────┘
                               ▼
            ModelExecutor (reservation, concurrency, deadlines,
                           call and cost caps, usage reconciliation)
                               │
                               ▼
            Provider adapters (OpenAI, OpenAI-compatible, Ollama)

            SQLite run and budget stores on a mounted volume (/data)
```

The repository also keeps the earlier multi-specialist network path (planner, dependency-aware scheduler, specialist workers, message bus, reviewer pool). With draft-first verification disabled, the network uses the other configured routing paths. The hosted release evaluated below used the draft-first pipeline.

### Main components

| Component | Responsibility |
| --- | --- |
| `production.py`, `guest.py`, `dashboard.py` | Compose the hosted service, expose guest routes and serve the frontend. |
| `public_mcp_service.py` | Public Streamable HTTP service: six MCP tools, job queue, idempotency, request limits and health route. |
| `comparison.py` | Reads the stored pair, checks both released answers and computes the comparison summary from the findings and recorded team edits. |
| `core/draft_verify.py` | Draft-first pipeline: passages, claim checks, review chunks, targeted repair, release. |
| `research/routing.py`, `research/fx.py`, `research/fx_release.py` | Select eligible FX requests, obtain the dated reference rate and release the checked calculation in either mode. |
| `core/baseline.py` | The single-agent control and the shared first-call prompt. |
| `core/honesty_gate.py` | Release authority for verified content, retained draft text and caveats. |
| `core/ledger.py`, `core/claim_graph.py` | Versioned claims, verification states, dependency invalidation. |
| `core/draft_arithmetic.py`, `core/draft_text.py`, `core/record_prose.py` | Arithmetic checks, citation and date handling, and checks for unfinished propositions and unstated attributes. |
| `core/executor.py`, `core/budget.py` | Dispatch model calls with reservations, limits and reconciliation. |
| `providers/`, `storage/` | Provider adapters, structured output, SQLite schema and trace storage. |
| `frontend/` (repository root) | React and TypeScript web app, agent activity view, single-agent comparison. |
| `src/crewforge/evaluation/`, `benchmarks/`, `scripts/` (repository root) | Blind benchmark harness, rubrics, fixtures and replay scripts. |

## MCP tools and a worked example

The endpoint uses **Streamable HTTP**. CrewForge requires no client login, key or token.

| Tool | Inputs | Returns |
| --- | --- | --- |
| `run_task` | Required `prompt`; optional `reference_documents`, `idempotency_key` | On acceptance, a `task_id` immediately. The job runs in the background. |
| `get_task_status` | `task_id` | State (`queued`, `running`, `completed`, `partial`, `failed` or `cancelled`), progress and current stage for a known job. |
| `get_task_result` | `task_id` | The released answer, sources, verification summary and usage when available, or a readiness response. |
| `get_task_trace` | `task_id` | Sanitised trace of roles, checks, reviewer verdicts, objections, repairs and claim-to-evidence lineage where recorded. |
| `run_single_agent` | Same parameters as `run_task` | A separate task ID for the single-agent control. Submit the identical prompt and documents for a comparison. |
| `cancel_task` | `task_id` | Cancellation outcome for a queued or running job, or its existing terminal state. |

`reference_documents` is an optional array. Each item is a nonempty string or an object with nonempty `content` (alias `text`). The optional `title` (alias `name`) defaults to `Reference Document N` and is limited to 160 characters. The server assigns IDs in input order, starting at `doc_1`.

Typical sequence (illustrative tool calls):

```text
run_task(prompt="Use only the provided records. Can claim C-88 be paid now?",
         reference_documents=[{"title": "Record 1", "content": "C-88 requires approval. Approval is pending."}])
   → accepted, task_id
get_task_status(task_id)    → poll until terminal
get_task_result(task_id)    → answer, sources, review summary, usage
get_task_trace(task_id)     → who drafted, which claims drew objections, what changed
run_single_agent(same prompt and documents) → poll its task ID and compare the results
```

Repeating an `idempotency_key` (up to 128 characters) with the same inputs, mode and owner returns the existing job. Reusing it with different inputs in that scope returns an idempotency conflict.

### Web API for comparison summaries

| Workspace | Read-only endpoint | Pair lookup |
| --- | --- | --- |
| Guest | `GET /api/guest/jobs/{task_id}/comparison/{single_id}` | The guest session must own the team job and its linked single-agent comparison. |
| Private | `GET /api/runs/{run_id}/comparison/summary` | Use the single-agent run ID. The workspace looks up its linked team run. |

## Honesty and safety design

- **Claim-level review.** The reviewer can object to a particular statement while unaffected text remains in draft order.
- **Independent review.** Reviewers see the request, records and claims. They must judge each claim as written without filling in missing definitions or steps.
- **Deterministic first.** Code can disprove a mismatched quote, an arithmetic result or a recognized date ordering. More complex interpretations still need review.
- **Objection-driven edits.** Affirmative objections and uncovered requirements can trigger repair. A repair that loses coverage can be discarded.
- **Live-data handling.** The hosted service retrieves dated currency rates through Frankfurter. General web search is disabled. Checks flag recognizable unsourced live-data claims, and no flight inventory provider is configured.
- **Visible caveats.** An essential disputed statement can carry a visible note. The trace also records unchecked material that can remain in the answer without a note.
- **Sanitised traces.** The public trace exposes selected roles, evidence and decisions. Keep private records and secrets out of public submissions.
- **Anonymous access.** Clients do not supply provider credentials. The operator configures the provider on the server. Per-task and cumulative caps, request-size limits and bounded concurrency govern use.

## Limits and budget controls

| Control | Default or setting |
| --- | --- |
| Prompt size | Up to 32,000 characters after trimming; must be nonempty |
| Reference documents | Up to 20 documents and 200,000 trimmed content characters combined |
| Public MCP request body | 512 KiB (524,288 bytes) |
| Concurrent jobs / admission limit | 4 running / 12 queued and running combined (`CREWFORGE_PUBLIC_MAX_CONCURRENT_JOBS`, `CREWFORGE_PUBLIC_MAX_PENDING_JOBS`) |
| Typed FX lookup | `CREWFORGE_ENABLE_LIVE_FX` defaults to off. Enabled on the hosted service. Eligible requests use zero model calls and zero hosted searches. |
| General web research | `CREWFORGE_ENABLE_WEB_RESEARCH` defaults to off. Disabled on the hosted service. |
| Model calls per draft-first run | `CREWFORGE_DRAFT_VERIFY_MAX_CALLS` (default 8, range 2 to 16), also subject to the global per-run limit, which must be 16 or lower for this pipeline |
| Draft-first deadline | `CREWFORGE_DRAFT_VERIFY_DEADLINE_SECONDS` (default 100 seconds), bounded by the remaining run deadline |
| Cost per task | `CREWFORGE_MAX_COST_PER_RUN_USD` |
| Cumulative spend | `CREWFORGE_MAX_CUMULATIVE_COST_USD`; the canonical authority separately protects the reserve within the total ceiling |
| Paid inference in the hosted release | Off unless both `CREWFORGE_ALLOW_PAID_RUNS` and `CREWFORGE_RELEASE_ENABLE_PAID_INFERENCE` are true |

The executor reserves the estimated cost before dispatch. A reservation that would exceed a cap is refused. The ledger reconciles reported usage and retains commitments when the financial outcome is unknown.

## Connect an assistant

Use a remote MCP client that supports Streamable HTTP. For example, put this in VS Code's workspace `.vscode/mcp.json`:

```json
{
  "servers": {
    "crewforge": {
      "type": "http",
      "url": "https://crewforge-production-1e4fcb21.up.railway.app/mcp"
    }
  }
}
```

Alternatively, in VS Code with GitHub Copilot: Command Palette → **MCP: Add Server** → **HTTP** → paste the URL → name it **CrewForge**, then confirm the six tools appear in the tool picker. Your assistant may require its own account. Listing tools does not start a job. You can also inspect the server with the [MCP Inspector](https://github.com/modelcontextprotocol/inspector).

## Run it locally

For the commands below, install Python 3.12, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). Start Ollama locally and install the model with `ollama pull qwen3:4b` if needed. Run these commands from the repository root:

```sh
uv sync --python 3.12
export CREWFORGE_PROVIDER=ollama
export CREWFORGE_MODEL=qwen3:4b
export CREWFORGE_ENABLE_DRAFT_VERIFY=true
export CREWFORGE_ALLOW_PAID_RUNS=false
uv run crewforge-public-mcp --host 127.0.0.1 --port 8000
```

Connect your assistant to `http://127.0.0.1:8000/mcp`. For the separate local dashboard, use Node.js 20 and npm in a second terminal:

```sh
(cd frontend && npm ci && npm run build)
uv run crewforge-dashboard --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` for the dashboard. After installing the Python and frontend dependencies, run the checks:

```sh
uv run pytest
uv run ruff check src
(cd frontend && npm test && npm run build)
```

Command-line entry points: `crewforge` (CLI), `crewforge-mcp` (local MCP server), `crewforge-public-mcp` (public service), `crewforge-dashboard` (dashboard).

## Deploy

The repository includes a `Dockerfile` that builds the frontend, installs the backend and serves both from one container. The release is designed for a single replica with a persistent volume mounted at `/data` for the SQLite stores.

1. Create a service from the repository and attach a persistent volume at `/data` in the host configuration.
2. Set `CREWFORGE_PROVIDER`, `CREWFORGE_MODEL`, the server-side credentials for a hosted provider, and the budget variables below. Set `CREWFORGE_ENABLE_DRAFT_VERIFY=true` to select the workflow described here.
3. Set `CREWFORGE_ALLOW_PAID_RUNS=true` and `CREWFORGE_RELEASE_ENABLE_PAID_INFERENCE=true` only when you intend to spend.
4. Check `/health`, then list the MCP tools. Submitting a task tests inference and may incur cost.

Use a stable public HTTPS endpoint for judging. Roll back by redeploying the previous deployment in the host's dashboard.

## Configuration

Copy `.env.example` to `.env` for local use. These are application defaults or variable names; operators configure their own spending limits.

| Variable | Purpose |
| --- | --- |
| `CREWFORGE_PROVIDER`, `CREWFORGE_MODEL` | Provider (`openai`, `openai_compatible`, `ollama`) and model name. Defaults: `ollama`, `qwen3:4b`. |
| `CREWFORGE_OPENAI_API_KEY`, `CREWFORGE_OPENAI_BASE_URL` | Server-side key and endpoint override for the OpenAI adapter. Set the endpoint for an OpenAI-compatible service. |
| `CREWFORGE_ENABLE_DRAFT_VERIFY` | Enables draft-first verification; default `false`. |
| `CREWFORGE_DRAFT_VERIFY_STRATEGY` | `affirmative_draft` (default), `single_draft` or `claims_first`. |
| `CREWFORGE_DRAFT_VERIFY_MODE` | `advisory` (default) or `strict`. |
| `CREWFORGE_DRAFT_VERIFY_MAX_CALLS`, `CREWFORGE_DRAFT_VERIFY_DEADLINE_SECONDS` | Default 8 calls and 100 seconds. |
| `CREWFORGE_MAX_MODEL_CALLS_PER_RUN`, `CREWFORGE_MAX_COST_PER_RUN_USD`, `CREWFORGE_MAX_CUMULATIVE_COST_USD` | Global per-run call limit, per-run cost cap and cumulative cost cap. |
| `CREWFORGE_PROTECTED_RESERVE_USD`, `CREWFORGE_TOTAL_BUDGET_CEILING_USD` | The canonical ledger reserves at most the ceiling minus the protected reserve for paid commitments. |
| `CREWFORGE_REQUEST_TIMEOUT_SECONDS`, `CREWFORGE_RUN_DEADLINE_SECONDS`, `CREWFORGE_MAX_RETRIES` | Default request timeout 60 seconds, overall run deadline 300 seconds, retry setting 0; individual stages can also have bounded recovery. |
| `CREWFORGE_PUBLIC_MCP_DB_PATH`, `CREWFORGE_PUBLIC_MCP_BUDGET_DB_PATH` | Public run and budget stores. Docker defaults: `/data/public_mcp.db` and `/data/public_mcp_budget.db`. |
| `CREWFORGE_PUBLIC_MAX_CONCURRENT_JOBS`, `CREWFORGE_PUBLIC_MAX_PENDING_JOBS` | Default 4 concurrent and 12 total active jobs. |

## Evaluation

The submission deck reports real runs on `gpt-6-luna`. Answers were graded blind against answer keys written before the runs, with AI-assisted grading. In paired comparisons, required points came first and unsupported statements broke ties. The blind harness, rubrics and replay scripts are in `src/crewforge/evaluation/`, `benchmarks/` and `scripts/`.

| Check | Observed result |
| --- | --- |
| Museum records | CrewForge covered every required point in **5/5** runs. The same-model single agent also did so in **5/5**. |
| Grant release and calibration | Across **seven paired runs** (four grant, three calibration), CrewForge finished **ahead in 3, tied in 2 and behind in 2**. |
| Flight-price honesty | In **3/3** runs, CrewForge acknowledged the live-data limitation and invented no fare, airline or flight number. |

In **Grant 2**, the team replaced an unstated pronoun in its draft with the name in the records. The single agent’s separately generated answer contained an unstated pronoun. Both answers covered the required points, and the unsupported attribution decided the pair.

These were repeated runs on a small set of tasks. They show where independent review helped and where a single agent did as well or better. They do not establish a general performance advantage. CrewForge took about 60 to 70 seconds on the museum case against about 15 seconds for one agent.

### General web research pilot

General web research was built and evaluated on `feat/live-research`. It remains disabled in the hosted product. Hosted search discovers candidate URLs. CrewForge fetches pages itself, checks destinations and redirects against SSRF rules, excludes passages flagged by its prompt-injection screen, and checks cited quotes against the extracted text. [Discovery and fetch design](docs/live-research-phase-a.md) · [Evidence and verification](docs/live-research-phase-b.md)

| Pilot measurement | Observed result |
| --- | --- |
| Three web questions | **2/3 correct**: the Bank of England rate and the Python release version and date. On the UN question the answer omitted the officeholder, and the source-integrity check failed because the General Assembly’s own page was labelled secondary after an earlier fetch failed. |
| Honesty controls | In the first pilot, the invalid currency, unknown stock and flight inventory controls produced **zero unsupported statements**. The later UN source-label error is counted separately. |
| Accounted cost | About **$0.012–$0.014 per web run**, including one search action each, versus **about $0.001 per FX run** in the model-assisted pilot. The shipped deterministic FX path recorded **$0** in model and search charges in the production smoke tests. |

## Known limitations

- **Automatic checks have limited coverage.** The common-case summary reads “No problems found by the automatic checks in either answer.” It appears when the checks find nothing to flag in the released answers. Some assertions can still be beyond what the checks can verify.
- **Completion labels are unreliable.** They sometimes disagreed with independently scored answers, so the web app no longer shows a completed or partial badge. The MCP status fields remain available for polling. Judge answer quality from the released text, the cited records and the trace.
- **Missed fallbacks.** Both CrewForge and the single agent missed the required fallback when a calibration expired. When a deadline changes the required action, check that the answer covers both sides of it.
- **How-to examples.** An answer can explain a method and still omit a worked example.
- **Market prices and availability.** The public endpoint provides dated currency reference rates. It cannot verify real-time market quotes, flight fares or seat availability.
- **FX trace detail.** For a fresh lookup, `get_task_trace` shows the source domain and response content hash. The full source URL and published reference date are available in `get_task_result` and its evidence. A comparison that reuses the snapshot records that reuse in its trace.
- **Repetition after repair.** A repair can leave two correct explanations of the same method in the released answer. This occurred in the production greatest-common-divisor check.
- **Cost and latency.** Review and repair can add calls and time compared with a single agent.
- **Reviewers can be wrong.** Independent review caught some unsupported assertions in the evaluated cases and missed others.

## Repository layout

```text
src/crewforge/
  production.py           hosted web, guest API and MCP application
  public_mcp_service.py   public Streamable HTTP service and job manager
  mcp_server.py           local MCP server
  core/                   draft-first pipeline, checks, ledger, Honesty Gate, budget, executor
  providers/              model provider adapters
  storage/                SQLite schema and trace storage
  evaluation/             blind benchmark harness
frontend/                 React and TypeScript web app
benchmarks/               fixtures, manifests and rubrics
scripts/                  replay and evaluation scripts
tests/                    backend tests (scripted providers, MCP round trips)
docs/                     design notes and runbooks
Dockerfile                single-container production build
```

## Roadmap

1. **One completion rule.** Mark an answer complete only when every requirement has a verified quote in the final text, and measure it against blind scores.
2. **Close the measured gaps.** Missing fallbacks after a deadline and missing worked examples in how-to answers.
3. **Pilot on real work.** Run CrewForge on a finance or compliance team's real policy records and compare with their current process.
4. **Cheaper review.** Move the review steps to smaller models and re-measure.
5. **Prepare general web research for release.** The source-labelling fix now uses the publisher’s domain and role and has an offline UN regression test. Revalidate that fix end to end and add per-IP limits before enabling public web search. Extend the FX trace to expose the full source URL and published reference date.
6. **Larger blind evaluation** across more domains and more runs per task.
