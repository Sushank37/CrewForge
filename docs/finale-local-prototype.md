# Local finals prototype

The compact construction option gives the same bounded arithmetic and enumeration
tools to the network and single-agent control. A lead distinguishes an ordinary
optimum from requests for scenario comparisons or a sweep. For an ordinary
optimum the feasibility specialist supplies only constraints and quotations.
The objective specialist supplies an expression, direction and quotation.
The full portfolio representation remains available for comparisons.

Each simple constraint has an exact source reference. On small bounded domains
the independent reviewer also sees examples satisfying all other constraints
and violating that one. Those examples help assess whether the source really
excludes a choice. They confer no coverage or release authority. The final
certificate and the independently endorsed answer still pass through the
existing Honesty Gate. Unresolved output requirements take precedence over a
conflicting endorsement in the same audit.

## Running locally

From the repository root, point the local MCP process at an already installed
Ollama service. The following example uses the standard Ollama port. Adjust
only the loopback port if using a separate local server. The public job database
and budget journal in this example are local to the demo.

```sh
mkdir -p .crewforge/finals-preview
env CREWFORGE_PROVIDER=ollama CREWFORGE_MODEL=qwen3:4b \
  CREWFORGE_OLLAMA_BASE_URL=http://127.0.0.1:11434 \
  CREWFORGE_ENABLE_V7_COLLABORATION=true CREWFORGE_ENABLE_COMPACT_CONSTRUCTION=true \
  CREWFORGE_ALLOW_PAID_RUNS=false CREWFORGE_RELEASE_ENABLE_PAID_INFERENCE=false \
  CREWFORGE_MAX_COST_PER_RUN_USD=0 CREWFORGE_MAX_CUMULATIVE_COST_USD=0 \
  CREWFORGE_OLLAMA_THINK=false CREWFORGE_OLLAMA_NUM_CTX=8192 \
  CREWFORGE_MAX_CONCURRENCY=1 CREWFORGE_MAX_MODEL_CALLS_PER_RUN=12 \
  CREWFORGE_MAX_OUTPUT_TOKENS=2048 CREWFORGE_MAX_RETRIES=0 \
  CREWFORGE_REQUEST_TIMEOUT_SECONDS=90 CREWFORGE_RUN_DEADLINE_SECONDS=300 \
  CREWFORGE_PUBLIC_MCP_BUDGET_DB_PATH=.crewforge/finals-preview/budget.sqlite \
  PYTHONPATH=src .venv/bin/python -m crewforge.public_mcp_service \
    --host 127.0.0.1 --port 18732 --db-path .crewforge/finals-preview/jobs.sqlite
```

Connect a Streamable HTTP MCP client to `http://127.0.0.1:18732/mcp`. Discover
the tools, submit with `run_task`, poll with `get_task_status` and inspect the
answer and contributions using `get_task_result` and `get_task_trace`. To
compare, send identical text and ordered documents to `run_single_agent`.

## Document reasoning and time limits

With both experimental options enabled, the ordinary Lead planner describes each
assignment and its requested outputs once. The runtime assigns identifiers and
validates the checklist and dependencies. The scheduler limits simultaneous work
to available model slots. A document-reading specialist can select numbered
passages from short, supplied records. Each selection becomes a proposal with
the original evidence identifier and excerpt. The reviewer checks whether the
selected passage actually supports the finding. Longer records, calculations
and assignments that need peer inputs continue through the full worker contract.

The experimental single-agent control uses one deadline for its initial draft,
tool follow-ups and refinement. A timeout during refinement preserves the last
draft as partial and records the interruption. For paired testing, leave
`baseline_max_output_tokens` unset to apply the shared per-call output limit
without adding a second aggregate ceiling on the baseline's refinement rounds.
