# CrewForge V6 bounded optimization

V6 adds an opt-in end-to-end solver for recognizable bounded integer optimization problems. Enable it locally with `CREWFORGE_ENABLE_V6_COMPETITIVE_REASONING=true`. The public MCP tool schemas, authorization, provider settings and spending controls come from the checkpoint.

## What the production trace establishes

The read-only source was the archived identical-input stress test in `.crewforge/cf_final_stress_01/raw/`. The comparison uses the corrected baseline. The earlier baseline with an altered prompt remains archived and is excluded.

- Five network assignments finished. They split roster coverage, scenario optima, the robust contract, reduced-cap analysis and rebate sensitivity. Two downstream assignments depended on the first two. Task completion released those dependencies even though the upstream results lacked an independently verified exhaustive feasibility certificate.
- The 13 recorded tool executions were scalar arithmetic. They could check invoices for particular allocations. They could not check each operational constraint for those allocations or establish that the search covered all feasible rosters and scenarios.
- One review explicitly rejected a vector because two coordinates summed to nine under a cap of eight. Revision kept the same vector. A later review approved its inclusion, and the final answer called it feasible. V5.1 checked the current claim version and approval, so verified text locking reproduced the error faithfully. The fact that other tested vectors also exceeded the financial threshold did not validate this one.
- Two repairs failed to persist because they referenced their own claims. Other rejected computations lacked trusted bindings for proposed allocation quantities. Claim repair could proofread a scalar calculation, but had no executable model for checking or rebuilding the allocation and its downstream conclusions.
- The coverage scan identified 13 missing deliverables. The subsequent coverage review endorsed none, and six top-level requirements remained unresolved. No explicit cost, deadline, call-cap or output-token exhaustion was recorded. The run used 15 of 16 calls. The original code reserved two calls ahead of missing-deliverable recovery and one after the completeness review. The trace does not establish that these reserves caused the original solving failure. A single unused call could not buy both a new solution and its independent review.
- The corrected baseline's first draft did not solve the numerical problem. Its last refinement was a critique listing six unanswered requirements. The runtime completed and returned that critique verbatim. Preserving the draft would have retained its useful content, but would not by itself have solved the problem.

| Network operation | Calls | Tokens |
| --- | ---: | ---: |
| Planning and specialists | 6 | 45,095 |
| Claim and completeness review | 4 | 23,129 |
| Revisions and requirement recovery | 4 | 33,920 |
| Synthesis | 1 | 6,125 |
| Total | 15 | 108,269 |

The network took 168.97 s and cost $0.0212093. The corrected baseline took 39.46 s, used four calls and 12,532 tokens, and cost $0.0023464. The stage table groups recorded operations. It cannot split a model call into solving and reviewing tokens.

## Execution flow

**V5.1** — Plan a specialist graph, assemble claims and scalar computations, review, repair and synthesize. Assignment completion and independent claim approval can coexist with a missing feasibility proof.

**V6 bounded path** — Solve the original problem, optionally generate a blind second model, enumerate each candidate, audit its model against the sources, attempt one targeted repair when needed, and release a locked certificate through the Honesty Gate. The second solver sees the same original input without seeing the primary output. The auditor sees both. Repairs retain prior snapshots. A repair that loses an endorsed obligation is discarded unless the new audit revokes the prior model. No extra prose-generation call can rewrite the certificate.

Every candidate event stores the obligations, original structured model, deterministic certificates, candidate text and unresolved obligations. Model review events record the selected candidate, exact source quotations, endorsed requirements and actionable defects. Released certificates use existing tool execution records, evidence, versioned claims and independently registered reviewer verdicts. Reviewed source excerpts must exist in the current run. The Honesty Gate checks record ownership, the model hash, search metadata, witness feasibility and objective values, and exact agreement between the certificate and released claim. The persisted program can be rerun to reproduce a completed enumeration.

Unverified candidates remain trace records. An incomplete search cannot earn completeness credit. The network uses three scheduled model calls for a compound request and up to five with repair, before any retries allowed by configuration. Simple bounded requests skip the blind second solver. The regular path is used for other tasks.

## Internal computational interface

The model emits a `DiscreteProgram` as part of its proposal. The interface cannot execute arbitrary code and is not an additional public MCP tool.

```json
{
  "label": "Minimum allocation",
  "domains": [{"name": "units", "lower": 0, "upper": 5}],
  "nodes": [
    {"op": "var", "value": "units", "args": []},
    {"op": "number", "value": "3", "args": []},
    {"op": "le", "args": [1, 0]}
  ],
  "constraints": [2],
  "objective": 0,
  "direction": "min"
}
```

This returns an optimum of 3 and witness `units=3` after checking all six assignments. Rational literals are strings such as `"17/4"`. Zero-based operand indices must refer backward in the expression graph. Numeric operators include arithmetic, min, max and absolute value. Comparisons, Boolean operators and a conditional numeric expression support constraints and piecewise costs or rebates. Reuse a variable across scenario constraints for a shared decision. Use distinct variables when a scenario can reoptimize after realization. An optional named parameter and up to 24 supplied sweep values can test discrete thresholds.

Up to 16 integer variables with 500 values each, 160 nodes and 32 constraints are admitted. The enumerator limits the Cartesian product across sweep points to 120,000 states and enforces a one-second search deadline per program, with a shorter remaining run deadline honored. At most three programs share a roughly 1.8-second compute window per candidate. Rational intermediates are capped at 128 bits. A completed search can report proven optimal or infeasible. Interrupted searches report a feasible witness without optimality or unknown. The certificate counts ties exactly for a completed search and displays at most four witnesses per point.

## Controls and evaluation

The historical baseline remains available at the pinned checkpoint, and V6 is off by default. The opt-in single-agent solver uses the same program contract and enumerator. It self-checks with the same role instead of claiming independent review. For regular compute-matched baseline refinements, the opt-in guard preserves the last draft when a refinement is recognized as critique-only and reports remaining obligations. The conservative guard is not a general detector of answer degradation.

For a fresh blinded evaluation, freeze the unseen tasks, reference documents and grading rubric in advance. Use both historical and improved single-agent controls. Send identical hashed inputs, model and reasoning effort, record the requested and returned models, and use the same provider and run protections. Where practical, add a separately labeled comparable-compute cohort. Report actual calls, tokens, latency and cost per run. Keep grading materials out of both execution paths and retain failed and partial runs. Score factual correctness, coverage, feasibility and proof quality, evidence integrity and usefulness, with penalties for unsupported assertions. Keep the archived stress test in regression testing only.

The initial slice does not implement symbolic sensitivity, general optimization beyond the bounded domain, cross-candidate merging, or open-ended answer synthesis. The semantic audit can still mistranslate source requirements. The legacy release guard catches the observed same-claim tuple resurrection when the explicit review says that tuple violates a constraint, and does not replace general semantic verification. The archived replay tests that release defect in isolation. Scripted tests verify orchestration and mathematical properties and cannot establish live reasoning quality or competitive superiority.

## End-to-end acceptance extension

Scenario portfolios reuse the expression DAG to enumerate an operational table per scenario. Exact-sum groups and dependent upper bounds prune the search without changing the feasible set. An optional existential suffix retains one witness per prefix. The validator prevents grouping keys or reported costs from depending on projected variables. Consequently the table can represent all distinct total dispatches while retaining a feasible critical dispatch for each.

A portfolio query names its scenario legs, numeric bounds and objective columns. Separate mode can emit the minimum for every operational key or only the overall optima. Common mode takes the maximum of the per-leg minima for each shared feasible key, then minimizes over those keys. Queries can restrict to an earlier unique scenario-optimal key. Sweeps adjust a metric by an exact integer parameter times an indicator or other column. Operational key sets, per-scenario minima, common optima, tied key sets and witness rows are persisted. Witness counts refer to distinct retained prefixes where projection is enabled.

The portfolio path caps traversal at 120,000 visits and 8,000 stored rows per table, 500,000 query-row examinations, 900 retained result witnesses and 32,000 rendered characters. Its compute window is three seconds per candidate, within the run deadline. It returns an unknown result when a limit prevents exhaustive completion. A separate memo call sees the computed results. The model auditor reviews the memo alongside the encoded model and exact source text. Unapproved prose is withheld while the locked certificate can still be released as partial. No post-review model call rewrites the answer.

The known-case acceptance reads the exact original persisted network prompt and document list, then runs through the public Streamable HTTP server. A scripted provider proposes two intentionally incorrect models, identifies the source conflict, proposes a repair and reviews its output. A separate brute-force oracle checks the persisted certificate. The oracle is only invoked in test assertions. The local replay provided all six deliverables, 51 rebate points and the original and restored-cap witnesses in eight calls at zero cost. A standing limitation is that this exercises the engine with deliberately scripted semantic review. It does not demonstrate that a real model will extract or audit the same model.

### Reproduce locally

From the repository root with development dependencies installed and the original private archive available:

```sh
CREWFORGE_ALLOW_PAID_RUNS=false CREWFORGE_RELEASE_ENABLE_PAID_INFERENCE=false \
  PYTHONPATH=src .venv/bin/python -m tests.test_v6_acceptance
```

Connect an MCP client to `http://127.0.0.1:8766/mcp` using Streamable HTTP. The preview uses a scripted provider and disposable storage. Use the exact original prompt and document list for the full replay. For a reproducible acceptance run that also exports the exact answer and certificates:

```sh
CREWFORGE_ALLOW_PAID_RUNS=false CREWFORGE_RELEASE_ENABLE_PAID_INFERENCE=false \
  CF_V6_ACCEPTANCE_EXPORT="$PWD/.crewforge/v6_acceptance" PYTHONPATH=src \
  .venv/bin/python -m pytest -q tests/test_v6_acceptance.py
```

The original archive is read-only. The new exports stay under the ignored `.crewforge/v6_acceptance/` directory. The local fixture lives in the test tree and is excluded from the production image.

### Proposed paid acceptance after approval

Run exactly one V6 network task through an isolated local public MCP server with the feature enabled and the real OpenAI provider. Use the immutable archived input, a single idempotency key and a budget authority reconciled with prior spending before submission. Keep the historical $0.05 maximum run commitment, 16 calls, zero retries, gpt-6-luna at low effort, an 8,192 output-token cap per call, a 180-second request timeout and a 480-second run deadline. Do not start unless the existing authority can reserve the run while preserving judge allowance and the protected reserve. Export the exact result, model identities, certificates, all operations and reconciled cost. Compare all six requirements against the offline oracle only after the task is terminal. Freeze the outcome, including any failure. Proceed to genuinely unseen paired V6 network versus V6 tool-matched single-agent tasks only with separate approval.
