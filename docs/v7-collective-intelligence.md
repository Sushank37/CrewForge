# CrewForge V7 collective intelligence

V7 is an opt-in experimental configuration based on V6.2 commit
`9b0fdddf084879bebdb77fecf45d6a65be0e0dcf`. The production configuration,
default network path, public MCP tool schemas, historical controls and pricing
settings retain their existing behavior.

## What V6.2 established

The V6.2 scripted stress fixture used six model calls for recruitment,
operational constraints, economics, scenario queries, a decision memo and a
source audit. The six artifacts were the model-generated foundation,
operations, economics and queries, a deterministic compiled assembly with
certificates, and a model-generated verification verdict. The five persisted
handoff messages described both model and software consumers. Scenario analysis
received the operational model and economic expressions in its prompt. The
compiler used both along with queries, and the independent auditor received the
source text, assembled program and proof. A separate scripted case verifies that
operations and economics overlap when the tasks have different owners and two
provider slots are available. With one slot, they run serially.

Most ordinary requests already use the lead planner, scheduler, specialist
workers, ledger, reviewer pool and targeted repair. The typed optimization
workflow also uses the scheduler, message bus, ledger, model executor and
Honesty Gate. It retains a specialist adapter for generation, deterministic
assembly and model-to-source auditing. The audit checks the encoded program
against the request. The certificate proves only the encoded program. Ordinary
claim review remains appropriate for the general task path.

## What changed

- Recruitment persists the typed role, owner, capability, dependencies and
  call ceiling before the specialist starts. The existing planner chooses
  whether to combine formulation, which obligations warrant work and whether
  scenario analysis is required. The scheduler runs ready independent work
  within existing resource limits.
- Artifact identity is scoped to the run and kind. A SQLite write transaction
  checks current task ownership and immutable prior version, then validates
  every prerequisite version transitively and appends the publication event.
  Old descendants become unusable after a change to an upstream version.
  Unrelated artifacts remain usable. The in-memory workspace still holds the
  typed objects used for execution.
- Typed handoffs have stable identities, a consumer-task correlation and pinned
  artifact references. Recipient-specific delivery and acknowledgements are
  persisted with their respective events. A duplicate send or acknowledgement
  cannot manufacture another event. Consumers validate run, sender, correlation
  and artifact versions. Consumption receipts distinguish input presented to a
  model, deterministic assembly, and independent audit. Delivery alone
  establishes no contribution to the answer.
- When a specialist fails with an eligible, settled outcome, the scheduler can
  transfer one task per run. The replacement is already recruited. It is
  selected by declared capability overlap, availability and assigned work,
  with a deterministic tie break. The existing room for verification limits
  recovery. Unknown financial outcomes, an exceeded deadline and exhausted
  capacity prevent redispatch. Reassignment fences out the old owner.
- Exact source binding now accepts a unique literal quotation for an otherwise
  unresolved alias and reuses the arithmetic parser for spelled-out values.
  Exact quotation, explicit heading consistency and independent semantic review
  still govern release.
- The office inspector shows actor-attributed artifact activity and review
  verdicts. Public traces carry sanitized event text and assignment status.
  Internal receipts retain the exact versions, tasks and producers.

## Execution and failure recovery

A network run can recruit separate operational and economics specialists.
They receive the same original request and source-bound foundation. Their
outputs feed scenario queries when needed. The compiler produces proofs with
the deterministic tools. An independent verifier checks those proofs and
whether the model matches the actual task. The Honesty Gate decides which
endorsed findings and separately approved memo can be released.

In the scripted replacement fixture, economics failed with a settled validation
error. The valid operational constraints were published once. A capable
available owner replaced only the failed economics task, then the compiler used
both current artifacts and the independent audit approved the result. Changing
the failure to an unknown bill blocked reassignment and safe release. In a
separate scripted fixture, the auditor found a feasible counterexample to a
missing lower bound, repair changed just that operational artifact, and the
unchanged economic model was reused.

Transactions prevent two owners from publishing the same next version and
prevent an old owner or cancelled run from publishing a new version. Persisted
events survive process exit. Automatic inference resumption is intentionally
absent, since an interrupted provider call can still be billed. Existing public
job interruption and idempotency safeguards continue to apply. V6.1 bounded
financial journal operations and atomic reservations are reused.

## Known stress regression and generalization

The recorded V6.1 outputs are development regressions. Of the original 40
source bindings, V6.2 retained 34 and V7 retains 36. The additional two are a
spelled-out number and a uniquely occurring quote with a descriptive alias.
Four unresolved parameters share a capacity quotation containing wording absent
from the source and are rejected. Retaining a binding confirms occurrence and
value. Semantic interpretation remains a separate check.

The archived large programs had 37,015,056 Cartesian states. The existing
explicit exact sums and dependent upper bounds reduce each recorded feasibility
search to 2,520 assignments. An exhaustive comparison on a smaller independent
fixture validates the pruning and feasible witnesses. The archived expressions
have a constant objective, so that replay establishes feasibility only. A
separate scripted run uses the original archived prompt, complete structured
models and the actual exact solvers. It checks all six deliverables and all 51
rebate settings against the independent oracle after execution.

Fixtures also cover a non-logistics exact expected-payout maximization with
mutually exclusive choices, document reconciliation and logical dependencies,
an invoice using versioned numeric input, multi-scenario alternatives, partial
enumeration and infeasibility. Scripted providers demonstrate contract,
orchestration and release behavior.

## Local validation

A delayed Streamable HTTP MCP run exercised the built Obsidian application in
Chrome. The browser fixture bridged the guest API routes to the real local MCP
responses. The MCP trace recorded three recruited agents, a running specialist
and pending verification before release. Tool discovery returned the six
existing tools. The completed job returned a certificate with a fully verified
answer. Authentication, guest isolation and cancellation have separate tests in
the offline suite.

An installed Ollama `qwen3:4b` model ran two frozen development pairs over
loopback, with identical model, settings, tools and deadline per pair. Each ran
once. There were zero cloud charges. The cold model load affected the first
network run, so these timings do not estimate a controlled latency difference.

| Case | System | Result | Calls | Reported tokens | Engine seconds |
| --- | --- | --- | ---: | ---: | ---: |
| Kiln batches | V7 network | Failed | 1 | 0 | 52.08 |
| Kiln batches | Tool-matched single agent | Partial | 3 | 2,010 | 102.42 |
| Ridgeline planning | V7 network | Partial | 4 | 2,159 | 126.85 |
| Ridgeline planning | Tool-matched single agent | Partial | 3 | 2,159 | 85.20 |

The kiln network timed out during recruitment. The two baselines exhausted
their fragment attempts on an unsupported operator or invalid token.
Ridgeline's network persisted invalid operations artifacts, reassigned once
and reached its deadline during that replacement attempt. The traces show
successful structured generations but no verified executable model in either
pair. An independent calculation gives (one small batch, two large batches)
at 22 credits, and three and four vans at 21 and 28 credits for the two
scenarios. None of the four releases establishes its expected results. Tokens
reported as zero for a timed-out request indicate absent returned usage;
underlying generation may have occurred.

## Boundaries

The typed vocabulary covers bounded discrete and portfolio problems. The
generic path still handles other tasks. Missing or rejected parameter fragments
remain visible and must be repaired or independently resolved before dependent
conclusions can be certified. V7 does not implement a universal typed workspace,
distributed leases, process-resume inference, adaptive historical scoring,
or a general-purpose symbolic interpreter. Model equivalence, answer quality
and contribution under comparable measured compute require separate evaluation.
See the [evaluation protocol](v7-evaluation-protocol.md) and
[Ruflo audit](v7-ruflo-architecture-audit.md).
