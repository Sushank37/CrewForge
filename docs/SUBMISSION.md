# CrewForge technical submission

Team Git Commit · SEED Hackathon 2026 · Chain of Command

## Product

CrewForge coordinates a team of reasoning agents and shows where its answer came from. The planner recruits specialists based on the task and schedules work by dependency. Agents submit findings, challenge one another and use a shared deterministic calculator. Independent reviewers audit evidence and derived claims. The lead reconciles the work, and the Honesty Gate releases verified conclusions or explains unresolved limits.

The hosted website opens to guest chat and offers a separate authenticated workspace. Guests can ask follow-ups, carry reference documents across turns and open the agent office to see assignments and progress. The same-input comparison is available on demand.

## How judges connect

The public endpoint uses Streamable HTTP over HTTPS. CrewForge requires no login, password, API key or token. The team and single-agent runs are asynchronous. Judges can submit, poll, retrieve answers and sources, inspect agent contributions or cancel a job from their own assistant.

| Tool | Purpose |
| --- | --- |
| `run_task` | Submit a task to the agent team. |
| `get_task_status` | Poll a job’s progress and terminal state. |
| `get_task_result` | Read the answer, evidence, verification and open requirements. |
| `get_task_trace` | Inspect assignments, agent messages, calculations and review decisions. |
| `run_single_agent` | Run identical input through the same-model single-agent workflow. |
| `cancel_task` | Stop a queued or active job. |

- [Public MCP endpoint](https://crewforge-production-1e4fcb21.up.railway.app/mcp)
- [Hosted website](https://crewforge-production-1e4fcb21.up.railway.app/)
- [Repository](https://github.com/Sushank37/CrewForge)
- [Live release health](https://crewforge-production-1e4fcb21.up.railway.app/health)

## Technical safeguards

- The claim ledger pins evidence, claims and calculations to their versions. Reviewers verify source applicability and the lead must recover or disclose gaps.
- Completion and release safety are separate. A bounded review can endorse fulfilled requirements while leaving genuine gaps open.
- Follow-up runs carry bounded context and source documents. Previous assistant answers remain fallible context. Comparison uses the selected turn’s immutable inputs.
- Guest and MCP jobs share production budget enforcement. Authenticated workspace data is isolated from anonymous sessions.

## Production evidence

The accepted public release is `e4c35ef5245bd6bf9cb813ade7da76e4574de8d7`. A real GitHub Copilot session completed the network and single-agent runs for the same frozen case. The network answered all six tracked requirements and passed the Honesty Gate.

Independent blinded AI-assisted grading scored the network **99/100** and the single agent **100/100** on each of two cases. All four answers earned **30/30 factual correctness**, **25/25 coverage** and no unsupported assertion penalties. The earlier guest website case ran on `9f49086b0f4f7f6a6a01d32244df42129589061b`. Its network result remained partial in the runtime tracker despite full semantic coverage. Both runs in the later Copilot case completed. The network consumed more compute in both pairs. This two-case result is descriptive.

See the benchmark report for measured calls, tokens, elapsed time, cost and methodology. The public materials contain aggregate results. The identity mapping, private references and raw traces stay with the evaluation archive.
