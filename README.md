# CrewForge

CrewForge gives an AI assistant a team to consult and a single agent to compare it with. Give both the same question and records, read their answers side by side, and open the trace to see which claims drew objections and what changed before release. Built by Team Git Commit for the SEED Hackathon 2026 *Chain of Command* challenge.

[Try CrewForge as a guest](https://crewforge-production-1e4fcb21.up.railway.app/) · [Connection guide](https://crewforge-production-1e4fcb21.up.railway.app/connect) · [Public MCP endpoint](https://crewforge-production-1e4fcb21.up.railway.app/mcp)

## How an answer is made

1. **Draft.** A single-agent-equivalent drafter writes a complete answer to the original request. When you supply records, it can cite them.
2. **Review.** The engine splits the draft into claims. Deterministic checks test citations and arithmetic where possible. Independent reviewers assess the claims against the request and the available evidence.
3. **Repair.** A reviewer can object to a specific claim. The repairer revises disputed material, and the revision goes back through verification. The engine can discard a repair that loses useful coverage.
4. **Release.** The Honesty Gate applies the release policy. Read the answer and any visible caveats together. The trace records the drafter, reviewer verdicts, repair attempts and edits. The optional single-agent comparison uses the same inputs and reports actual calls, tokens, elapsed time and cost.

## Connect your assistant

The hosted CrewForge endpoint accepts **Streamable HTTP** without a CrewForge login, API key, token or authorization header. Your assistant may require its own account. In VS Code with GitHub Copilot, open the Command Palette, select **MCP: Add Server**, choose **HTTP**, paste the endpoint below, and name the server **CrewForge**. Open Copilot Chat’s tool picker and confirm the six tools appear. Listing them does not start a reasoning job.

```text
https://crewforge-production-1e4fcb21.up.railway.app/mcp
```

| Tool | Use it to |
| --- | --- |
| `run_task` | Submit a prompt and optional reference documents to the team. Keep the returned task ID. |
| `get_task_status` | Poll that ID for progress and execution status. |
| `get_task_result` | Retrieve the released answer, sources, verification summary and usage once ready. |
| `get_task_trace` | Inspect recorded contributions, checks, objections and repairs. |
| `run_single_agent` | Submit the identical prompt and documents to the single-agent control. Poll its own task ID. |
| `cancel_task` | Request cancellation of a queued or running job by ID. |

## Run locally

Install Python 3.12, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). Start Ollama locally and make sure `ollama list` includes `qwen3:4b` (download it with `ollama pull qwen3:4b` if needed). From the repository root, start the same six-tool MCP interface with local inference:

```sh
uv sync --python 3.12
export CREWFORGE_PROVIDER=ollama
export CREWFORGE_MODEL=qwen3:4b
export CREWFORGE_ENABLE_DRAFT_VERIFY=true
export CREWFORGE_ALLOW_PAID_RUNS=false
uv run crewforge-public-mcp --host 127.0.0.1 --port 8000
```

Connect the assistant to `http://127.0.0.1:8000/mcp`. To inspect the local dashboard, build its frontend with Node.js 20 and start it in a second terminal from the repository root:

```sh
(cd frontend && npm ci && npm run build)
uv run crewforge-dashboard --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` for the dashboard. The hosted guest experience is available from the link above.

## What the evaluation showed

The submission deck reports real runs using `gpt-6-luna`. Answers were graded blind against predefined keys with AI assistance. In the paired comparisons, required points came first and unsupported assertions broke ties.

| Check | Observed result |
| --- | --- |
| Museum records | CrewForge covered every required point in **5/5** runs. The same-model single agent also did so in **5/5**. |
| Grant release and calibration | Across **seven paired runs** (four grant, three calibration), CrewForge finished **ahead in 3, tied in 2, and behind in 2**. |
| Flight-price honesty | In **3/3** runs, CrewForge acknowledged the live-data limitation and invented no fare, airline or flight number. |

These were repeated runs on a small set of tasks. They show where independent review helped and where a single agent did better. They do not establish a general performance advantage.

## Known limitations

- Completion labels sometimes disagreed with independently scored answers. The web UI removed the completed/partial answer badge and completeness verdict. The MCP status fields remain available for polling. Assess answer quality from the released text, cited records and trace.
- Both systems missed the required fallback when calibration expired. When a deadline changes the required action, check that the answer covers what happens on either side of it.
- A how-to answer can explain the method and still omit the worked example. Independent review does not guarantee a complete demonstration.
- CrewForge can reason over supplied records and check supported calculations. The public service cannot independently verify live fares or availability.
