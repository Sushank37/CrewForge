# Official MCP acceptance evidence

On November 29, 2026, the project owner ran both CrewForge systems through GitHub Copilot connected to the [public HTTPS Streamable HTTP endpoint](https://crewforge-production-1e4fcb21.up.railway.app/mcp). CrewForge’s endpoint requires no end-user login, API key or token. Copilot’s own account requirements are separate.

Production records confirm one completed network run and one completed single-agent run for `v51_fresh_03` on release `e4c35ef5245bd6bf9cb813ade7da76e4574de8d7`. The two submitted prompts had the same frozen SHA-256 fingerprint and neither included reference documents. Both requested and returned OpenAI `gpt-6-luna`. The owner identified Copilot as the client, and both terminal results were verified independently from the production service.

| Observed production result | Network | Single agent |
| --- | ---: | ---: |
| Execution status | Completed | Completed |
| Model calls | 9 | 4 |
| Total tokens | 31,347 | 9,305 |
| Elapsed time | 56.73 s | 26.42 s |
| Reconciled inference cost | $0.0062299 | $0.0023749 |
| Independent verification | Honesty Gate passed, 6 of 6 requirements answered | Baseline, independent gate not applied |

The completed pair verifies the real-assistant workflow for submitting a job, retrieving its result and running the same task with a single agent. The public endpoint exposes all six tools, including status, trace retrieval and cancellation. Cancellation was covered separately by offline integration tests.

The original answers, verification records, traces and model usage were preserved in the private experiment archive. Independent blinded AI-assisted grading is complete. The network scored 99/100 and the single agent 100/100 on the Copilot case. Both earned 30/30 for factual correctness and 25/25 for coverage with no unsupported assertion penalties. The two systems consumed different amounts of compute. The earlier website pair ran on a different release. See the [benchmark report](BENCHMARK.md) for the two-case results and limitations.
