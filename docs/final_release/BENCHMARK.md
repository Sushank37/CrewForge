# CrewForge benchmark report

Team Git Commit · SEED Hackathon 2026 · November 29, 2026

## Two paired production cases

| Frozen case | Production surface | Network score | Single-agent score | Runtime status |
| --- | --- | ---: | ---: | --- |
| `v51_fresh_02` | Hosted guest website | 99/100 | 100/100 | Network partial, single agent completed |
| `v51_fresh_03` | GitHub Copilot over public MCP | 99/100 | 100/100 | Both completed |

All four answers received **30/30 for factual correctness**, **25/25 for semantic requirement coverage** and **zero unsupported assertion penalties**. On case 02 the network received 19/20 for evidence and grounding. On case 03 it received 9/10 for usefulness and uncertainty handling. The single agent received full marks in both cases.

The case 02 network answer covered all requirements in blinded grading. The production tracker still marked the run partial because a reviewed statement lacked an explicit coverage endorsement. Case 03 ran after the completion-tracking fix, on a different release, and both runs completed. These observations describe two cases and do not establish a statistically reliable improvement or network superiority.

## Release provenance

| Case | Deployed commit at execution |
| --- | --- |
| `v51_fresh_02` | `9f49086b0f4f7f6a6a01d32244df42129589061b` |
| `v51_fresh_03` | `e4c35ef5245bd6bf9cb813ade7da76e4574de8d7` |

## Protocol

For each case the two systems received the same frozen prompt and reference document set and requested and returned OpenAI `gpt-6-luna`. Candidate identities were withheld and randomized independently by case. The independent evaluator used **blinded AI-assisted grading**. After unblinding, the four grading rows were checked against the original label mapping and their totals were recalculated. Evaluators saw the task and candidate text, with application-generated trace identifiers and status reports removed. The original production answers remain archived.

The five scoring dimensions were factual correctness (30), coverage (25), evidence and grounding (20), internal consistency (15), and usefulness and uncertainty handling (10). Each distinct unsupported material assertion carried a five-point penalty, capped at 20 points.

## Measured resource use

Elapsed time is measured from job creation to completion. Cost is reconciled CrewForge inference cost.

| Case | Mode | Model calls | Total tokens | Elapsed | Actual cost |
| --- | --- | ---: | ---: | ---: | ---: |
| 02 | Network | 8 | 33,490 | 51.10 s | $0.0065770 |
| 02 | Single agent | 2 | 3,480 | 8.16 s | $0.0007436 |
| 03 | Network | 9 | 31,347 | 56.73 s | $0.0062299 |
| 03 | Single agent | 4 | 9,305 | 26.42 s | $0.0023749 |

The network used more calls, tokens, time and inference spend in both pairs. This was a same-model comparison with different observed compute. Compare within each case because the systems did not run on one shared release across both cases.

## Earlier evaluations

| Earlier evaluation | Cases | Single agent | Network |
| --- | ---: | ---: | ---: |
| V2 | 10 | 96.5 | 55.5 |
| V3 | 5 | 97.4 | 65.0 |
| V5.1 first fresh case | 1 | 99 | 65 |

The earlier results used different snapshots and are reported separately. A scripted replay of the first V5.1 case recovered all 16 deliverables offline. That replay tested the implementation and did not measure live model performance.
