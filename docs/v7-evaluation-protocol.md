# V7 competitive evaluation protocol

## Freeze before execution

1. Create separate development and held-out sets. Cover bounded integer and
   multi-scenario optimization, probability, financial and source-grounded
   decisions, logical deduction, conflicting evidence and multi-stage reasoning.
   Include missing information, infeasibility, tied optima and sensitivity cases.
   Keep the archived logistics problem exclusively in development.
2. Freeze the case order, primary endpoint, sample size and run policy. Record
   SHA-256 hashes of each exact prompt, its ordered document list, the rubric,
   experiment configuration and engine commit. Hash the model profile or digest
   when available. Keep independent worked answers in a private scoring store
   that no inference process can read.
3. Register the full network and improved tool-matched single agent as the
   primary paired comparison. Give both the same model and reasoning effort,
   original inputs, deterministic computation, provider timeout, maximum
   output per call, total call and token limits, run deadline and cost cap.
   Preserve normal single-agent refinement and draft selection. Keep the frozen
   historical control as a separate contextual comparison.
4. Rotate system order within pairs and use deterministic submissions with
   original input hashes and idempotency keys. Retain every partial, failed,
   timed-out and invalid answer with its cause. Any preregistered retry policy
   applies identically to all arms. Use a separate execution authorization and
   reservation preflight for any future paid run.

## Blinded scoring

Randomize candidate labels and keep the mapping in a separate private file.
Supply the evaluator only the questions, identical source documents, exact
user-facing answers and the frozen rubric for those cases. Hide system
identities, technical metadata, traces and remaining unseen cases. Score each
answer independently and lock scores before unblinding. Record whether the
grader was human, AI-assisted or automated.

| Dimension | Maximum |
| --- | ---: |
| Factual correctness, including mathematical correctness | 30 |
| Requirement coverage | 25 |
| Evidence grounding | 20 |
| Internal consistency | 15 |
| Usefulness and justified uncertainty | 10 |

Deduct five points per distinct unsupported material assertion, with a maximum
deduction of 20 and final score clamped to 0–100. A missing answer receives zero.
Evaluate feasibility witnesses, objective direction, optimality proof scope,
coverage of ties and sensitivity settings against independent oracles. Score
actual supported content in partial answers. Use preregistered per-requirement
checks rather than the system’s completion label.

## Resource and mechanism analysis

Report paired score differences, per-requirement correctness, proof quality,
failure counts and unsupported assertions. Report per-operation calls,
input/output/reasoning tokens where available, provider and wall time, actual
cost and outstanding reservations. A common cap provides comparable limits.
Equal compute requires measurement. Report equal-model and comparable-actual-
compute analyses separately and retain outliers and failed runs.

For each substantive contribution, identify the artifact version, producer,
consumer, evidence, and resulting change to a computation or decision.
Acknowledgement establishes receipt. A correct outcome or experimentally
isolated difference establishes value. Compare with matched ablations when
their controls have been independently verified.

| Arm | Controlled difference |
| --- | --- |
| Full network | Ordinary typed handoffs, independent challenge and bounded reassignment |
| No peer exchange | Remove optional peer inputs, preserve mandatory deterministic compiler prerequisites and access to original sources |
| No independent challenge | Disable pre-assembly challenge, preserve mandatory independent source audit and Honesty Gate for anything released |
| No reassignment | Set `CREWFORGE_ENABLE_V7_REASSIGNMENT=false` |
| Tool-matched single agent | One reasoning identity, same data and tool access with normal refinement |

The peer and challenge ablations need dedicated instrumentation and exposure
tests before use. Keep unreleasable diagnostic candidates outside the answer
quality comparisons. Use a frozen pairing analysis and uncertainty intervals
for a sufficiently powered study. Small local smoke runs characterize local
behavior and failures, and do not establish competitive superiority.
