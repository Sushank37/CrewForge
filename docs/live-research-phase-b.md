# Opt-in live research

`CREWFORGE_ENABLE_LIVE_TOOLS` defaults to false. A disabled or nonmatching request follows the existing answer path. With the flag enabled, the router examines the user's request before inference. It distinguishes record-relative words such as “currently approved” from an explicitly requested outside lookup. The public MCP tool signatures are unchanged.

## Execution

A matched request has one structured planning attempt. The validated actions are a Frankfurter currency lookup and up to two hosted discovery queries. There is no inventory provider. Pure flight-inventory requests report the limitation. Page slots are shared across queries and the typed lookup. Both lanes use the same numbered evidence, timestamp and acquisition notices. The hosted search response contributes URLs only. A page must pass independent fetching, extraction and screening before it contributes text.

The run store records one evidence entry per fetched passage, with its source URL, title, domain, publication date when available, retrieval time and content hash. FX supplies two distinct entries: the published reference rate and CrewForge's Decimal conversion. The acquisition trace distinguishes planner, discovery, fetch, screen, FX and snapshot events. An exclusion records the reason and a digest. No excluded passage body enters the model context.

The live network path uses the existing draft, independent review, targeted repair and Honesty Gate. A live answer can only use approved gate selections for its substantive claims. Source markers resolve to the associated URL. Verbatim quotes and numeric values are checked in the cited body. FX quantities are checked against the computed conversion and displayed with the reference date. When comparing competing observations, the report identifies each source, date and quotation. Directly comparable observations are grouped mechanically. Reviewers can identify differently worded conflicts by returning two independently checked passage quotations. Failure to recognize every possible semantic conflict remains a model limitation.

Acquisition failures produce timestamped notices. An independent obligation in the same request can still be answered from supplied records, recomputed arithmetic or independently reviewed timeless guidance. The single-agent control uses the same evidence and citation checks and retains its own refinement behavior.

## Timing, accounting and parity

| Control | Default |
| --- | --- |
| Live model-call limit | 11, bounded by the ordinary per-run model-call limit |
| Live execution deadline | 160 seconds, bounded by the ordinary run deadline |
| Acquisition time within that deadline | Up to 50 seconds |
| Requests to hosted discovery | Up to two, one action per request |
| Discovery output | 256 tokens per request |
| Live acquisition allowance | $0.15 per run and $0.60 per UTC day, subject to ordinary spending controls |

The three additional model-call slots above the draft-first default of eight accommodate one planner and two search requests. The 60 additional seconds cover hosted lookup and source retrieval. Both the call count and execution deadline include acquisition. Queueing, DB initialization and final persistence can add client-visible time. Set live execution limits with `CREWFORGE_LIVE_MAX_MODEL_CALLS` and `CREWFORGE_LIVE_DEADLINE_SECONDS`. `CREWFORGE_LIVE_FRESHNESS_DAYS` defaults to seven. The dated FX label is mandatory regardless of age.

Phase 0 used 84 output tokens (43 reasoning) at the default context and 76 (35 reasoning) at low context. Discovery discards generated prose. The 256-token limit leaves room for variation. It cuts one request's reservation by $0.000128 at the repository's default gpt-6-luna output price.

For a 40-byte query at repository pricing, the single-action reservation is `(40 + 2048 + 131072) × 2.5 × $0.10 / 1M + 256 × $0.50 / 1M + $0.01 = $0.043418`. Two such requests would total $0.086836 in estimates before any reconciliation. The actual second admission uses the settled first charge or its held reservation. At the planner's 220-character query limit, even 880 UTF-8 bytes reserve only $0.043628 for a single action under this pricing. The ordinary default $0.05 per-run cap covers the *entire* job, including the answer. A second lookup can be refused even when the first settled for about a cent. The separately metered research scope includes planning, discovery tokens and the configurable per-action fee. Source and FX HTTP requests have zero inference cost.

The first identical caller funds acquisition. A paired caller in the same running service joins the in-flight request or reuses the snapshot for up to ten minutes on the same UTC date. The key includes the prompt, document identities and contents, conversation context, database, provider, model and freshness policy. Both jobs receive the same snapshot fingerprint. The cache holds 32 snapshots; eviction, process restart or a different replica ends reuse. Answer generation and review are billed to each job separately. Unknown provider charges keep their reservations; an upstream billing overrun can exceed its estimate.

## Offline acceptance

The two earlier rounds contained 38 network drafts. An additional later round supplied 13, and four further prompts came from saved public jobs. The same archived provider outputs were exercised through the unmodified main release and the candidate. Each run used a disposable database. For live-matching routes the additional planner response was scripted; the archives contain no research snapshots.

| Case | Total | Routed to research | Flag-on answers byte-identical to main |
| --- | ---: | ---: | ---: |
| Museum | 11 | 0 | 11 |
| Grant | 11 | 0 | 11 |
| Calibration | 7 | 0 | 7 |
| Square root | 15 | 0 | 15 |
| C-88 | 1 | 0 | 1 |
| Cloud bill | 1 | 0 | 1 |
| GCD | 1 | 0 | 1 |
| Flight inventory | 7 | 7 | 0 |
| USD to INR | 1 | 1 | 0 |

All 55 flag-off releases matched the unmodified-main replay byte for byte. On the 47 non-live runs the call counts and accounted costs also matched individually. Tests for actual source selection, acquisition, arithmetic correction, review, failure handling and overlapping comparisons use mocked HTTP. The latest ECB fixture was captured from Frankfurter separately; its publication date is 4 December 2026. Fresh real-model answer quality and provider latency require the later acceptance phase.
