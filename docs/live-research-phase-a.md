# Live research primitives

Phase A provides library methods for discovery, public-page retrieval, passage extraction and dated currency conversion. This document describes the initial library checkpoint. [Phase B integration](live-research-phase-b.md) describes the opt-in execution paths. The default for `CREWFORGE_ENABLE_LIVE_TOOLS` is false. At the Phase A checkpoint neither runner called these methods. This phase adds no public MCP tools.

## Hosted discovery and reservations

`OpenAIProvider.web_search` uses the Responses API, requests source metadata and returns candidate URLs, citation offsets, the returned model, usage and the observed search-action count. Answer text from discovery is discarded. Each dispatch consumes one normal model-call slot. The default context size is low. `CREWFORGE_LIVE_SEARCH_MAX_TOOL_CALLS` defaults to one per request and accepts one or two. The run may consume at most two search actions in total.

Before dispatch, BudgetManager reserves a token estimate and the fee for every allowed action. The estimate counts the UTF-8 query bytes, 2,048 formatting tokens, 131,072 context tokens per allowed action, a 2.5× input pricing allowance for cache writes, and 256 output tokens after the Phase B adjustment. Configure model token prices and the cached-input multiplier through the existing pricing settings. `CREWFORGE_LIVE_SEARCH_FEE_USD` defaults to $0.01 per action. A complete receipt settles actual usage and action fees, releasing unused capacity. A missing count keeps the reservation as an unknown charge. If the provider exceeds the requested maximum, CrewForge discards its results and records all observed charges. A reservation limits authorized dispatches; a provider billing beyond that envelope can still produce a higher invoice.

Live reservations share the existing persistent budget authority, normal model-call limits, cumulative ceiling and reserve. Additional limits are `CREWFORGE_LIVE_MAX_COST_PER_RUN_USD` (default $0.15) and `CREWFORGE_LIVE_DAILY_CAP_USD` (default $0.60, across runs per UTC reservation date). Held and unknown amounts count. An exhausted live allowance also prevents fetching. With repository defaults the ordinary $0.05 per-run limit is tighter. At default gpt-6-luna pricing a 40-byte query reserving one search action commits $0.043418 before dispatch. Two actions in a single such request would require $0.086186 and would be refused at a $0.05 run cap. Public-page and FX retrieval have no model charge.

## Source ranking and fetching

1. Inspect up to 64 URL citations and 128 listed sources. Citation URLs precede other candidates.
2. Within each group, prefer official .gov and .int hosts and exact primary hostnames supplied by the caller. Retain provider order for ties. This preference helps choose sources; it does not establish the truth of a passage.
3. Reject unsafe URLs, blocked hosts and their subdomains, and hosts resolving to non-public addresses. Keep one URL per registrable domain using the bundled Public Suffix List. Stop at the requested number of pages (default and maximum six) or the discovery DNS deadline.
4. Fetching validates the destination again and connects to the checked IP with the original Host and TLS server name. All page and robots redirects repeat validation. Fetching supports HTTP(S) on ports 80 and 443, follows at most three redirects, respects robots.txt and permits one transient retry within a 12-second total deadline. Three transient failures open a source circuit for 60 seconds.
5. The fetcher accepts uncompressed HTML, plain text and JSON up to 1,500,000 bytes. It retains up to 32 successful pages for 10 minutes per fetcher instance. Each requested page, including a cache hit or a failed fetch, uses one of six persistent page slots per run.

## Evidence passages and reference rates

Extraction removes scripts, styles, navigation, common hidden markup and hidden text identified by supported CSS rules. It screens instruction-like content before forming passages and logs the exclusion reason and content digest. A screen based on patterns cannot establish that arbitrary web text is safe. Each page contributes at most 12 passages of 1,000 characters. Passages carry their source URL, title, domain, source date when recognized, UTC retrieval time and page hash. Unknown dates stay unknown. A dated passage older than seven days is marked stale by default. Adjust the threshold to the question when integrating the pipeline.

The FX tool uses ECB reference rates via Frankfurter v2. Results carry the date supplied by the publisher, original units, Decimal conversion, retrieval timestamp and source hash. A captured fixture gives 1.1214 USD per EUR for 14 May 2025. These are published reference rates. They do not establish an executable trade price. [Frankfurter documentation](https://frankfurter.dev/)
