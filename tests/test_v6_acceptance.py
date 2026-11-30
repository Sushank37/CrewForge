"""End-to-end V6 acceptance using a real local MCP server and scripted model calls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from openai.lib._pydantic import to_strict_json_schema

from crewforge.config import CrewForgeSettings
from crewforge.core.budget import BudgetManager
from crewforge.core.competitive import DecisionMemo, ModelAudit, Proposal
from crewforge.core.orchestrator import NetworkRunner
from crewforge.public_mcp_service import create_public_mcp_app
from crewforge.storage.database import Database
from crewforge.tools.discrete import matches_search_record
from tests.fake_provider import ChecklistFixtureProvider
from tests.fixtures.v6_stress import (
    CAPACITIES,
    CARRIERS,
    MEMO,
    oracle_common,
    oracle_dispatches,
    oracle_minima,
    proposal,
)
from tests.test_public_mcp_service import _free_port, _scripted_handler

ARCHIVE = Path(".crewforge/cf_final_stress_01/raw/network-internal-trace.json")
SOURCE_QUOTATIONS = [
    "Exactly 12 total lots and 5 critical lots must be assigned in each scenario.",
    "C: fixed $160; all lots $62 each.",
    "A single $50 joint rebate is earned if B carries at least 5 lots "
    "AND C carries at least 3 lots.",
    "Minimize the maximum of the two scenario-specific net costs;",
]
WRONG_MEMO = "Sign A+C+D: its cost is only $850 in both scenarios."


def persisted_input():
    row = json.loads(ARCHIVE.read_text())["task"]
    return {"prompt": row["prompt"], "reference_documents": json.loads(
        row["reference_documents_json"],
    )}


def model_defects(model):
    problems = []
    for scenario in model["scenarios"]:
        nodes = scenario["program"]["nodes"]
        limits = [nodes[i] for i in scenario["program"]["constraints"]]
        if len(limits) != 3 or not any(
            nodes[node["args"][1]]["value"] == "8" for node in limits
        ):
            problems.append("The shared terminal must cap A+B total lots at 8.")
        columns = {field["name"]: field["node"] for field in scenario["columns"]}
        c_invoice = nodes[columns["invoice_C"]]
        c_used_cost = nodes[c_invoice["args"][1]]
        if nodes[c_used_cost["args"][0]]["value"] != "160":
            problems.append("Carrier C's fixed fee is 160.")
        joint = nodes[columns["qualifies_BC"]]
        if nodes[joint["args"][0]]["op"] != "and":
            problems.append("The joint rebate needs both conditions.")
    queries = {q["name"]: q for q in model["queries"]}
    common = queries["Common_roster_original"]
    if {leg["scenario"] for leg in common["legs"]} != CAPACITIES.keys():
        problems.append("Common roster must cover both alternative scenarios.")
    if any(leg["objective"]["column"] != "net" for leg in common["legs"]):
        problems.append("Use worst-case net as the objective, with gross as a constraint.")
    if "Rebate_sweep" not in queries:
        problems.append("Include all 51 integer rebate settings.")
    return sorted(set(problems))


def scripted_provider(*, defect="terminal", fix=True, wrong_memo=False):
    proposals = 0
    reviews = 0
    memos = 0

    def handle(prompt, schema):
        nonlocal proposals, reviews, memos
        if schema not in {Proposal, DecisionMemo, ModelAudit}:
            return _scripted_handler(prompt, schema)
        supplied = json.JSONDecoder().raw_decode(prompt)[0]
        assert supplied["user_prompt"] == persisted_input()["prompt"]
        if schema is Proposal:
            proposals += 1
            if proposals <= 2 and defect:
                return proposal(defect)
            return proposal() if fix else proposal(defect)
        if schema is DecisionMemo:
            memos += 1
            assert "Independent optima:" in prompt
            if wrong_memo and (memos <= 2 or not fix):
                return {"text": WRONG_MEMO}
            return {"text": MEMO}
        reviews += 1
        inspected = json.loads(prompt.split("\n\n", 1)[1])
        findings = [
            model_defects(candidate["proposal"]["portfolio"]) for candidate in inspected
        ]
        eligible = [i for i, finding in enumerate(findings) if not finding]
        selected = next(
            (i for i in eligible if WRONG_MEMO not in inspected[i]["candidate_answer"]),
            eligible[0] if eligible else None,
        )
        if selected is not None and selected != 0 and reviews == 2:
            assert "shared optimum 906 (B+C+D)" in inspected[selected]["candidate_answer"]
        memo_ok = selected is not None and WRONG_MEMO not in inspected[selected]["candidate_answer"]
        faults = findings[0] if selected is None else (
            [] if memo_ok else ["Wrong recommendation and unsupported cost in memo."]
        )
        return {
            "selected_candidate": selected,
            "model_matches_sources": selected is not None,
            # Attempt a false completion if the memo is wrong. Engine must withhold it.
            "approved_requirements": list(range(6)) if selected is not None else [],
            "missing_requirements": [],
            "sources": [{"source": "user_prompt", "exact_text": q} for q in SOURCE_QUOTATIONS],
            "defects": faults if (fix or reviews == 1) else [],
            "rejected_candidates": [i for i, finding in enumerate(findings) if finding],
            "memo_approved": memo_ok,
        }

    return handle


def assert_certificate_matches_oracle(certificate):
    assert certificate["complete"]
    lookups = {r["name"]: r["points"] for r in certificate["queries"]}
    per_roster = lookups["Exact_roster_certificate"][0]["scenarios"]
    for scenario in CAPACITIES:
        rows = list(oracle_dispatches(scenario))
        assert certificate["tables"][scenario]["row_count"] == len(rows)
        assert {tuple(k) for k in certificate["tables"][scenario]["operational_keys"]} == {
            r[0] for r in rows
        }
        minima = oracle_minima(rows)
        assert {tuple(m["keys"]): int(m["objective"]) for m in per_roster[scenario]} == minima
        independent = lookups["Independent_optima"][0]["scenarios"][scenario]
        assert {tuple(m["keys"]) for m in independent} == {
            k for k, value in minima.items() if value == min(minima.values())
        }
        _assert_witnesses(independent, rows, cash=970, parameter=50)
    assert lookups["Reduced_cash_955"][0]["common_objective"] is None
    normal_rows = list(oracle_dispatches("Normal", common=True))
    disruption_rows = list(oracle_dispatches("Disruption", common=True))
    normal = oracle_minima(normal_rows)
    restoration = oracle_minima(disruption_rows, cash=None, target=-2)
    thresholds = {key: restoration[key] for key in normal.keys() & restoration.keys()}
    assert not any(value <= 955 for value in thresholds.values())
    restored = lookups["Restoration_threshold"][0]
    assert int(restored["common_objective"]) == min(thresholds.values())
    signed = lookups["Signed_roster_threshold"][0]
    signed_keys = tuple(lookups["Independent_optima"][0]["scenarios"]["Normal"][0]["keys"])
    assert int(signed["common_objective"]) == thresholds[signed_keys] == 958
    for key in restored["common_keys"]:
        for scenario, cash in [("Normal", 970), ("Disruption", min(thresholds.values()))]:
            minima = [m for m in restored["scenarios"][scenario] if m["keys"] == key]
            _assert_witnesses(minima, list(oracle_dispatches(scenario, common=True)),
                              cash=cash, parameter=50)
    score, keys = oracle_common()
    original = lookups["Common_roster_original"][0]
    assert int(original["common_objective"]) == score
    assert tuple(map(tuple, original["common_keys"])) == keys
    for scenario, rows in [("Normal", normal_rows), ("Disruption", disruption_rows)]:
        _assert_witnesses(original["scenarios"][scenario], rows, cash=970, parameter=50)
    sweep = lookups["Rebate_sweep"]
    assert [p["parameter"] for p in sweep] == list(range(51))
    for point in sweep:
        r = point["parameter"]
        rows = list(oracle_dispatches("Disruption", r, common=True))
        for leg in point["scenarios"]["Disruption"]:
            key = tuple(leg["keys"])
            oracle_min = oracle_minima(rows)[key]
            assert int(leg["objective"]) == oracle_min
            assert leg["tie_count"] == sum(
                row[0] == key and row[-1] == oracle_min and row[-2] <= 970 for row in rows
            )
        _assert_witnesses(point["scenarios"]["Disruption"], rows, cash=970, parameter=r)
        cost, rosters = oracle_common(r)
        assert (int(point["common_objective"]), tuple(map(tuple, point["common_keys"]))) == (
            cost, rosters,
        )


def _assert_witnesses(minima, rows, *, cash, parameter):
    by_assignment = {row[1]: row for row in rows}
    for minimum in minima:
        for witness in minimum["witnesses"]:
            x = tuple(witness["assignment"][f"x_{key}"] for key in CARRIERS)
            y = tuple(witness["assignment"][f"y_{key}"] for key in CARRIERS)
            key, _, critical, invoices, rebates, gross, net = by_assignment[x]
            assert key == tuple(minimum["keys"]) and y in critical and gross <= cash
            columns = witness["columns"]
            assert [int(columns[f"invoice_{k}"]) for k in CARRIERS] == list(invoices)
            assert int(columns["gross"]) == gross
            assert int(columns["gross_headroom"]) == 970 - gross
            assert int(columns["rebate_A"]) == rebates[0]
            assert int(columns["rebate_D"]) == rebates[2]
            assert net <= 925
            if "net_at_parameter" in columns:
                assert int(columns["net_at_parameter"]) == net
                assert int(columns["qualifies_BC"]) * parameter == rebates[1]
            else:
                assert int(columns["rebate_BC"]) == rebates[1]
                assert int(columns["net"]) == net
                assert int(columns["net_headroom"]) == 925 - net


def local_app(folder, handler, *, delay=0.0):
    return create_public_mcp_app(
        settings=CrewForgeSettings(
            _env_file=None, provider="openai", model="v6-offline-script",
            enable_v6_competitive_reasoning=True, max_model_calls_per_run=16, max_retries=0,
            allow_paid_runs=False, max_cost_per_run_usd=0, max_cumulative_cost_usd=0,
        ),
        db_path=folder / "public.sqlite", budget_db_path=folder / "budget.sqlite",
        provider_factory=lambda _: ChecklistFixtureProvider(
            handler=handler, model_name="v6-offline-script", max_retries=0, delay_seconds=delay,
        ),
        max_concurrent_jobs=2,
    )


def export_acceptance(folder, inputs, status, result, public_trace, trace, certificate):
    folder.mkdir(mode=0o700, exist_ok=True, parents=True)
    fingerprint = hashlib.sha256(json.dumps(
        inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()
    (folder / "exact-final-answer.md").write_text(result["answer"])
    exports = {
        "certificate": certificate,
        "public-mcp-result": result,
        "public-mcp-status": status,
        "public-mcp-trace": public_trace,
        "full-internal-trace": trace.model_dump(mode="json"),
        "acceptance": {
            "archived_input_sha256": fingerprint,
            "requirements": result["verification"]["requirement_statuses"],
            "provider": "scripted",
            "cost_usd": 0,
        },
    }
    for name, value in exports.items():
        (folder / f"{name}.json").write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="private known-case archive unavailable")
async def test_known_case_all_mcp_tools_and_complete_release(tmp_path):
    inputs = persisted_input()
    app = local_app(tmp_path, scripted_provider(), delay=0.035)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    serving = asyncio.create_task(server.serve())
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.02)
        assert server.started
        async with (
            httpx.AsyncClient(timeout=20) as client,
            streamable_http_client(f"http://127.0.0.1:{port}/mcp", http_client=client) as (
                read, write, _,
            ),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            assert {t.name for t in (await session.list_tools()).tools} == {
                "run_task", "run_single_agent", "get_task_status", "get_task_result",
                "get_task_trace", "cancel_task",
            }

            async def call(name, payload):
                reply = await session.call_tool(name, payload)
                assert not reply.isError, reply.content
                return json.loads(reply.content[0].text)

            async def wait(task_id):
                for _ in range(240):
                    state = await call("get_task_status", {"task_id": task_id})
                    if state["status"] in {"completed", "partial", "failed", "cancelled"}:
                        return state
                    await asyncio.sleep(0.05)
                pytest.fail("Local scripted MCP job did not finish")

            submitted = await call("run_task", inputs | {"idempotency_key": "known-case-v6"})
            task_id = submitted["task_id"]
            assert submitted["status"] == "queued"
            duplicate = await call("run_task", inputs | {"idempotency_key": "known-case-v6"})
            assert duplicate["task_id"] == task_id
            status = await wait(task_id)
            assert status["status"] == "completed", status
            result = await call("get_task_result", {"task_id": task_id})
            public_trace = await call("get_task_trace", {"task_id": task_id})
            assert result["verification"]["honesty_gate_passed"]
            assert result["verification"]["answer_complete"]
            assert [r["status"] for r in result["verification"]["requirement_statuses"]] == [
                "answered",
            ] * 6
            assert MEMO in result["answer"] and result["sources"]
            trace_db = Database(tmp_path / "public.sqlite")
            try:
                trace = await trace_db.get_run_trace(task_id)
                assert trace.prompt == inputs["prompt"]
                [record] = trace.tool_executions
                certificate = record.provenance_details["certificate"]["portfolio_result"]
                assert_certificate_matches_oracle(certificate)
                [claim] = trace.claims
                assert matches_search_record(record, claim)
                assert not matches_search_record(record, claim.model_copy(update={
                    "statement": claim.statement.replace("Sign **B+C+D**", "Sign **A+C+D**"),
                }))
                assert trace.result.answer == result["answer"]
                [verdict] = trace.review_verdicts
                assert verdict.reviewer_id != record.actor
                assert len(verdict.covered_deliverable_refs) == 6
                assert trace.result.usage.estimated_cost_usd == 0
                assert trace.result.usage.model_calls == 8
                assert public_trace["tool_executions"][0]["tool_name"] == "bounded_discrete"
                assert public_trace["honesty_gate"]["answer_complete"]
                assert any(e.event_type == "v6_model_review" and e.payload["rejected_candidates"]
                           for e in trace.events)
                destination = os.environ.get("CF_V6_ACCEPTANCE_EXPORT")
                if destination:
                    export_acceptance(
                        Path(destination), inputs, status, result, public_trace, trace, certificate,
                    )
            finally:
                await trace_db.close()

            tool_matched = await call("run_single_agent", inputs)
            assert (await wait(tool_matched["task_id"]))["status"] == "completed"
            comparison = await call("get_task_result", {"task_id": tool_matched["task_id"]})
            assert comparison["verification"]["answer_complete"]
            assert not comparison["verification"]["independent_verification_performed"]
            assert "shared optimum 906 (B+C+D)" in comparison["answer"]
            assert comparison["usage"]["model_calls"] == 3

            ordinary = {"prompt": "Verify the reference metric. The budget ceiling is 420 USD."}
            single = await call("run_single_agent", ordinary)
            assert (await wait(single["task_id"]))["status"] == "completed"
            single_result = await call("get_task_result", {"task_id": single["task_id"]})
            assert "420 USD" in single_result["answer"]
            ordinary_network = await call("run_task", ordinary)
            assert (await wait(ordinary_network["task_id"]))["status"] in {"completed", "partial"}
            ordinary_result = await call("get_task_result", {
                "task_id": ordinary_network["task_id"],
            })
            assert "420 USD" in ordinary_result["answer"]
            pending = await call("run_task", {"prompt": ordinary["prompt"] + " Cancel example."})
            cancelled = await call("cancel_task", {"task_id": pending["task_id"]})
            assert cancelled["cancelled"]
            assert (await wait(pending["task_id"]))["status"] == "cancelled"
    finally:
        server.should_exit = True
        await serving


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="private known-case archive unavailable")
@pytest.mark.parametrize("defect", ["fee", "rebate", "scenario", "objective", "omission"])
async def test_incorrect_models_are_rejected_and_repaired(tmp_path, defect):
    result, trace = await run_network(tmp_path, defect=defect)
    assert result.verification.answer_complete
    assert MEMO in result.answer
    reviews = [e.payload for e in trace.events if e.event_type == "v6_model_review"]
    assert len(reviews) == 2
    assert reviews[0]["rejected_candidates"] == [0, 1]
    assert reviews[1]["selected_candidate"] == 2
    candidates = [e.payload for e in trace.events if e.event_type == "v6_candidate_snapshot"]
    assert all(c["portfolio_certificate"]["complete"] for c in candidates)
    assert result.usage.model_calls == 8


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="private known-case archive unavailable")
@pytest.mark.parametrize("fix", [False, True])
async def test_incorrect_memo_cannot_replace_valid_certificate(tmp_path, fix):
    result, trace = await run_network(tmp_path, defect=None, fix=fix, wrong_memo=True)
    assert WRONG_MEMO not in result.answer
    assert "shared optimum 906 (B+C+D)" in result.answer
    assert result.verification.answer_complete is fix
    assert (MEMO in result.answer) is fix
    [record] = trace.tool_executions
    assert record.provenance_details["certificate"]["memo"] == (MEMO if fix else "")


async def run_network(tmp_path, **script):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "v6.sqlite", enable_v6_competitive_reasoning=True,
        max_model_calls_per_run=16, max_retries=0, allow_paid_runs=False,
    )
    db = Database(settings.db_path)
    await db.initialize()
    try:
        result = await NetworkRunner(
            provider=ChecklistFixtureProvider(handler=scripted_provider(**script), max_retries=0),
            budget_manager=BudgetManager(db, settings), database=db, settings=settings,
        ).run(persisted_input()["prompt"])
        return result, await db.get_run_trace(result.run_id)
    finally:
        await db.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="crewforge-v6-preview-") as scratch:
        uvicorn.run(local_app(Path(scratch), scripted_provider()), host="127.0.0.1", port=8766)


def test_openai_response_contract_uses_closed_objects():
    def walk(schema):
        if isinstance(schema, dict):
            if schema.get("type") == "object":
                assert schema.get("additionalProperties") is False
                assert "patternProperties" not in schema
                assert set(schema["required"]) == set(schema["properties"])
            for child in schema.values():
                walk(child)
        elif isinstance(schema, list):
            for child in schema:
                walk(child)

    for model in (Proposal, DecisionMemo, ModelAudit):
        walk(to_strict_json_schema(model))
