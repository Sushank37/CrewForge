"""Deterministic collaboration tests using provider fixtures and real persistence."""

from __future__ import annotations

import asyncio
import itertools
import json
import re
from pathlib import Path

import pytest

from crewforge.config import CrewForgeSettings
from crewforge.core.baseline import BaselineRunner
from crewforge.core.budget import BudgetManager
from crewforge.core.collaborative import (
    ConstructionPlan,
    Economics,
    Foundation,
    Operations,
    Queries,
    QueryIntent,
    SweepRange,
    canonical_bindings,
)
from crewforge.core.competitive import DecisionMemo, ModelAudit
from crewforge.core.orchestrator import NetworkRunner
from crewforge.providers.base import ProviderError
from crewforge.schemas import TaskStatus
from crewforge.storage.database import Database
from crewforge.tools.discrete import DiscreteProgram, Domain, enumerate_discrete
from crewforge.tools.model_construction import Compiler, Formula
from tests.fake_provider import FakeProvider
from tests.fixtures.v6_stress import MEMO, REQUIREMENTS
from tests.test_v6_acceptance import (
    SOURCE_QUOTATIONS,
    assert_certificate_matches_oracle,
    persisted_input,
)
from tests.test_v61_construction import named_stress

PROMPT = "Minimize integer units. At least 4 units are required. Each unit costs 3 credits."


def foundation():
    return {
        "requirements": ["Find the minimum cost and witness"],
        "domains": [{"name": "units", "lower": 0, "upper": 9}],
        "parameters": [
            {"name": "minimum", "value": "4", "source": "user_prompt",
             "quote": "At least 4 units are required."},
            {"name": "rate", "value": "3", "source": "user_prompt",
             "quote": "Each unit costs 3 credits."},
        ],
        "scenarios": [],
        "operations_role": "Demand constraints",
        "economics_role": "Cost analyst",
        "query_role": None,
    }


OPS = {"formulas": [], "constraints": ["le(minimum,units)"], "keys": [],
       "sums": [], "bounds": [], "project_suffix": 0}
ECON = {"formulas": [], "columns": [], "objective": "mul(rate,units)", "direction": "min"}


def approval(*, quote="At least 4 units are required.", count=1):
    return {
        "selected_candidate": 0, "model_matches_sources": True,
        "approved_requirements": list(range(count)),
        "certificate_requirements": list(range(count)), "missing_requirements": [],
        "sources": [{"source": "user_prompt", "exact_text": quote}],
        "defects": [], "memo_approved": False,
    }


async def drive(tmp_path, handler, *, prompt=PROMPT, baseline=False, overlap=False, v7=False,
                compact=False):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "collaboration.sqlite", max_concurrency=2,
        enable_v62_collaboration=not v7, enable_v7_collaboration=v7,
        enable_compact_construction=compact, allow_paid_runs=False, max_retries=0,
    )
    db = Database(settings.db_path)
    await db.initialize()
    active = peak = 0

    class TrackingProvider(FakeProvider):
        async def generate_structured(self, prompt, response_model, **kwargs):
            nonlocal active, peak
            if response_model in (Operations, Economics):
                active += 1
                peak = max(active, peak)
                trace = await db.get_run_trace("test_v62")
                assert trace.plan and len(trace.plan.agents) >= 1
                assert any(e.event_type == "plan_created" for e in trace.events)
                if overlap:
                    await asyncio.sleep(.03)
                try:
                    return await super().generate_structured(prompt, response_model, **kwargs)
                finally:
                    active -= 1
            return await super().generate_structured(prompt, response_model, **kwargs)

    runner = (BaselineRunner if baseline else NetworkRunner)(
        provider=TrackingProvider(handler=handler, max_retries=0),
        database=db, budget_manager=BudgetManager(db, settings), settings=settings,
    )
    try:
        result = await runner.run(prompt, run_id="test_v62")
        return result, await db.get_run_trace(result.run_id), peak
    finally:
        await db.close()


@pytest.mark.parametrize("baseline", [False, True])
async def test_specialists_share_validated_artifacts_through_real_dag(tmp_path, baseline):
    def handler(prompt, schema):
        if schema is ModelAudit:
            assert "proven optimum 12" in prompt
            return approval()
        workspace = json.loads(prompt).get("workspace", {}) if schema is not Foundation else {}
        if schema is Operations or (schema is Economics and not baseline):
            assert workspace["dependencies"] == []
        elif schema is Economics:
            assert len(workspace["dependencies"]) == 1
        return {Foundation: foundation(), Operations: OPS, Economics: ECON}[schema]

    result, trace, peak = await drive(tmp_path, handler, baseline=baseline, overlap=True)
    assert result.verification.answer_complete and "units=4" in result.answer
    assert peak == (1 if baseline else 2)
    assert len(trace.plan.agents) == (1 if baseline else 3)
    artifacts = [e.payload for e in trace.events if e.event_type == "artifact_published"]
    assembled = next(item for item in artifacts if item["artifact_id"].endswith(":assembly"))
    assert len(assembled["dependencies"]) == 2
    assert not trace.messages if baseline else trace.messages
    assert len(trace.review_verdicts) == (0 if baseline else 1)
    if not baseline:
        assert any(e.event_type == "messages_consumed" for e in trace.events)
        assert trace.honesty_gate.release_mode == "full"


@pytest.mark.parametrize("v7", [False, True])
async def test_auditor_counterexample_revises_one_artifact(tmp_path, v7):
    seen = 0

    def handler(prompt, schema):
        nonlocal seen
        if schema is Operations:
            seen += 1
            if seen == 1:
                return OPS | {"constraints": []}
            assert "0 units violates" in prompt
            return OPS
        if schema is ModelAudit:
            if "proven optimum 0" in prompt:
                return approval() | {
                    "selected_candidate": None, "model_matches_sources": False,
                    "approved_requirements": [], "certificate_requirements": [],
                    "artifact_defects": [{
                        "target": "operations", "issue": "Missing minimum workload.",
                        "counterexample": "0 units violates the stated minimum.",
                    }],
                }
            assert "proven optimum 12" in prompt
            return approval()
        return {Foundation: foundation(), Economics: ECON}[schema]

    result, trace, _ = await drive(tmp_path, handler, v7=v7)
    assert result.verification.answer_complete and result.usage.model_calls == 6
    assert "units=4" in result.answer and "units=0" not in result.answer
    revised = [e.payload for e in trace.events if e.event_type == "artifact_revised"]
    assert {v["artifact_id"].split(":")[-1] for v in revised} == {"operations", "assembly"}
    assert any(m.message_type == "warning" for m in trace.messages)
    assert all(v["version"] == 2 for v in revised)
    reviewed = [e.payload["artifacts"] for e in trace.events
                if e.payload.get("mechanism") == "independent_audit"]
    assert [
        {entry["id"].split(":")[-1]: entry["version"] for entry in refs} for refs in reviewed
    ] == [
        {"assembly": 1, "operations": 1, "economics": 1},
        {"assembly": 2, "operations": 2, "economics": 1},
    ]


async def test_failed_specialist_preserves_independent_valid_work(tmp_path):
    error = ProviderError("Offline test failure", code="test_failure",
                          provider="fake", model="fake-model-v1")

    def handler(_, schema):
        return {Foundation: foundation(), Operations: OPS, Economics: error}[schema]

    result, trace, _ = await drive(tmp_path, handler, overlap=True)
    statuses = {t.task_ref: t.status for t in trace.tasks}
    assert statuses == {"operations": TaskStatus.COMPLETED, "economics": TaskStatus.FAILED,
                        "assembly": TaskStatus.BLOCKED, "verification": TaskStatus.BLOCKED}
    assert any(e.payload.get("artifact_id", "").endswith(":operations") for e in trace.events)
    assert trace.honesty_gate.release_mode == "blocked"
    assert not result.verification.content_released_safely


def test_propagation_matches_exhaustive_and_exceeds_cartesian_gate():
    domains = [Domain(name=n, lower=0, upper=499) for n in ("x", "y", "z")]
    p = Compiler(domains, {}, []).program(
        domains, ["eq(add(x,add(y,z)),6)", "le(x,y)"], "sub(z,x)", "max",
    )
    expected = max(z-x for x,y,z in itertools.product(range(7), repeat=3)
                   if x+y+z == 6 and x <= y)
    result = enumerate_discrete(p)
    point = result.points[0]
    assert result.states_per_point == 125_000_000
    assert point.pruned + point.examined == result.states_per_point
    assert point.status == "proven_optimal" and point.objective == str(expected)
    assert point.witnesses == [{"x": 0, "y": 0, "z": 6}]


ARCHIVE = Path(".crewforge/v61_real_acceptance_01/incremental-construction.json")


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="private V6.1 archive unavailable")
def test_replays_observed_v61_binding_query_and_indicator_failures():
    events = json.loads(ARCHIVE.read_text())["drafts_and_diagnostics"]
    invalid = [event["payload"] for event in events
               if event["event_type"] == "v61_construction_invalid"]
    archived = next(e["payload"]["brief"] for e in events if e["event_type"] == "v61_brief_invalid")
    source = persisted_input()["prompt"]
    plan = foundation() | {"parameters": archived["parameters"]}
    normalized, issues = canonical_bindings(
        Foundation.model_validate(plan), {"user_prompt": source},
    )
    assert len(normalized.parameters) > 0
    assert len(issues) + len(normalized.parameters) == len(archived["parameters"])
    assert all(p.source == "user_prompt" for p in normalized.parameters)
    original = archived["parameters"][:-1]
    _, issues_without_forgery = canonical_bindings(Foundation.model_validate(plan | {
        "parameters": original,
    }), {"user_prompt": source})
    _, issues_with_forgery = canonical_bindings(Foundation.model_validate(plan | {
        "parameters": [*original, {
            "name": "fake_value", "value": "9999", "source": "user_prompt",
            "quote": "Exactly 12 total lots and 5 critical lots must be assigned in each scenario.",
        }],
    }), {"user_prompt": source})
    assert len(issues_with_forgery) == len(issues_without_forgery) + 1
    assert canonical_bindings(Foundation.model_validate(plan | {"parameters": [
        {**archived["parameters"][0], "source": "Document 2 — Invoice schedule"},
    ]}), {"user_prompt": source})[1]

    first, second = [e["draft"]["portfolio"] for e in invalid]
    bad = next(q for q in first["queries"] if q["mode"] == "common" and q["show"] == "all_keys")
    intent = QueryIntent.model_validate({
        **{k: v for k, v in bad.items() if k not in {"mode", "show", "sweep"}},
        "operation": "common_minimax", "sweep_range": None, "sweep_values": [],
    })
    assert intent.compile().show == "optimal_keys"
    sensitivity = next(q for q in first["queries"] if q["sweep"])
    assert sensitivity["sweep"] == [0, 50]  # endpoints alone never imply a sweep
    assert SweepRange(first=0, last=50, step=1).expand() == list(range(51))
    assert intent.model_copy(update={"sweep_values": [0, 50]}).compile().sweep == [0, 50]

    domains = [Domain.model_validate(d) for d in second["domains"]]
    formulas = [Formula.model_validate(f) for f in second["formulas"]]
    with pytest.raises(ValueError, match="Numeric operands required"):
        Compiler(domains, {}, formulas).program(domains, second["constraints"], "0", "min")
    corrected = [f.model_copy(update={"expression": re.sub(
        r"\bused_[A-Z]\b", lambda m: f"indicator({m[0]})", f.expression,
    )}) if f.name == "roster_count" else f for f in formulas]
    p = Compiler(domains, {}, corrected).program(domains, second["constraints"], "0", "min")
    assert isinstance(p, DiscreteProgram)


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="private stress input unavailable")
@pytest.mark.parametrize(("v7", "compact"), [(False, False), (True, False), (True, True)])
async def test_typed_specialists_assemble_stress_certificate_and_all_rebates(tmp_path, v7, compact):
    # The scripted inputs are structured models. The oracle is invoked only after the run.
    base = named_stress()["portfolio"]
    names = {f["name"]: f["expression"] for f in base["formulas"]}
    needed = set()

    def add_dependencies(text):
        for symbol in re.findall(r"\bterm_\d+\b", text):
            if symbol not in needed:
                needed.add(symbol)
                add_dependencies(names[symbol])

    for text in base["constraints"] + [k["expression"] for k in base["keys"]]:
        add_dependencies(text)
    operational = {key: base[key] for key in ("constraints", "keys", "sums", "bounds",
                                              "project_suffix")}
    operational["formulas"] = [f for f in base["formulas"] if f["name"] in needed]

    def rename(text):
        return re.sub(r"\bterm_", "cost_", text)

    needed.clear()
    for column in base["columns"]:
        add_dependencies(column["expression"])
    economics = {
        "formulas": [Formula(name=rename(f["name"]), expression=rename(f["expression"]))
                     .model_dump() for f in base["formulas"] if f["name"] in needed],
        "columns": [c | {"expression": rename(c["expression"])} for c in base["columns"]],
        "objective": "0", "direction": "min",
    }
    frame = foundation() | {
        "requirements": REQUIREMENTS, "domains": base["domains"], "scenarios": base["scenarios"],
        "query_role": "Scenario and sensitivity analyst",
        "parameters": [{
            "name": "fee_c", "value": "160", "source": "user_prompt", "quote": SOURCE_QUOTATIONS[1],
        }],
    }
    queries = {"queries": [{
        **{k:v for k,v in q.items() if k not in {"sweep", "mode", "show"}},
        "operation": (
            "common_minimax" if q["mode"] == "common"
            else "per_key_certificate" if q["show"] == "all_keys" else "separate_optimum"
        ),
        "sweep_range": {"first": 0, "last": 50, "step": 1} if q["sweep"] else None,
        "sweep_values": [],
    } for q in base["queries"]]}

    def handler(prompt, schema):
        if schema is Queries:
            context = json.loads(prompt)["workspace"]
            assert len(context["dependencies"]) == 2 and context["inbox"]
        return {
            ConstructionPlan: {"formulation": "scenario_or_sweep", **{
                k: frame[k]
                for k in ("domains", "requirements", "operations_role", "economics_role")
            }},
            Foundation: frame, Operations: operational, Economics: economics, Queries: queries,
            DecisionMemo: {"text": MEMO},
            ModelAudit: approval(quote=SOURCE_QUOTATIONS[1], count=6) | {"memo_approved": True},
        }[schema]

    saved = persisted_input()
    assert not saved["reference_documents"]
    result, trace, _ = await drive(
        tmp_path, handler, prompt=saved["prompt"], v7=v7, compact=compact,
    )
    assert result.verification.answer_complete
    assert_certificate_matches_oracle(
        trace.tool_executions[0].provenance_details["certificate"]["portfolio_result"],
    )


async def test_regular_document_reconciliation_and_logical_dependency(tmp_path):
    from crewforge.core.retrieval import ReferenceDocument
    from crewforge.schemas import (
        PlannerOutput,
        ReviewerBatchOutput,
        SpecialistOutput,
        SynthesisOutput,
    )
    from tests.test_requirement_recovery import approved, one_task_plan

    policy = "Only blue-catalog items qualify for standard dispatch."
    evidence = "The current Pine record is classified as amber."
    conclusion = "Pine does not qualify for standard dispatch under the current catalog rule."
    seen = {}
    plan = one_task_plan(["Determine Pine's dispatch eligibility"], [
        ("req_1", "Apply the catalog rule to Pine", "explanation"),
    ])
    plan["agents"].append({
        "agent_ref": "a2", "role": "Policy analyst", "instructions": "Apply the dispatch rule.",
    })
    plan["tasks"].append(dict(
        plan["tasks"][0], task_ref="t2", assigned_agent_ref="a2", depends_on=["t1"],
    ))
    plan["deliverables"][0]["task_ref"] = "t2"

    def handler(prompt, schema):
        if schema is PlannerOutput:
            return plan
        if schema is SpecialistOutput and "Assigned task (t1)" in prompt:
            return {
                "findings": evidence,
                "evidence_proposals": [{"source_type": "external_retrieved",
                                        "source_ref": "doc_2", "excerpt": evidence}],
                "claims": [{"statement": evidence, "category": "external_factual_assertion",
                            "evidence_indices": [0]}],
                "outgoing_messages": [{"recipient": "a2", "message_type": "finding",
                                      "content": evidence, "related_claim_indices": [0]}],
            }
        if schema is SpecialistOutput:
            assert evidence in prompt
            cid = re.search(r"clm_[a-z0-9]+", prompt).group()
            return {
                "findings": conclusion,
                "evidence_proposals": [{"source_type": "external_retrieved",
                                        "source_ref": "doc_1", "excerpt": policy}],
                "claims": [{"statement": conclusion, "category": "logical_inference",
                            "evidence_indices": [0], "premise_claim_ids": [f"{cid}@v1"],
                            "requirement_refs": ["deliv_1"]}],
            }
        if schema is ReviewerBatchOutput:
            return approved(prompt, {
                evidence: ([], "The record explicitly states the amber class."),
                conclusion: (["deliv_1"], "Amber fails the cited blue-only rule."),
            }, seen)
        if schema is SynthesisOutput:
            cid, version = seen[conclusion]
            return {"accepted_segments": [{
                "segment_type": "accepted_claim", "text": conclusion,
                "claim_refs": [{"claim_id": cid, "claim_version": version}],
                "requirement_ref": "req_1",
            }]}
        raise AssertionError(schema)

    settings = CrewForgeSettings(
        _env_file=None, enable_v62_collaboration=True, enable_peer_messaging=True,
        allow_paid_runs=False, max_retries=0,
    )
    db = Database(tmp_path / "documents.db")
    await db.initialize()
    try:
        result = await NetworkRunner(
            provider=FakeProvider(handler=handler, max_retries=0),
            database=db, budget_manager=BudgetManager(db, settings), settings=settings,
        ).run("Does Pine qualify for standard dispatch? Apply the policy to the current record.",
              reference_documents=[
                  ReferenceDocument(doc_id="doc_1", source_ref="doc_1", title="Policy",
                                    content=policy),
                  ReferenceDocument(doc_id="doc_2", source_ref="doc_2", title="Record",
                                    content=evidence),
              ])
        trace = await db.get_run_trace(result.run_id)
        assert result.verification.answer_complete, result.answer
        assert conclusion in result.answer
        assert any(e.event_type == "messages_consumed" for e in trace.events)
    finally:
        await db.close()


async def test_only_invalid_fragment_is_retried(tmp_path):
    count = 0

    def handler(prompt, schema):
        nonlocal count
        if schema is Economics:
            count += 1
            if count == 1:
                return ECON | {"objective": "add(le(1,units),2)"}
            assert "Numeric operands required" in prompt
            return ECON
        return {Foundation: foundation(), Operations: OPS, ModelAudit: approval()}[schema]

    result, trace, _ = await drive(tmp_path, handler)
    assert result.verification.answer_complete and count == 2
    versions = [
        (e.payload["version"], e.payload["status"]) for e in trace.events
        if e.event_type in {"artifact_published", "artifact_revised"}
        and e.payload["artifact_id"].endswith(":economics")
    ]
    assert versions == [(1, "invalid"), (2, "valid")]


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="private V6.1 archive unavailable")
def test_archived_oversized_searches_prune_without_asserting_cost_optimality():
    recorded = json.loads(ARCHIVE.with_name("initial-solvers.json").read_text())["typed_responses"]
    proposal = recorded[0]["payload"]["proposal"]
    assert recorded[1]["payload"]["proposal"]["programs"] == []
    assert proposal["unresolved"]
    for raw in proposal["programs"]:
        program = DiscreteProgram.model_validate(raw)
        cert = enumerate_discrete(program)
        [point] = cert.points
        assert cert.states_per_point == 37_015_056
        assert point.examined == 2520 and point.pruned == 37_012_536
        assert point.status == "proven_optimal"
        # The encoded constant objective can prove feasibility, never a cost optimum.
        assert program.nodes[program.objective].op == "number"


async def test_regular_invoice_uses_versioned_numeric_handoff(tmp_path):
    from crewforge.schemas import PlannerOutput, ReviewerBatchOutput, SpecialistOutput
    from tests.test_requirement_recovery import approved, calculation, one_task_plan

    base = "The service fee is $17."
    invoice = "The invoice total is $23."
    prompt = base + " Handling costs $6. Calculate the invoice total."
    plan = one_task_plan(["Calculate invoice total"], [("req_1", "Sum the fees", "calculation")])
    plan["agents"].append({"agent_ref": "a2", "role": "Calculator",
                           "instructions": "Compute the invoice from supported fees."})
    plan["tasks"].append(dict(plan["tasks"][0], task_ref="t2",
                              assigned_agent_ref="a2", depends_on=["t1"]))
    plan["deliverables"][0]["task_ref"] = "t2"
    seen = {}

    def handler(text, schema):
        if schema is PlannerOutput:
            return plan
        if schema is SpecialistOutput and "Assigned task (t1)" in text:
            return {
                "findings": base,
                "evidence_proposals": [{"source_type": "user_prompt", "source_ref": "up_1",
                                        "excerpt": base}],
                "claims": [{"statement": base, "category": "given_fact", "evidence_indices": [0]}],
            }
        if schema is SpecialistOutput:
            assert base in text
            claim_id = re.search(r"clm_[a-z0-9]+", text).group()
            return {"findings": invoice, "claims": [
                calculation(invoice, "deliv_1", "fee + handling", 23,
                            ("fee", 17, f"{claim_id}@v1"), ("handling", 6, "up_2")),
            ]}
        if schema is ReviewerBatchOutput:
            return approved(text, {base: ([], "Explicit initial fee"),
                                   invoice: (["deliv_1"], "Exact source-bound addition")}, seen)
        raise AssertionError(schema)

    result, trace, _ = await drive(tmp_path, handler, prompt=prompt)
    assert result.verification.answer_complete, result.answer
    assert invoice in result.answer
    [initial, current] = trace.tool_executions
    assert not initial.inputs_grounded
    assert current.computed_result == "23" and current.inputs_grounded
    latest = max((c for c in trace.claims if c.statement == invoice), key=lambda c: c.version)
    assert latest.tool_execution_ids == [current.tool_execution_id]
    assert latest.premise_refs


@pytest.mark.parametrize("v7", [False, True])
async def test_public_mcp_shows_live_roster_waiting_and_handoffs(tmp_path, v7):
    import httpx
    import uvicorn
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    from crewforge.public_mcp_service import create_public_mcp_app
    from tests.test_public_mcp_service import _free_port

    def handler(_, schema):
        return {Foundation: foundation(), Operations: OPS, Economics: ECON,
                ModelAudit: approval()}[schema]

    app = create_public_mcp_app(
        settings=CrewForgeSettings(
            _env_file=None, enable_v62_collaboration=not v7, enable_v7_collaboration=v7,
            allow_paid_runs=False, max_retries=0, max_concurrency=2,
        ),
        db_path=tmp_path / "public.sqlite", budget_db_path=tmp_path / "authority.sqlite",
        provider_factory=lambda _: FakeProvider(handler=handler, delay_seconds=.2, max_retries=0),
        max_concurrent_jobs=1,
    )
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    serving = asyncio.create_task(server.serve())
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(.02)
        assert server.started
        async with (
            httpx.AsyncClient(timeout=10) as http,
            streamable_http_client(f"http://127.0.0.1:{port}/mcp", http_client=http)
            as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()

            async def call(tool, args):
                response = await session.call_tool(tool, args)
                assert not response.isError, response
                return json.loads(response.content[0].text)

            job = await call("run_task", {"prompt": PROMPT})
            key = {"task_id": job["task_id"]}
            live = False
            updates = None
            for _ in range(100):
                updates = await call("get_task_trace", key)
                if len(updates["agents"]) == 3 and updates["status"] == "running":
                    statuses = {item["task_ref"]: item["status"] for item in updates["assignments"]}
                    if (statuses["operations"] == "running"
                            and statuses["verification"] == "pending"):
                        live = True
                if updates["status"] in {"completed", "partial", "failed"}:
                    break
                await asyncio.sleep(.02)
            assert live and updates["status"] == "completed"
            assert any(m["message_type"] == "finding" for m in updates["messages"])
            assert {e["event_type"] for e in updates["events"]} >= {
                "plan_created", "artifact_published", "dependency_waiting", "tool_executed",
                "review_started", "review_completed", "messages_consumed",
            }
            result = await call("get_task_result", key)
            assert result["verification"]["answer_complete"]
    finally:
        server.should_exit = True
        await serving
