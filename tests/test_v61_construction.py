"""Recovery exercises the real runner and exact compilers without provider egress."""

import asyncio
import json
from pathlib import Path

import pytest
from openai.lib._pydantic import to_strict_json_schema

from crewforge.config import CrewForgeSettings
from crewforge.core.budget import BudgetManager
from crewforge.core.competitive import DecisionMemo, ModelAudit, Proposal
from crewforge.core.orchestrator import NetworkRunner
from crewforge.storage.database import Database
from crewforge.tools.discrete import enumerate_discrete
from crewforge.tools.model_construction import (
    ConstructionDraft,
    ModelBrief,
    bind_parameters,
    compile_construction,
)
from crewforge.tools.portfolio import enumerate_portfolio
from tests.fake_provider import FakeProvider
from tests.fixtures.v6_stress import MEMO, REQUIREMENTS
from tests.fixtures.v6_stress import proposal as original_stress_model
from tests.test_v6_acceptance import (
    SOURCE_QUOTATIONS,
    assert_certificate_matches_oracle,
    persisted_input,
)
from tests.test_v6_competitive import PROMPT, audit, proposal

ARCHIVE = Path(".crewforge/v6_real_acceptance_01/models-candidates-certificates.json")
EMPTY = {"requirements": ["Minimum shared allocation"], "programs": [], "unresolved": [
    "No search has run. Build the constraints before giving an optimum.",
], "portfolio": None}


def brief():
    return {
        "requirements": EMPTY["requirements"],
        "parameters": [{
            "name": "minimum", "value": "3", "source": "user_prompt",
            "quote": "At least 3 units are required.",
        }],
        "model_notes": ["The minimum applies to the common assignment."],
    }


def draft(*, bad=False, limited=False):
    return {"programs": [{
        "domains": [{"name": "units", "lower": 0, "upper": 5}] + [
            {"name": name, "lower": 0, "upper": 499} for name in ("free_a", "free_b")
        ] * limited,
        "formulas": [{"name": "valid_load", "expression":
                      "le(absent,units)" if bad else "le(minimum,units)"}],
        "constraints": ["valid_load"], "objective": "units", "direction": "min",
    }], "portfolio": None, "unresolved": []}


async def run(tmp_path, responses, *, prompt=PROMPT, calls=16, deadline=480,
              paid=False, cap=.05):
    queue = iter(responses)

    def script(_prompt, schema):
        contract, data = next(queue)
        assert schema is contract
        return data

    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "trace.sqlite", allow_paid_runs=paid,
        max_cost_per_run_usd=cap, pricing_json={
            "fake-model-v1": {"input_per_1m": 0.1, "output_per_1m": 0.5},
        },
        enable_v6_competitive_reasoning=True, max_retries=0, max_model_calls_per_run=calls,
        run_deadline_seconds=deadline,
    )
    db = Database(settings.db_path)
    await db.initialize()
    try:
        provider = FakeProvider(handler=script, max_retries=0, is_paid_provider=paid)
        result = await NetworkRunner(
            provider=provider, database=db, budget_manager=BudgetManager(db, settings),
            settings=settings,
        ).run(prompt)
        trace = await db.get_run_trace(result.run_id)
        return result, trace, provider.calls
    finally:
        await db.close()


@pytest.mark.parametrize("wrong_first_draft", [False, True])
async def test_empty_initial_proposals_recover_and_compile(tmp_path, wrong_first_draft):
    replies = [(Proposal, EMPTY), (Proposal, EMPTY), (ModelBrief, brief())]
    if wrong_first_draft:
        replies.append((ConstructionDraft, draft(bad=True)))
    replies.extend([(ConstructionDraft, draft()), (ModelAudit, audit(2))])
    result, trace, calls = await run(tmp_path, replies)
    assert result.verification.answer_complete
    assert "units=3" in result.answer
    assert result.usage.model_calls == 5 + wrong_first_draft
    assert calls[0]["prompt"] == calls[1]["prompt"]
    assert bool([e for e in trace.events if e.event_type == "v61_construction_invalid"]) is (
        wrong_first_draft
    )
    if wrong_first_draft:
        assert "Unknown or forward expression reference absent" in calls[-2]["prompt"]
    states = [e.payload["state"] for e in trace.events if e.event_type == "v6_candidate_snapshot"]
    assert states == ["empty", "empty", "executable"]


async def test_two_empty_drafts_stop_without_review_or_release(tmp_path):
    empty = {"programs": [], "portfolio": None, "unresolved": ["No usable model."]}
    result, trace, _ = await run(tmp_path, [
        (Proposal, EMPTY), (Proposal, EMPTY), (ModelBrief, brief()),
        (ConstructionDraft, empty), (ConstructionDraft, empty),
    ])
    assert result.usage.model_calls == 5
    assert trace.honesty_gate.release_mode == "blocked"
    assert not trace.review_verdicts and not trace.tool_executions


async def test_one_valid_one_empty_preserves_independence_and_avoids_retry(tmp_path):
    result, trace, _ = await run(tmp_path, [
        (Proposal, EMPTY), (Proposal, proposal()), (ModelAudit, audit(1)),
    ])
    assert result.verification.answer_complete and result.usage.model_calls == 3
    assert not any(e.event_type == "v61_construction_started" for e in trace.events)


async def test_incomplete_search_cannot_release_and_can_recover(tmp_path):
    result, trace, _ = await run(tmp_path, [
        (Proposal, EMPTY), (Proposal, EMPTY), (ModelBrief, brief()),
        (ConstructionDraft, draft(limited=True)), (ConstructionDraft, draft()),
        (ModelAudit, audit(3)),
    ])
    assert result.verification.answer_complete
    assert any(e.payload.get("state") == "resource_limited" for e in trace.events)
    assert len(trace.tool_executions) == 1


async def test_call_limit_keeps_recovery_from_using_reserved_review_capacity(tmp_path):
    result, trace, _ = await run(tmp_path, [(Proposal, EMPTY), (Proposal, EMPTY)], calls=4)
    assert result.usage.model_calls == 2
    assert trace.honesty_gate.release_mode == "blocked"
    assert any(e.event_type == "v61_construction_skipped" for e in trace.events)


def test_compiler_disallows_code_cycles_wrong_types_and_fake_numeric_quotes():
    inputs = ModelBrief.model_validate(brief())
    with pytest.raises(ValueError, match="ungrounded"):
        bind_parameters(inputs, {"user_prompt": "This quote has been fabricated."})
    for unsafe in ("open(secret)", "add(units,valid_load)", "add(units,le(1,2))",
                   "units.__class__", "5+6"):
        model = draft()
        model["programs"][0]["formulas"][0]["expression"] = unsafe
        with pytest.raises(ValueError):
            compile_construction(ConstructionDraft.model_validate(model), {"minimum": "3"})


def test_compiled_integer_model_equivalent_and_strict_contract_is_smaller():
    compiled, portfolio = compile_construction(
        ConstructionDraft.model_validate(draft()), {"minimum": "3"},
    )
    legacy = Proposal.model_validate(proposal()).programs[0]
    assert portfolio is None
    assert enumerate_discrete(compiled[0]).points == enumerate_discrete(legacy).points
    compact = to_strict_json_schema(ConstructionDraft)
    assert len(json.dumps(compact)) < len(json.dumps(to_strict_json_schema(Proposal)))
    assert "patternProperties" not in json.dumps(compact)


def named_stress():
    legacy = original_stress_model()["portfolio"]
    first = legacy["scenarios"][0]
    p = first["program"]
    symbols, defs = [], []
    for i, node in enumerate(p["nodes"]):
        op, args, value = node["op"], node["args"], node["value"]
        if op in {"number", "var"}:
            symbols.append("fee_c" if op == "number" and value == "160" else value)
        else:
            name = f"term_{i}"
            defs.append({"name": name, "expression": f"{op}({','.join(symbols[j] for j in args)})"})
            symbols.append(name)
    return {"programs": [], "unresolved": [], "portfolio": {
        "domains": p["domains"],
        "formulas": defs,
        "constraints": [symbols[j] for j in p["constraints"]],
        "scenarios": [{"name": s["name"], "overrides": s["program"]["domains"],
                       "additional_constraints": []} for s in legacy["scenarios"]],
        "keys": [{"name": k["name"], "expression": symbols[k["node"]]} for k in first["keys"]],
        "columns": [{"name": c["name"], "expression": symbols[c["node"]]}
                    for c in first["columns"]],
        "sums": first["sums"], "bounds": first["bounds"],
        "project_suffix": first["project_suffix"], "queries": legacy["queries"],
    }}


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="private V6 acceptance unavailable")
async def test_archived_empty_proposals_recover_full_stress_and_all_rebates(tmp_path):
    archived = json.loads(await asyncio.to_thread(ARCHIVE.read_text))
    empty = [c["payload"]["proposal"] for c in archived["candidates"]]
    brief = {"requirements": REQUIREMENTS, "parameters": [
        {"name": "fee_c", "value": "160", "source": "user_prompt", "quote": SOURCE_QUOTATIONS[1]},
    ], "model_notes": []}
    approval = audit(2)
    approval.update(sources=[{"source": "user_prompt", "exact_text": q}
                             for q in SOURCE_QUOTATIONS],
                    approved_requirements=list(range(6)), memo_approved=True)
    result, trace, _ = await run(tmp_path, [
        (Proposal, empty[0]), (Proposal, empty[1]), (ModelBrief, brief),
        (ConstructionDraft, named_stress()), (DecisionMemo, {"text": MEMO}),
        (ModelAudit, approval),
    ], prompt=persisted_input()["prompt"])
    assert result.verification.answer_complete
    assert len(result.verification.requirement_statuses) == 6
    assert result.usage.model_calls == 6
    certificate = trace.tool_executions[0].provenance_details["certificate"]["portfolio_result"]
    # The offline reference only runs after the production-path orchestration returns.
    assert_certificate_matches_oracle(certificate)


def test_named_portfolio_three_scenarios_and_changed_sensitivity():
    import time

    def leg(s):
        return {"scenario": s, "objective": {"column": "total",
                                             "subtract_parameter_times": "discount"},
                "limits": [{"metric": {"column": "total"}, "upper": 20}]}

    scenarios = ["Early", "Middle", "Late"]
    model = ConstructionDraft.model_validate({"programs": [], "unresolved": [], "portfolio": {
        "domains": [{"name": "units", "lower": 1, "upper": 3}],
        "formulas": [{"name": "price", "expression": "mul(4,units)"}],
        "constraints": [],
        "scenarios": [
            {"name": s, "overrides": [], "additional_constraints": [f"le({i},units)"]}
            for i, s in enumerate(scenarios, 1)
        ],
        "keys": [{"name": "high", "expression": "le(2,units)"}],
        "columns": [{"name": "total", "expression": "price"},
                    {"name": "discount", "expression": "if(eq(units,3),2,0)"}],
        "sums": [], "bounds": [], "project_suffix": 0,
        "queries": [{"name": "Seasonal", "legs": [leg(s) for s in scenarios],
                     "mode": "common", "show": "optimal_keys", "sweep": [-2, 0, 4]}],
    }})
    _, p = compile_construction(model, {})
    points = enumerate_portfolio(p, deadline=time.monotonic()+5).queries[0].points
    assert [p.common_objective for p in points] == ["16", "12", "4"]
    assert all(p.common_keys == (("high",),) for p in points)


async def test_numerical_endorsements_remain_when_memo_is_rejected(tmp_path):
    archived = original_stress_model()
    first = audit(0)
    first.update(sources=[{"source": "user_prompt", "exact_text": q}
                          for q in SOURCE_QUOTATIONS],
                 approved_requirements=list(range(6)), certificate_requirements=list(range(5)),
                 memo_approved=False)
    wrong = {"text": "The independent comparison costs 500 ink tokens."}
    result, trace, _ = await run(tmp_path, [
        (Proposal, archived), (DecisionMemo, wrong), (Proposal, EMPTY), (ModelAudit, first),
        (DecisionMemo, wrong),
    ], prompt=PROMPT + "\n" + "\n".join(SOURCE_QUOTATIONS))
    assert result.verification.requirements_answered == 5
    assert not result.verification.answer_complete
    assert wrong["text"] not in result.answer
    assert len(trace.tool_executions) == 1
    assert trace.honesty_gate.release_mode == "partial"


@pytest.mark.parametrize("capacity", ["cost", "deadline"])
async def test_construction_stops_when_capacity_cannot_be_reserved(tmp_path, capacity):
    options = {"paid": True, "cap": 0} if capacity == "cost" else {"deadline": 1e-9}
    result, trace, provider_calls = await run(tmp_path, [], **options)
    assert not provider_calls
    assert result.usage.model_calls == 0
    assert trace.honesty_gate.release_mode == "blocked"


def test_changed_objective_and_boolean_constraints():
    model = draft()
    p = model["programs"][0]
    p.update(
        direction="max",
        constraints=["valid_load", "not(eq(units,5))"],
        objective="if(eq(units,4),div(units,2),0)",
    )
    programs, _ = compile_construction(ConstructionDraft.model_validate(model), {"minimum": "3"})
    [point] = enumerate_discrete(programs[0]).points
    assert point.status == "proven_optimal" and point.objective == "2"
    assert point.witnesses == [{"units": 4}]


async def test_tool_matched_single_agent_can_recover_without_independent_verdict(tmp_path):
    from crewforge.core.baseline import BaselineRunner

    responses = iter([(Proposal, EMPTY), (ModelBrief, brief()), (ConstructionDraft, draft()),
                      (ModelAudit, audit(1))])

    def script(_prompt, schema):
        name, value = next(responses)
        assert name is schema
        return value

    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "baseline.sqlite",
        allow_paid_runs=False, enable_v6_competitive_reasoning=True, max_retries=0,
    )
    db = Database(settings.db_path)
    await db.initialize()
    try:
        result = await BaselineRunner(
            provider=FakeProvider(handler=script, max_retries=0),
            database=db, budget_manager=BudgetManager(db, settings), settings=settings,
        ).run(PROMPT)
        assert result.usage.model_calls == 4
        assert result.verification.answer_complete
        assert not (await db.get_run_trace(result.run_id)).review_verdicts
        assert "units=3" in result.answer
    finally:
        await db.close()
