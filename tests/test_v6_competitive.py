"""Offline V6 tests through the same runners used by public jobs."""

import json
import time

import pytest
from pydantic import BaseModel, ValidationError

from crewforge.config import CrewForgeSettings
from crewforge.core.baseline import BaselineRunner
from crewforge.core.budget import BudgetManager
from crewforge.core.competitive import ModelAudit, Proposal
from crewforge.core.orchestrator import NetworkRunner
from crewforge.providers.base import ProviderError
from crewforge.schemas import RunStatus
from crewforge.storage.database import Database
from crewforge.tools.discrete import DiscreteProgram, enumerate_discrete
from tests.fake_provider import FakeProvider

PROMPT = "Minimize integer units shared across scenarios. At least 3 units are required."


def node(op, *args, value=None):
    return {"op": op, "args": list(args), "value": value}


def program(minimum=3):
    return {
        "domains": [{"name": "units", "lower": 0, "upper": 5}],
        "nodes": [node("var", value="units"), node("number", value=str(minimum)), node("le", 1, 0)],
        "constraints": [2], "objective": 0, "direction": "min",
    }


def proposal(minimum=3):
    return {"requirements": ["Minimum shared allocation"], "programs": [program(minimum)],
            "unresolved": []}


def audit(selected=0, *, missing=(), quote="At least 3 units are required."):
    return {
        "selected_candidate": selected, "model_matches_sources": selected is not None,
        "approved_requirements": [0] if selected is not None else [],
        "missing_requirements": list(missing), "sources": [
            {"source": "user_prompt", "exact_text": quote},
        ],
        "defects": ["Enforce the minimum of 3 units."] if selected is None else [],
    }


def test_piecewise_exact_common_decision_with_ties_and_sweep():
    # Same x trades off two periods. A rebate applies at exactly two units.
    model = DiscreteProgram.model_validate({
        "domains": [{"name": "x", "lower": 0, "upper": 3},
                    {"name": "staff", "lower": 1, "upper": 2}],
        "nodes": [
            node("var", value="x"), node("var", value="demand"), node("number", value="3"),
            node("sub", 2, 0), node("le", 1, 0), node("le", 1, 3), node("and", 4, 5),
            node("number", value="2"), node("eq", 0, 7), node("number", value="1/2"),
            node("mul", 0, 7), node("sub", 10, 9), node("if", 8, 11, 10),
        ],
        "constraints": [6], "objective": 12, "direction": "max",
        "parameter": "demand", "sweep": ["0", "1", "2"],
    })

    points = enumerate_discrete(model).points

    assert [(p.status, p.objective) for p in points] == [
        ("proven_optimal", "6"), ("proven_optimal", "7/2"), ("infeasible", None),
    ]
    assert points[1].tied_count == 2
    assert points[1].witnesses == [{"x": 2, "staff": 1}, {"x": 2, "staff": 2}]
    assert points[2].examined == 8


def test_feasible_threshold_and_bounded_failures():
    model = program()
    model.update(parameter="units_available", sweep=["1", "2", "3", "4"])
    model["nodes"].extend([node("var", value="units_available"), node("le", 0, 3)])
    model["constraints"].append(4)
    parsed = DiscreteProgram.model_validate(model)
    points = enumerate_discrete(parsed).points
    assert [p.status for p in points] == [
        "infeasible", "infeasible", "proven_optimal", "proven_optimal",
    ]
    assert points[2].witnesses == [{"units": 3}]
    assert enumerate_discrete(parsed, deadline=time.monotonic() - 1).points[0].status == "unknown"
    huge = program()
    huge["domains"].extend(
        {"name": name, "lower": 0, "upper": 499} for name in ("group_a", "group_b")
    )
    stopped = enumerate_discrete(DiscreteProgram.model_validate(huge)).points[0]
    assert (stopped.status, stopped.reason, stopped.examined) == (
        "unknown", "search_space_limit", 0,
    )
    undefined = program()
    undefined["nodes"].extend([node("number", value="0"), node("div", 0, 3)])
    undefined["objective"] = 4
    stopped = enumerate_discrete(DiscreteProgram.model_validate(undefined)).points[0]
    assert (stopped.status, stopped.reason) == ("unknown", "undefined_or_oversized_arithmetic")


@pytest.mark.parametrize("invalid", [
    node("exec", value="print(open('/etc/passwd').read())"),
    node("add", 0, 3), node("number", value="1/0"),
    node("var", value="undeclared"), node("if", 0, 0, 1), node("add", 0, 1, value="x"),
])
def test_reject_malicious_or_invalid_program(invalid):
    spec = program()
    spec["nodes"].append(invalid)
    with pytest.raises(ValidationError):
        DiscreteProgram.model_validate(spec)


@pytest.fixture
async def engine(tmp_path):
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "v6.sqlite",
        enable_v6_competitive_reasoning=True, max_retries=0,
    )
    db = Database(settings.db_path)
    await db.initialize()
    try:
        yield settings, db
    finally:
        await db.close()


def runner(engine, script, *, baseline=False, paid=False):
    settings, db = engine
    provider = FakeProvider(handler=script, max_retries=0, is_paid_provider=paid)
    cls = BaselineRunner if baseline else NetworkRunner
    return cls(provider=provider, database=db, budget_manager=BudgetManager(db, settings),
               settings=settings), provider


async def test_blind_independent_solver_disagrees_and_gate_releases_correct_witness(engine):
    responses = iter([proposal(2), proposal(), audit(1)])

    def script(prompt: str, response_model: type[BaseModel]):
        assert response_model in {Proposal, ModelAudit}
        if response_model is ModelAudit:
            assert [c["certificates"][0]["points"][0]["objective"]
                    for c in json.loads(prompt.split("\n\n", 1)[1])] == ["2", "3"]
        return next(responses)

    network, provider = runner(engine, script)
    result = await network.run(PROMPT)
    assert result.status == RunStatus.COMPLETED, result
    assert result.verification.answer_complete
    assert "units=3" in result.answer and "units=2" not in result.answer
    assert result.usage.model_calls == 3
    assert provider.calls[0]["prompt"] == provider.calls[1]["prompt"]
    trace = await engine[1].get_run_trace(result.run_id)
    assert len([e for e in trace.events if e.event_type == "v6_candidate_snapshot"]) == 2
    assert trace.review_verdicts[0].review_dimension == "mathematical_model"
    assert trace.tool_executions[0].tool_name == "bounded_discrete"


async def test_targeted_model_repair_and_real_missing_requirement(engine):
    responses = iter([proposal(2), proposal(1), audit(None), proposal(),
                      audit(2, missing=["Explain the impact if demand doubles"])])
    network, provider = runner(engine, lambda *_: next(responses))
    result = await network.run(PROMPT + " Explain the impact if demand doubles.")
    assert result.status == RunStatus.PARTIAL
    assert not result.verification.answer_complete
    assert "units=3" in result.answer and "units=2" not in result.answer
    assert result.usage.model_calls == 5
    assert "Enforce the minimum" in provider.calls[3]["prompt"]


async def test_fabricated_evidence_and_unverified_models_do_not_release(engine):
    responses = iter([proposal(2), proposal(2), audit(0, quote="At least 2 units are required.")])
    network, _ = runner(engine, lambda *_: next(responses))
    result = await network.run(PROMPT)
    assert result.status != RunStatus.COMPLETED
    assert "units=2" not in result.answer
    assert not result.verification.answer_complete


async def test_improved_baseline_uses_same_computation_in_one_solver_context(engine):
    responses = iter([proposal(), audit()])
    baseline, provider = runner(engine, lambda *_: next(responses), baseline=True)
    result = await baseline.run(PROMPT)
    assert "units=3" in result.answer
    assert result.usage.model_calls == 2
    assert "Self-check your own work" in provider.calls[1]["system_prompt"]
    trace = await engine[1].get_run_trace(result.run_id)
    assert not trace.review_verdicts


@pytest.mark.parametrize("paid", [False, True])
async def test_no_certificate_released_on_provider_or_budget_failure(engine, paid):
    network, provider = runner(
        engine, lambda *_: ProviderError(
            "provider unavailable", code="unavailable", provider="fake", model="fake-model-v1",
        ), paid=paid,
    )
    result = await network.run(PROMPT)
    assert result.status != RunStatus.COMPLETED
    assert not result.verification.answer_complete
    if paid:
        assert not provider.calls


async def test_single_agent_preserves_draft_when_refinement_is_only_criticism(engine):
    settings, db = engine
    bounded = settings.model_copy(update={"baseline_max_refinement_rounds": 1})
    draft = "Reserve the existing allocation until the updated roster arrives."
    responses = iter([
        {"answer": draft},
        {
            "refined_answer": "The draft does not solve the staffing question.",
            "unanswered_requirements": ["Explain the contingencies"],
        },
    ])
    baseline, _ = runner((bounded, db), lambda *_: next(responses), baseline=True)
    result = await baseline.run("Explain how to respond to the new roster.", compute_matched=True)
    assert result.answer == draft
    assert not result.verification.answer_complete
    trace = await db.get_run_trace(result.run_id)
    assert any(e.event_type == "v6_baseline_draft_preserved" for e in trace.events)


async def test_inferior_repair_preserves_prior_reviewed_result(engine):
    earlier = audit(0, missing=["Explain why the second scenario is infeasible"])
    repair = audit(2)
    repair["approved_requirements"] = []
    responses = iter([proposal(), proposal(2), earlier, proposal(), repair])
    network, _ = runner(engine, lambda *_: next(responses))
    result = await network.run(PROMPT + " Explain why the second scenario is infeasible.")
    assert "units=3" in result.answer
    assert result.status == RunStatus.PARTIAL
    trace = await engine[1].get_run_trace(result.run_id)
    assert any(e.event_type == "v6_preserved_candidate" for e in trace.events)
    assert not result.verification.answer_complete
