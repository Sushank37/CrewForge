"""Production-path V7 fencing, handoff and replacement regressions."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel

from crewforge.config import CrewForgeSettings
from crewforge.core.artifact_workspace import ArtifactWorkspace
from crewforge.core.collaborative import Economics, Foundation, Operations
from crewforge.core.competitive import ModelAudit
from crewforge.core.messaging import MessageBus
from crewforge.providers.base import ProviderError
from crewforge.schemas import AgentSpec, ExecutionPlan, RunResult, TaskSpec, TaskStatus
from crewforge.storage.database import CrossRunReferenceError, Database
from tests.test_v62_collaboration import ECON, OPS, approval, drive, foundation


class Piece(BaseModel):
    value: int


@pytest.fixture
async def run_db(tmp_path):
    db = Database(tmp_path / "v7.sqlite")
    await db.initialize()
    config = CrewForgeSettings(_env_file=None).to_run_config()
    await db.create_run("r", "network", "Offline.", config)
    agents = [
        AgentSpec(agent_id=key, run_id="r", role=f"Specialist {key}", instructions="Work")
        for key in ("a", "b", "c")
    ]
    tasks = [
        TaskSpec(task_id=f"task_{agent.agent_id}", task_ref=artifact_kind,
                 run_id="r", title="Artifact",
                 description="Build artifact", assigned_agent_id=agent.agent_id,
                 status=TaskStatus.RUNNING)
        for agent, artifact_kind in zip(agents, ("model", "dependent", "sibling"), strict=True)
    ]
    await db.save_execution_plan(ExecutionPlan(
        run_id="r", goal="Test artifact owners", agents=agents, tasks=tasks,
    ))
    try:
        yield db, tasks
    finally:
        await db.close()


async def publish(space, key, task, value, deps=()):
    return await space.publish(
        key, task, Piece(value=value), status="valid", sources=["user_prompt"],
        dependencies=list(deps), requirements=[], defects=[],
    )


async def test_durable_artifact_cas_rejects_concurrent_and_canceled_writes(run_db):
    db, tasks = run_db
    x, y = (ArtifactWorkspace("r", db) for _ in range(2))
    outcomes = await asyncio.gather(
        publish(x, "model", tasks[0], 1), publish(y, "model", tasks[0], 2),
        return_exceptions=True,
    )
    assert sum(isinstance(value, CrossRunReferenceError) for value in outcomes) == 1
    await db.complete_run(RunResult(
        run_id="r", mode="network", prompt="Offline.", status="cancelled",
        provider="fake", model="fake",
    ))
    with pytest.raises(CrossRunReferenceError, match="active run"):
        await publish(x, "other", tasks[1], 3)
    trace = await db.get_run_trace("r")
    assert len([e for e in trace.events if e.event_type == "artifact_published"]) == 1


async def test_reassigned_task_refuses_old_owner_and_only_stales_dependent_chain(run_db):
    db, tasks = run_db
    ws = ArtifactWorkspace("r", db)
    prior = await publish(ws, "model", tasks[0], 1)
    await publish(ws, "dependent", tasks[1], 2, [prior])
    sibling = await publish(ws, "sibling", tasks[2], 3)
    await db.reassign_task("r", tasks[0].task_id, "a", "b", "validation_error")
    await db.transition_task(run_id="r", task_id=tasks[0].task_id, to_status=TaskStatus.RUNNING)
    with pytest.raises(CrossRunReferenceError, match="ownership"):
        await publish(ws, "model", tasks[0], 4)
    replacement = tasks[0].model_copy(update={"assigned_agent_id": "b"})
    revised = await publish(ws, "model", replacement, 4)
    assert revised.version == 2 and revised.author == "b"
    assert ws.get("dependent") is None and ws.get("sibling") == sibling
    with pytest.raises(ValueError, match="dependency"):
        await publish(ws, "child", tasks[2], 5, [prior])
    with pytest.raises(CrossRunReferenceError, match="only once"):
        await db.reassign_task("r", tasks[0].task_id, "b", "a", "stale")


async def test_typed_broadcast_replay_and_acks_are_recipient_scoped(run_db):
    db, _ = run_db
    bus = MessageBus(db)
    args = dict(run_id="r", sender_id="a", recipient_id=None, message_type="finding",
                content="Version pinned.", all_agent_ids=["a", "b", "c"],
                artifact_refs=[("r:model", 1)], correlation_id="consumer-task")
    first, second = await asyncio.gather(bus.send_message(**args), bus.send_message(**args))
    assert first.message_id == second.message_id
    inbox = await bus.read_inbox(run_id="r", recipient_id="b")
    await bus.mark_consumed(run_id="r", recipient_id="c", messages=inbox)
    assert len(await bus.read_inbox(run_id="r", recipient_id="c")) == 1
    await asyncio.gather(*(bus.mark_consumed(run_id="r", recipient_id="b", messages=inbox)
                           for _ in range(2)))
    assert await bus.read_inbox(run_id="r", recipient_id="b") == []
    trace = await db.get_run_trace("r")
    sent = [e for e in trace.events if e.event_type == "message_sent"]
    assert len(sent) == 1 and sent[0].payload["correlation_id"] == "consumer-task"
    assert [e.actor for e in trace.events if e.event_type == "messages_consumed"] == ["b"]


@pytest.mark.parametrize("unknown_bill", [False, True])
async def test_failed_fragment_replaced_only_after_known_outcome(tmp_path, unknown_bill):
    economics_calls = 0

    def handler(_, schema):
        nonlocal economics_calls
        if schema is Economics:
            economics_calls += 1
            if economics_calls == 1:
                return ProviderError(
                    "invalid objective", code="validation_error", provider="fake",
                    model="fake", billing_outcome="unknown" if unknown_bill else "unbilled",
                )
            return ECON
        return {Foundation: foundation(), Operations: OPS, ModelAudit: approval()}[schema]

    result, trace, _ = await drive(tmp_path, handler, v7=True, overlap=True)
    events = [e for e in trace.events if e.event_type == "task_reassigned"]
    assert len(events) == (0 if unknown_bill else 1)
    assert economics_calls == (1 if unknown_bill else 2)
    if unknown_bill:
        assert trace.honesty_gate.release_mode == "blocked"
        return
    assert result.verification.answer_complete
    assert len([e for e in trace.events if e.payload.get("kind") == "operations"]) == 1
    receipts = [e.payload for e in trace.events if e.event_type == "artifacts_consumed"]
    assert {r["mechanism"] for r in receipts} >= {"independent_audit", "deterministic"}


async def test_complementary_work_on_probability_and_exclusion_model(tmp_path):
    from fractions import Fraction
    from itertools import product

    prompt = (
        "Maximize the integer prize selection's expected payout. Choose between zero and "
        "one of each prize, a and b. Select exactly 1 prize. "
        "Prize A pays 9 credits with probability 1/3 and zero otherwise. "
        "Prize B pays 7 credits with probability 1/2 and zero otherwise. "
        "State the maximum and selection."
    )
    frame = foundation() | {
        "requirements": ["State the maximum expected payout and selection"],
        "domains": [{"name": name, "lower": 0, "upper": 1} for name in ("a", "b")],
        "parameters": [
            {"name": "a_pay", "value": "9", "source": "user_prompt",
             "quote": "Prize A pays 9 credits with probability 1/3"},
            {"name": "b_pay", "value": "7", "source": "user_prompt",
             "quote": "Prize B pays 7 credits with probability 1/2"},
            {"name": "pick", "value": "1", "source": "user_prompt",
             "quote": "Select exactly 1 prize."},
        ],
        "operations_role": "Selection feasibility analyst",
        "economics_role": "Expected payout analyst",
    }
    operations = OPS | {"constraints": ["eq(add(a,b),pick)"]}
    economics = ECON | {"objective": "add(mul(div(a_pay,3),a),mul(div(b_pay,2),b))",
                        "direction": "max"}

    def handler(model_prompt, schema):
        if schema is ModelAudit:
            assert "eq(add(a,b),pick)" in model_prompt
            assert "add(mul(div(a_pay,3),a),mul(div(b_pay,2),b))" in model_prompt
            return approval(quote="Select exactly 1 prize.")
        return {Foundation: frame, Operations: operations, Economics: economics}[schema]

    result, trace, peak = await drive(tmp_path, handler, prompt=prompt, v7=True, overlap=True)
    expected, a, b = max((9 * Fraction(1, 3) * a + 7 * Fraction(1, 2) * b, a, b)
                         for a, b in product(range(2), repeat=2) if a + b == 1)
    assert peak == 2
    assert result.verification.answer_complete
    assert f"a={a}" in result.answer and f"b={b}" in result.answer
    assert str(float(expected)) in result.answer or str(expected) in result.answer
    assert {e.payload.get("mechanism") for e in trace.events} >= {
        "independent_audit", "deterministic",
    }
