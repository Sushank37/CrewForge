import json

import pytest

from crewforge.core.collaborative import ConstraintFragment, ConstructionPlan, ObjectiveFragment
from crewforge.core.competitive import ModelAudit
from crewforge.tools.discrete import Domain, enumerate_discrete
from crewforge.tools.model_construction import Compiler
from tests.test_v62_collaboration import approval, drive, foundation


def simple_plan():
    return {"formulation": "single_optimum", **{
        k: v for k, v in foundation().items()
        if k in {"requirements", "domains", "operations_role", "economics_role"}
    }}


def test_recorded_mixed_notation_preserves_feasible_set():
    domains = [Domain(name=name, lower=0, upper=4) for name in ("s", "l")]
    constraints = ["and(le(s,4), ge(s,0))", "and(le(l,4), ge(l,0))", "eq(2*s + 3*l, 8)"]
    program = Compiler(domains, {}, []).program(domains, constraints, "6*s + 8*l", "min")
    point = enumerate_discrete(program).points[0]
    assert point.status == "proven_optimal" and point.feasible_count == 2
    assert point.objective == "22" and point.witnesses == [{"s": 1, "l": 2}]
    assert enumerate_discrete(Compiler(domains, {}, []).program(
        domains, [*constraints, "s+l=0"], "6*s+8*l", "min",
    )).points[0].status == "infeasible"


@pytest.mark.parametrize("expr", ["2 unknown", "x//2", "x ** 2", "x.attr", "call(x)", "x[0]",
                                  "x >= 0 < 3", "x; 0", "1234567890123", "x +"])
def test_infix_rejects_outside_grammar(expr):
    domains = [Domain(name="x", lower=1, upper=1)]
    with pytest.raises(ValueError):
        Compiler(domains, {}, []).program(domains, [], expr, "min")


@pytest.mark.parametrize(("expr", "expected"), [
    ("x*0.125", "3/2"), ("-0.25*x", "-3"),
    ("x/2/3", "2"), ("x/(2/3)", "18"), ("-(x-2) + 3*4", "2"), ("-1/2", "-1/2"),
])
def test_infix_precedence_exact(expr, expected):
    domains = [Domain(name="x", lower=12, upper=12)]
    program = Compiler(domains, {}, []).program(domains, ["x>=12"], expr, "min")
    assert enumerate_discrete(program).points[0].objective == expected


@pytest.mark.parametrize("baseline", [False, True])
async def test_compact_grounding_and_semantic_repair(tmp_path, baseline):
    attempts = audits = 0
    evidence = {"source": "user_prompt", "exact_text": "At least 4 units are required."}

    def handler(prompt, schema):
        nonlocal attempts, audits
        if schema is ConstructionPlan:
            return simple_plan()
        if schema is ObjectiveFragment:
            return {"objective": "3*units", "direction": "min",
                    "evidence": evidence | {"exact_text": "Each unit costs 3 credits."}}
        if schema is ConstraintFragment:
            attempts += 1
            if attempts == 1:
                return {"grounded_constraints": [{"expression": "units>=4",
                                                  "evidence": evidence | {"exact_text": "fake"}}]}
            elif attempts == 2:
                assert "evidence[0]" in prompt
                constraints = ["units>=4", "units=6"]
            else:
                assert "excludes four units" in prompt
                constraints = ["units>=4"]
            return {"grounded_constraints": [{"expression": s, "evidence": evidence}
                                             for s in constraints]}
        assert schema is ModelAudit
        audits += 1
        if audits == 1:
            assert "units=6" in prompt and json.dumps(evidence["exact_text"]) in prompt
            context, _ = json.JSONDecoder().raw_decode(prompt)
            assert {"units": 4} in [c["excluded_assignment"] for c in context["constraint_checks"]]
            return approval() | {
                "selected_candidate": None, "model_matches_sources": False,
                "approved_requirements": [], "certificate_requirements": [],
                "artifact_defects": [{"target": "operations", "issue": "Unsupported equality",
                                      "counterexample": "The equality excludes four units."}],
            }
        assert "proven optimum 12" in prompt
        return approval()

    result, trace, _ = await drive(tmp_path, handler, v7=True, compact=True, baseline=baseline)
    assert attempts == 3 and audits == 2
    assert result.verification.answer_complete and "units=4" in result.answer
    assert "units=6" not in result.answer
    assert any(e.event_type == "artifact_challenged" for e in trace.events)


async def test_review_marks_requested_explanation_missing(tmp_path):
    requirement = "Explain why the choice is suitable."
    quoted = {"source": "user_prompt", "exact_text": "At least 4 units are required."}

    def handler(_, schema):
        if schema is ConstructionPlan:
            return simple_plan() | {"requirements": ["Compute minimum cost", requirement]}
        if schema is ConstraintFragment:
            return {"grounded_constraints": [{"expression": "units>=4", "evidence": quoted}]}
        if schema is ObjectiveFragment:
            return {"objective": "3*units", "direction": "min",
                    "evidence": quoted | {"exact_text": "Each unit costs 3 credits."}}
        return approval(count=2) | {"missing_requirements": [requirement]}

    result, _, _ = await drive(tmp_path, handler, prompt=(
        "Minimize integer units. At least 4 units are required. Each unit costs 3 credits. "
        "Explain why the choice is suitable."
    ), v7=True, compact=True)
    assert not result.verification.answer_complete
    assert "units=4" in result.answer
    assert result.verification.requirements_answered == 1
