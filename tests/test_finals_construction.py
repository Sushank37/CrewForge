import json

import pytest

from crewforge.core.collaborative import (
    ConstraintFragment,
    ConstructionPlan,
    ObjectiveFragment,
    ThresholdAudit,
)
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
@pytest.mark.parametrize("fix_applied", [True, False])
async def test_compact_grounding_and_semantic_repair(tmp_path, baseline, fix_applied):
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
                constraints = ["units>=4"] if fix_applied else ["units>=4", "units=6"]
            return {"grounded_constraints": [{"expression": s, "evidence": evidence}
                                             for s in constraints]}
        assert schema is ModelAudit
        audits += 1
        if audits == 1 or not fix_applied:
            assert "units=6" in prompt and json.dumps(evidence["exact_text"]) in prompt
            context, _ = json.JSONDecoder().raw_decode(prompt)
            assert {"units": 4} in [c["excluded_assignment"] for c in context["constraint_checks"]]
            return approval() | {
                # Replay the real failure shape: approval alongside a concrete model defect.
                "artifact_defects": [{"target": "operations", "issue": "Unsupported equality",
                                      "counterexample": "The equality excludes four units."}],
            }
        assert "proven optimum 12" in prompt
        return approval()

    result, trace, _ = await drive(tmp_path, handler, v7=True, compact=True, baseline=baseline)
    assert attempts == 3 and audits == 2
    assert result.verification.answer_complete is fix_applied
    assert ("units=4" in result.answer) is fix_applied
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


@pytest.mark.parametrize(("expression", "direction", "valid"), [
    ("maximize parcels", "max", True), ("MINIMIZE  (2*parcels)", "min", True),
    ("minimize parcels", "max", False), ("maximize", "max", False),
    ("maximize unknown", "max", False), ("maximize parcels()", "max", False),
])
def test_direction_prefix_requires_an_explicit_compatible_expression(expression, direction, valid):
    fragment = ObjectiveFragment(objective=expression, direction=direction,
                                 evidence={"source": "user_prompt", "exact_text": "parcels"})
    domains = [Domain(name="parcels", lower=1, upper=3)]
    def compile_objective():
        return Compiler(domains, {}, []).program(domains, [], fragment.economics().objective,
                                                 direction)
    if valid:
        assert enumerate_discrete(compile_objective()).points[0].status == "proven_optimal"
    else:
        with pytest.raises(ValueError):
            compile_objective()


def test_reading_attaches_exact_selected_passages_and_rejects_invalid_indices():
    from crewforge.core.worker import DocumentReading, _source_passages
    from crewforge.schemas import Evidence

    first = Evidence(run_id="r", source_ref="doc_1", source_type="external_retrieved",
                     created_by="lead", excerpt="The west site is closed. East is open.",
                     verified_in_input=True)
    second = first.model_copy(update={"source_ref": "doc_2", "evidence_id": "evd_new",
                                      "excerpt": "West is open on Sunday."})
    unverified = first.model_copy(update={"verified_in_input": False})
    passages = _source_passages([first, unverified, second])
    reading = DocumentReading.model_validate({"findings": [
        {"answer": "Sunday is an exception for West.", "passage_numbers": [3],
         "deliverable_refs": ["deliv_1", "deliv_45"]},
        {"answer": "A fabricated assertion.", "passage_numbers": [1, 0],
         "deliverable_refs": ["deliv_1"]},
    ]})
    output = reading.proposals(passages, {"deliv_1"})
    assert len(output.claims) == 2
    assert len(output.evidence_proposals) == 1
    source, conclusion = output.claims
    assert source.statement == second.excerpt
    assert conclusion.evidence_indices == [0]
    assert conclusion.requirement_refs == ["deliv_1"]
    assert conclusion.premise_claim_ids == ["clm_1"]
    assert output.evidence_proposals[0].source_ref == "evd_new"
    assert output.evidence_proposals[0].excerpt == second.excerpt
    assert output.missing_information
    assert _source_passages([first.model_copy(update={"excerpt": "A" * 361})]) == []


@pytest.mark.parametrize("select_correct_passage", [True, False])
async def test_document_finding_requires_independent_source_review(
    tmp_path, select_correct_passage,
):
    from crewforge.config import CrewForgeSettings
    from crewforge.core.budget import BudgetManager
    from crewforge.core.orchestrator import NetworkRunner
    from crewforge.core.planner import AssignmentPlan
    from crewforge.core.retrieval import ReferenceDocument
    from crewforge.core.worker import DocumentReading
    from crewforge.schemas import (
        CompletenessReviewOutput,
        ReconciliationOutput,
        ReviewerBatchOutput,
        SpecialistOutput,
        SynthesisOutput,
    )
    from crewforge.storage.database import Database
    from tests.fake_provider import FakeProvider

    settings = CrewForgeSettings(_env_file=None, db_path=tmp_path / "notes.db",
                                 enable_v7_collaboration=True, enable_compact_construction=True,
                                 max_revision_rounds=0, max_retries=0)
    db = Database(settings.db_path)
    await db.initialize()
    statement = "The eastern cabinet contains the spare paper."
    checked = []
    def handler(prompt, model):
        if model is AssignmentPlan:
            assert "doc_1" in prompt and "eastern cabinet" not in prompt
            return {"goal": "Locate the spare paper.", "assignments": [
                {"role": "Archivist",
                 "instruction": "Identify the storage cabinet.",
                 "outputs": [{"text": "Locate the spare paper.", "kind": "explanation"}]},
            ]}
        if model is DocumentReading:
            passages = json.loads(prompt)["passages"]
            assert passages[0]["document"] == "doc_1"
            index = next(p["number"] for p in passages if
                         ("paper" in p["text"]) == select_correct_passage)
            return {"findings": [{"answer": statement, "passage_numbers": [index],
                                  "deliverable_refs": ["deliv_1"]}]}
        if model is ReviewerBatchOutput:
            # Approve the exact excerpt as a premise and assess the conclusion separately.
            import re
            targets = re.findall(r"Claim (clm_\w+) \(version=(\d+)", prompt)
            assert len(targets) == 2 and statement in prompt
            supported = bool(re.search(r"verified=True, reliability=\w+\]: Spare paper", prompt))
            assert supported is select_correct_passage
            reason = ("The cabinet record identifies the eastern cabinet."
                      if supported else "The cited passage describes the western ink.")
            checked.append(reason)
            return {"verdicts": [
                {"claim_id": targets[0][0], "claim_version": int(targets[0][1]),
                 "decision": "approve", "rationale": "Authentic record excerpt."},
                {"claim_id": targets[1][0], "claim_version": int(targets[1][1]),
                 "decision": "approve" if supported else "reject", "rationale": reason,
                 "covered_deliverable_refs": ["deliv_1"] if supported else []},
            ]}
        if model is SpecialistOutput:
            return {"findings": "No additional evidence.", "claims": []}
        assert model in {ReconciliationOutput, CompletenessReviewOutput, SynthesisOutput}
        return {}

    try:
        runner = NetworkRunner(provider=FakeProvider(handler=handler), database=db,
                               budget_manager=BudgetManager(db, settings), settings=settings)
        result = await runner.run(
            "Where is the spare paper?", reference_documents=[ReferenceDocument(
                doc_id="doc_1", source_ref="doc_1", title="Cabinet record",
                content="Spare paper is stored in the eastern cabinet. Ink is in the western one.",
            )],
        )
        assert checked
        assert result.verification.answer_complete is select_correct_passage
        assert (statement in result.answer) is select_correct_passage
        if select_correct_passage:
            assert result.verification.honesty_gate_passed
    finally:
        await db.close()


@pytest.mark.parametrize(("quote", "expected"), [
    ("Minimize the number of crates purchased.", "crates"),
    ("Maximize the number of crates purchased.", "minimize"),
    ("Minimize the total charge for crates purchased.", "minimize"),
    ("Minimize the number of boxes purchased.", "minimize"),
    ("Minimize the number of crates plus boxes.", "minimize"),
])
def test_bare_direction_needs_exact_source_count_and_single_domain(quote, expected):
    fragment = ObjectiveFragment(objective="minimize", direction="min",
                                 evidence={"source": "user_prompt", "exact_text": quote})
    crates = Domain(name="crates", lower=1, upper=3)
    boxes = Domain(name="boxes", lower=1, upper=3)
    assert fragment.economics([crates]).objective == expected
    assert fragment.economics([crates, boxes]).objective == "minimize"


@pytest.mark.parametrize(("quantifier", "old", "expected"), [
    ("at least", ["le(crates*rate, limit)", "le(crates, limit/rate)"], "19<=6*crates"),
    ("at most", ["ge(crates*rate, limit)", "ge(crates, limit/rate)"], "6*crates<=19"),
])
def test_grounded_threshold_repair_keeps_unrelated_guards(quantifier, old, expected):
    from crewforge.core.collaborative import Foundation, repair_linear_threshold
    from crewforge.tools.discrete import render_certificates

    source = f"The truck requires {quantifier} 19 bundles. Each crate contains 6 bundles."
    unrelated = "Use only an even number of crates."
    frame = Foundation.model_validate(foundation() | {
        "domains": [{"name": "crates", "lower": 0, "upper": 8}],
        "parameters": [
            {"name": "rate", "value": "6", "source": "user_prompt", "quote": "6"},
            {"name": "limit", "value": "19", "source": "user_prompt", "quote": "19"},
        ],
    })
    fragment = ConstraintFragment(grounded_constraints=[
        {"expression": expression, "evidence": {"source": "user_prompt", "exact_text": text}}
        for expression, text in [*((e, source) for e in old), ("crates<=8", unrelated)]
    ])
    sources = {"user_prompt": source + " " + unrelated}
    revised = repair_linear_threshold(fragment, frame, sources)
    assert [c.expression for c in revised.grounded_constraints] == [expected, "crates<=8"]
    assert not repair_linear_threshold(fragment, frame, {"user_prompt": "Wrong source."})
    assert not repair_linear_threshold(fragment, frame, {
        "user_prompt": source + " " + source.replace("19", "20"),
    })
    program = Compiler(frame.domains, {}, []).program(
        frame.domains, [expected, "crates<=8"], "crates",
        "min" if quantifier == "at least" else "max",
    )
    cert = enumerate_discrete(program)
    assert cert.points[0].objective == ("4" if quantifier == "at least" else "3")
    answer = render_certificates([cert], [program])
    if quantifier == "at least":
        assert "4 crates" in answer and "3 × 6 = 18, below 19" in answer


@pytest.mark.parametrize("accepted", [True, False])
async def test_reversed_threshold_is_corrected_before_first_independent_audit(tmp_path, accepted):
    source = "The hall needs at least 17 litres. Each jug provides 5 litres."
    quote = {"source": "user_prompt", "exact_text": source}

    def handler(prompt, schema):
        if schema is ConstructionPlan:
            return simple_plan() | {
                "requirements": ["Minimum jug count", "Why one fewer is infeasible"],
                "domains": [{"name": "jugs", "lower": 0, "upper": 6}],
            }
        if schema is ConstraintFragment:
            return {"grounded_constraints": [
                {"expression": "jugs*5<=17", "evidence": quote},
                {"expression": "jugs<=17/5", "evidence": quote},
            ]}
        if schema is ObjectiveFragment:
            return {"objective": "jugs", "direction": "min", "evidence": quote}
        assert schema is ThresholdAudit
        assert "17<=5*jugs" in prompt and "proven optimum 4" in prompt
        assert "3 × 5 = 15, below 17" in prompt
        return {"verdict": "accept" if accepted else "reject",
                "answered": [0, 1], "sources": [quote]}

    result, trace, _ = await drive(tmp_path, handler, v7=True, compact=True, prompt=(
        source + " Minimize the integer number of jugs and explain why one fewer is infeasible."
    ))
    assert result.verification.answer_complete is accepted
    assert result.verification.honesty_gate_passed is accepted
    assert ("Minimum: 4 jugs" in result.answer) is accepted
    assert ("3 × 5 = 15, below 17" in result.answer) is accepted
    corrections = [e for e in trace.events if e.event_type == "artifact_threshold_corrected"]
    assert len(corrections) == 1
    assert len(corrections[0].payload["replacement"]["grounded_constraints"]) == 1


ALLOCATION_REQUEST = (
    "A bakery makes integer batches of rolls and pies. "
    "Let a be the number of roll batches and b be the number of pie batches. "
    "Each count can be any integer from 0 through 7 inclusive. "
    "Each roll batch uses 2 oven hours and 1 prep hours and earns 7 credits. "
    "Each pie batch uses 1 oven hours and 3 prep hours and earns 8 credits. "
    "At most 9 oven hours and 8 prep hours are available. "
    "The bakery must make at least 4 batches in total and at least as many "
    "roll batches as pie batches. Maximize total credits. "
    "Report the best values of a and b, the maximum credits, and hours used for each resource. "
    "Explain why no other feasible plan scores higher."
)


@pytest.mark.parametrize("baseline", [False, True])
async def test_standalone_allocation_uses_shared_exact_compiler(tmp_path, baseline):
    def handler(prompt, schema):
        assert schema is ThresholdAudit
        assert "witnesses: a=4, b=1" in prompt and "proven optimum 36" in prompt
        assert "oven hours: 9, prep hours: 7" in prompt
        return {"verdict": "accept", "answered": [0, 1, 2, 3], "sources": [{
            "source": "user_prompt", "exact_text": "At most 9 oven hours and 8 prep hours",
        }]}

    result, trace, _ = await drive(tmp_path, handler, prompt=ALLOCATION_REQUEST,
                                   baseline=baseline, v7=True, compact=True)
    assert result.verification.answer_complete
    assert "witnesses: a=4, b=1" in result.answer and "proven optimum 36" in result.answer
    assert result.usage.model_calls == 1
    assert any(e.event_type == "standalone_allocation_recognized" for e in trace.events)


def test_standalone_allocation_rejects_unparsed_constraints_and_scenarios():
    from crewforge.tools.linear_allocation import recognize_linear_allocation

    assert recognize_linear_allocation(ALLOCATION_REQUEST)
    assert not recognize_linear_allocation(ALLOCATION_REQUEST + " Also solve a holiday scenario.")
    assert not recognize_linear_allocation(ALLOCATION_REQUEST.replace(
        "Maximize total credits.",
        "Every batch must be paired with a shipment. Maximize total credits."
    ))
    assert not recognize_linear_allocation(ALLOCATION_REQUEST.replace(
        "9 oven hours and 8 prep hours", "9 cooling hours and 8 prep hours"
    ))


@pytest.mark.parametrize("baseline", [False, True])
@pytest.mark.parametrize("accepted", [True, False])
async def test_multivariable_objective_compiles_source_number_references(
    tmp_path, baseline, accepted,
):
    from crewforge.core.collaborative import IndexedModelAudit
    from crewforge.tools.indexed_objective import (
        IndexedConstraints,
        IndexedObjective,
        index_objective_operands,
    )

    request = (
        "Minimize integer loading cost. A light bin costs 4 credits. "
        "A heavy bin costs 9 credits. Choose a and b from 0 to 5, with at least 5 bins "
        "and at least 1 heavy bin. Report a, b and cost."
    )
    observed = []
    def handler(prompt, schema):
        if schema is ConstructionPlan:
            return simple_plan() | {
                "formulation": "scenario_or_sweep",
                "requirements": ["Optimal cost and bin counts"],
                "domains": [{"name": symbol, "lower": 0, "upper": 5} for symbol in ("a", "b")],
            }
        if schema is IndexedConstraints:
            numbers = json.loads(prompt)["source_numbers"]
            minimum = next(n["id"] for n in numbers if n["value"] == "5"
                           and "at least 5 bins" in n["context"])
            heavy = next(n["id"] for n in numbers if n["value"] == "1"
                         and "at least 1 heavy bin" in n["context"])
            return {"constraints": [
                {"terms": [{"variable": "a"}, {"variable": "b"}],
                 "relation": "at_least", "bound_id": minimum},
                {"terms": [{"variable": "b"}], "relation": "at_least", "bound_id": heavy},
            ]}
        if schema is IndexedObjective:
            data = json.loads(prompt)
            terms = []
            for variable, wording in (("a", "light bin costs"), ("b", "heavy bin costs")):
                selected = next(x["id"] for x in data["source_numbers"] if wording in x["context"])
                terms.append({"variable": variable, "coefficient_id": selected})
            observed.extend(terms)
            return {"direction": "min", "terms": terms}
        assert schema is IndexedModelAudit
        data = json.loads(prompt)
        assert "a=4, b=1" in data["result"] and "optimum 25" in data["result"]
        assert [(x["variable"], x["value"]) for x in data["objective_sources"]] == [
            ("a", "4"), ("b", "9"),
        ]
        return {"verdict": "accept" if accepted else "reject", "answered": [0]}

    result, trace, _ = await drive(tmp_path, handler, prompt=request, baseline=baseline,
                               v7=True, compact=True)
    route, = [e.payload for e in trace.events if e.event_type == "construction_route_selected"]
    assert route == {"proposed": "scenario_or_sweep", "selected": "single_optimum",
                     "scenario_evidence": None}
    assert observed and result.verification.answer_complete is accepted
    assert ("a=4, b=1" in result.answer) is accepted
    assert ("optimum 25" in result.answer) is accepted
    entries = index_objective_operands({"user_prompt": request})
    for terms in (
        [{"variable": "a", "coefficient_id": len(entries) + 1}],
        [{"variable": "unbound", "coefficient_id": 1}],
        [{"variable": "a", "coefficient_id": 1}, {"variable": "a", "coefficient_id": 2}],
    ):
        invalid = IndexedObjective.model_validate({"direction": "min", "terms": terms})
        with pytest.raises(ValueError):
            invalid.expression({"a", "b"}, entries)


def test_source_index_retains_exact_offsets_and_bound_activity_reports_only_clear_labels():
    from crewforge.tools.discrete import DiscreteProgram, render_certificates
    from crewforge.tools.indexed_objective import bound_activity_columns, index_objective_operands

    source = "Rack clearance 1.25. The cap is 13 handling hours. This also cites 13 proposals."
    values = index_objective_operands({"appendix": source})
    assert [value.text for value in values] == ["1.25", "13", "13"]
    assert all(source[v.start:v.end] == v.text and v.source == "appendix" for v in values)
    assert values[1].start != values[2].start

    domains = [Domain(name=x, lower=0, upper=3) for x in ("a", "b")]
    program = Compiler(domains, {}, []).program(
        domains, ["2*a+3*b<=13", "a<=3", "1<=a+b"], "a+b", "max",
    )
    columns = bound_activity_columns(program, [
        "The cap is 13 handling hours.", "The limit is 3.", "Require 1 shipment total.",
    ])
    assert "handling hours" in columns
    assert "limit" not in columns
    model = DiscreteProgram.model_validate(program.model_dump() | {"report_columns": columns})
    cert = enumerate_discrete(model)
    assert "handling hours: 13" in render_certificates([cert], [model])


@pytest.mark.parametrize("source", [
    "Find a feasible assignment in each scenario, then reconcile them.",
    "Run a sensitivity analysis varying staffing costs.",
    "Evaluate every integer penalty value from 0 through 40.",
    "Find the same schedule that works under both operating conditions.",
])
def test_scenario_routing_evidence_is_an_exact_source_excerpt(source):
    from crewforge.core.collaborative import scenario_source_evidence

    evidence = scenario_source_evidence({"doc_7": source})
    assert evidence.source == "doc_7" and evidence.exact_text in source


@pytest.mark.parametrize("prompt", [
    "Pick values between 2 and 7. Maximize revenue with two constraints.",
    "Test different limits on the two decision quantities and choose one profit maximizing plan.",
    "Use a common workforce within one operating scenario.",
    "Report each resource used and all feasible integer assignments.",
    "Share the same cost across both products.",
    "Do not run a sensitivity analysis. Solve one allocation.",
])
def test_scenario_routing_does_not_confuse_decision_bounds_or_outputs_for_cases(prompt):
    from crewforge.core.collaborative import scenario_source_evidence

    assert scenario_source_evidence({"user_prompt": prompt}) is None


def test_parallel_quantity_quote_resolves_only_one_matching_source_sentence():
    from crewforge.core.collaborative import canonical_parallel_quantity
    from crewforge.core.competitive import Quotation

    first = "The first shift holds 12 steel plates and 9 copper plates."
    quote = Quotation(source="record", exact_text="The first shift holds 9 copper plates")
    assert canonical_parallel_quantity(quote, {"record": first}).exact_text == first
    wrong = first.replace("first", "second")
    assert canonical_parallel_quantity(quote, {"record": wrong}) == quote
    assert canonical_parallel_quantity(quote, {"other": first}) == quote
    ambiguous = first + " " + first.replace("12", "15")
    assert canonical_parallel_quantity(quote, {"record": ambiguous}) == quote
    assert canonical_parallel_quantity(quote, {"record": first.replace("9", "19")}) == quote


def test_bound_activities_split_joint_source_quantities():
    from crewforge.tools.indexed_objective import bound_activity_columns

    domains = [Domain(name="x", lower=0, upper=5), Domain(name="y", lower=0, upper=5)]
    program = Compiler(domains, {}, []).program(
        domains, ["3*x+y<=20", "x+2*y<=18"], "x+y", "max",
    )
    source = "Resources are 20 litres of machine oil and 18 litres of coolant."
    columns = bound_activity_columns(program, [source, source])
    assert list(columns) == ["litres of machine oil", "litres of coolant"]


def test_indexed_constraints_resolve_cross_sentence_operands_and_reject_invalid_ids():
    from crewforge.tools.indexed_objective import IndexedConstraints, index_objective_operands

    sources = {"doc_1": "A packet contains 2 inserts.", "doc_2": "A kit contains 3 inserts.",
               "user_prompt": "Supply at least 11 inserts."}
    operands = index_objective_operands(sources)
    payload = {"constraints": [
        {"terms": [{"variable": "p", "coefficient_id": 1},
                   {"variable": "k", "coefficient_id": 2}],
         "relation": "at_least", "bound_id": 3},
        {"terms": [{"variable": "k"}], "relation": "at_least", "right_variable": "p"},
    ]}
    draft = IndexedConstraints.model_validate(payload)
    first, second = draft.materialize({"p", "k"}, operands)
    assert first[0] == "(2)*p+(3)*k>=(11)" and second[0] == "1*k>=p"
    assert [b["source"] for b in first[1]] == ["doc_1", "doc_2", "user_prompt"]
    for binding in first[1]:
        start, end = binding["offset"]
        assert sources[binding["source"]][start:end] == binding["value"]
    for change in ({"bound_id": 4}, {"right_variable": "p"}, {"terms": [
        {"variable": "fabricated", "coefficient_id": 1},
    ]}):
        invalid = IndexedConstraints.model_validate({
            "constraints": [payload["constraints"][0] | change],
        })
        with pytest.raises(ValueError):
            invalid.materialize({"p", "k"}, operands)


def test_explicit_affine_source_facts_build_joint_bounds_and_decline_ambiguity():
    from crewforge.tools.indexed_bounds import explicit_affine_bounds
    from crewforge.tools.indexed_objective import index_objective_operands

    text = (
        "Let x be the number of wraps. "
        "A x shipment contains 5 parcels, needs 2 hours. "
        "A y shipment contains 7 parcels, needs 4 hours. "
        "Send at least 19 parcels. No more than 10 hours are available. "
        "y must be at least x."
    )
    variables = {"x", "y"}
    sources = {"user_prompt": text}
    operands = index_objective_operands(sources)
    draft = explicit_affine_bounds(sources, variables, operands)
    assert draft is not None
    assert [expression for expression, _ in draft.materialize(variables, operands)] == [
        "(5)*x+(7)*y>=(19)", "(2)*x+(4)*y<=(10)", "1*y>=x",
    ]
    for changed in (
        text + " The number of parcels must be odd.",
        text.replace("contains 7 parcels", "contains 7 cartons"),
        text + " A x shipment contains 8 parcels.",
    ):
        variant = {"user_prompt": changed}
        assert explicit_affine_bounds(variant, variables, index_objective_operands(variant)) is None


@pytest.mark.parametrize("accept_recovery", [True, False])
async def test_document_reconciliation_recovers_only_open_deliverables(tmp_path, accept_recovery):
    from crewforge.config import CrewForgeSettings
    from crewforge.core.budget import BudgetManager
    from crewforge.core.orchestrator import NetworkRunner
    from crewforge.core.planner import DocumentPlan
    from crewforge.core.retrieval import ReferenceDocument
    from crewforge.core.reviewer import DocumentReview
    from crewforge.core.synthesis import DocumentAnswerAudit
    from crewforge.core.worker import DocumentReading
    from crewforge.storage.database import Database
    from tests.fake_provider import FakeProvider, with_document_audit_quotes

    settings = CrewForgeSettings(_env_file=None, db_path=tmp_path / "documents.sqlite",
                                 enable_v7_collaboration=True, enable_compact_construction=True,
                                 max_retries=0, document_worker_max_partitions=1)
    db = Database(settings.db_path)
    await db.initialize()
    left = "The west parcel may be handed over because its authorization is signed."
    right = "The east parcel must wait for a signed authorization."
    review_round = 0

    def handler(prompt, model):
        nonlocal review_round
        if model is DocumentPlan:
            return {"deliverables": ["Decide on west parcel", "Decide on east parcel"]}
        if model is DocumentReading:
            ctx = json.loads(prompt)
            is_repair = "missing_parts" in ctx
            assert ("deliv_1" in ctx["deliverables"]) is not is_repair
            index = 3 if is_repair else 2
            return {"findings": [{
                "answer": right if is_repair else left, "passage_numbers": [1, index],
                "deliverable_refs": ["deliv_2" if is_repair else "deliv_1"],
            }]}
        if model is DocumentReview:
            review_round += 1
            ctx = json.loads(prompt)
            expected = left if review_round == 1 else right
            assert len(ctx["records"]) == 2
            checks = []
            for claim in ctx["claims"]:
                is_conclusion = bool(claim["deliverables"])
                if is_conclusion:
                    assert claim["finding"] == expected
                    assert len(claim["premises"]) == 2
                approved = not is_conclusion or review_round == 1 or accept_recovery
                checks.append({"claim": claim["claim"], "supported": approved,
                               "covers": claim["deliverables"] if approved else []})
            return {"checks": checks}
        assert model is DocumentAnswerAudit
        answer = json.loads(prompt)["answer"]
        assert [c["text"] for c in answer] == ([left, right] if accept_recovery else [left])
        return {"safe": True, "complete": accept_recovery,
                "covered_deliverable_ids": ["deliv_1", "deliv_2"] if accept_recovery
                else ["deliv_1"], "reason": "Checked against both records."}

    try:
        runner = NetworkRunner(provider=FakeProvider(handler=with_document_audit_quotes(handler)), database=db,
                               budget_manager=BudgetManager(db, settings), settings=settings)
        answer = await runner.run(
            "Use only the attached records. Can the west and east parcels be handed over?",
            reference_documents=[
                ReferenceDocument(doc_id="doc_1", source_ref="doc_1", title="Policy",
                                  content="Handover requires a signed authorization."),
                ReferenceDocument(doc_id="doc_2", source_ref="doc_2", title="Register",
                                  content="The west authorization is signed. The east is a draft."),
            ],
        )
        assert review_round == (2 if accept_recovery else 3)
        assert answer.verification.answer_complete is accept_recovery
        assert left in answer.answer
        assert (right in answer.answer) is accept_recovery
        trace = await db.get_run_trace(answer.run_id)
        assert len(trace.plan.agents) == 1
        assert sum(e.payload.get("operation") == "document_atom_repair"
                   for e in trace.events if e.event_type == "model_call_completed") == 1
    finally:
        await db.close()
