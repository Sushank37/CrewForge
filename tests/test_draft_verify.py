"""Offline regressions for the selectable draft-first path."""

import asyncio
import json
from pathlib import Path

import pytest

from crewforge.config import CrewForgeSettings
from crewforge.core.budget import BudgetManager
from crewforge.core.draft_arithmetic import normalize_draft_arithmetic
from crewforge.core.draft_verify import (
    DraftAtom,
    DraftOutput,
    DraftRepair,
    DraftReview,
    DraftVerifyPipeline,
)
from crewforge.core.executor import ModelExecutor
from crewforge.core.ledger import ClaimLedger
from crewforge.core.orchestrator import NetworkRunner
from crewforge.core.retrieval import ReferenceDocument
from crewforge.providers.base import (
    ProviderConnectionError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from crewforge.schemas import ArithmeticRequest
from crewforge.storage.database import Database
from crewforge.tools.arithmetic import DeterministicArithmeticTool
from tests.fake_provider import FakeProvider


class DraftExtraction:
    """Sentinel for translating old scripted fixtures at the test boundary."""


def claims_first_fixture(handler):
    """Pack previously separate scripted draft and extraction outputs into one response."""
    def scripted(prompt, schema):
        response = handler(prompt, schema)
        if not isinstance(response, dict):
            return response
        if schema is DraftOutput and "answer" in response:
            claims = handler(json.dumps({"sections": [response["answer"]]}), DraftExtraction)
            return {"claims": claims["claims"], "requirements": response["requirements"]}
        if schema is DraftRepair and any("claim_class" not in p for p in response["changes"]):
            patches = response["changes"]
            claims = handler(
                json.dumps({"sections": [p["text"] for p in patches]}), DraftExtraction,
            )
            edits = {p["text"]: p.get("replaces") for p in patches}
            return {"changes": [{**claim, "replaces": edits.get(claim["text"])}
                                for claim in claims["claims"]]}
        return response
    return scripted


async def run_case(tmp_path, handler, prompt, docs=(), *, provider=None, **kwargs):
    kwargs.setdefault("draft_verify_strategy", "claims_first")
    settings = CrewForgeSettings(
        _env_file=None, db_path=tmp_path / "draft.sqlite", enable_draft_verify=True,
        max_retries=0, **kwargs,
    )
    database = Database(settings.db_path)
    try:
        await database.initialize()
        runner = NetworkRunner(
            provider=provider or FakeProvider(handler=claims_first_fixture(handler)),
            database=database,
            budget_manager=BudgetManager(database, settings), settings=settings,
        )
        result = await runner.run(prompt, reference_documents=list(docs))
        return result, await database.get_run_trace(result.run_id)
    finally:
        await database.close()


def approval(index, text, ref="deliv_1"):
    return {"index": index, "verdict": "supported", "reason": "Independently checked.",
            "coverage": [{"requirement": ref, "quote": text}]}


@pytest.mark.asyncio
async def test_draft_verifies_example_and_repairs_missing_quote_only(tmp_path):
    rule = "Average the guess and the radicand divided by the guess."
    wrong = "Example: For 9 with a guess of 2, the next estimate is 4."
    good = "Example: For 9 with a guess of 2, the next estimate is 3.25."
    seen = []

    def handler(prompt, schema):
        context = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": f"{rule}\n{wrong}", "requirements": ["Give rule", "Show example"]}
        if schema is DraftExtraction:
            claims = []
            if rule in context["sections"][0]:
                claims.append({"text": rule, "claim_class": "record_grounded",
                               "passages": [0, 19], "quote": "An irrelevant quote."})
            text = good if good in context["sections"][0] else wrong
            claims.append({"text": text, "claim_class": "record_grounded",
                           "passages": [0, 19], "quote": "An irrelevant quote.",
                           "computation": {
                "expression": "avg(guess,n/guess)",
                "variable_bindings": [
                    {"name": "guess", "value": 2, "provenance_ref": "illustrative"},
                    {"name": "n", "value": 9, "provenance_ref": "illustrative"},
                ],
                "proposed_result": "3.25" if text == good else "4",
            }})
            return {"claims": claims}
        if schema is DraftReview:
            assert "sections" not in context and "answer" not in context
            for claim in context["claims"]:
                assert claim["passages"] == [] and claim["quote"] is None
                seen.append(claim["text"])
                if claim["text"] == wrong:
                    assert "arithmetic" in claim["checker_diagnostic"]
            return {"checks": [
                approval(c["index"], c["text"], "deliv_1" if c["text"] == rule else "deliv_2")
                for c in context["claims"]
            ]}
        assert schema is DraftRepair
        assert not context["failed_claims"]
        assert "deliv_2" in context["open_requirements"] and rule not in prompt
        assert wrong not in prompt
        return {"changes": [{"replaces": None, "text": good}]}

    result, trace = await run_case(tmp_path, handler, "Explain Newton's method with an example.")
    assert result.verification is not None, result.error
    assert result.status.value == "completed"
    assert rule in result.answer and good in result.answer and wrong not in result.answer
    assert seen == [rule, wrong, good]
    assert any(e.event_type == "draft_checker_fault" for e in trace.events)
    summary = next(e.payload for e in trace.events if e.event_type == "draft_verify_summary")
    assert summary["claims_by_class"] == {"general_knowledge": 1, "computed": 2}
    assert summary["repair_loops"] == 1 and summary["reviewer_verdicts"] == {"supported": 3}
    assert [r.computed_result for r in trace.tool_executions] == ["3.25", "3.25"]
    assert result.usage.model_calls == 4


@pytest.mark.asyncio
async def test_draft_record_faults_and_scoped_conflicts(tmp_path):
    valid = "Mira signed the current release."
    wrong_source = "Ivo authorized the current release."
    superseded = "The earlier authorization still applies."
    off_scope = "Rin signed the current release."
    pronoun = "She signed the current release."
    fragment = "The current rule applies when the."
    texts = [valid, wrong_source, superseded, off_scope, pronoun, fragment]
    numbered = [2, 1, 1, 3, 2, 1]
    quotes = [
        valid, "Ivo authorized the current release.", "The earlier release was superseded.",
        "Rin signed a separate release.", valid, "The earlier release was superseded.",
    ]
    calls = []

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": "\n".join(texts), "requirements": ["Name who signed"]}
        if schema is DraftExtraction:
            return {"claims": [
                {"text": text, "claim_class": "record_grounded", "passages": [ref], "quote": quote}
                for text, ref, quote in zip(texts, numbered, quotes, strict=True)
            ] + [{"text": valid}]}
        if schema is DraftReview:
            rows = ctx["claims"]
            calls.append([c["text"] for c in rows])
            if len(rows) == 1:
                assert rows[0]["index"] == 1 and rows[0]["text"] == valid
                return {"checks": [approval(1, valid)]}
            assert [c["text"] for c in rows] == [valid, superseded, off_scope, pronoun, fragment]
            assert all(r["deterministic_outcome"] == "unverifiable" for r in rows[3:])
            statuses = [
                approval(1, valid),
                {"index": 1, "verdict": "unsupported", "reason": "Conflicting duplicate."},
                {"index": 2, "verdict": "contradicted", "reason": "Superseded authorization."},
                {"index": 3, "verdict": "unsupported", "reason": "Wrong release scope."},
                {"index": 4, "verdict": "unsupported", "reason": "No pronoun in the records."},
                {"index": 5, "verdict": "unsupported", "reason": "Incomplete proposition."},
                {"index": 100, "verdict": "supported", "reason": "Invalid index."},
            ]
            return {"checks": statuses}
        assert schema is DraftRepair
        assert len(ctx["failed_claims"]) == 5
        return {"changes": []}

    docs = [ReferenceDocument(doc_id="doc_1", source_ref="doc_1", title="Register",
                              content="The earlier release was superseded. "
                                      "Mira signed the current release. "
                                      "Rin signed a separate release.")]
    result, trace = await run_case(tmp_path, handler, "Use the register. Name who signed.", docs)
    assert calls == [[valid, superseded, off_scope, pronoun, fragment], [valid]]
    assert result.status.value == "completed" and valid in result.answer
    assert all(text not in result.answer for text in texts[1:])
    assert len([v for v in trace.review_verdicts if v.decision.value != "approve"]) == 5
    assert trace.honesty_gate.passed
    assert any(e.payload.get("raw_output") for e in trace.events
               if e.event_type == "draft_review_recorded")


@pytest.mark.asyncio
async def test_draft_rejects_live_fare_and_missing_quote(tmp_path):
    bad = "Flight AX123 costs $289 tomorrow."
    good = "Current fares cannot be verified without live listings."

    def handler(prompt, schema):
        if schema is DraftOutput:
            return {"answer": f"{bad}\n{good}", "requirements": ["Explain availability"]}
        if schema is DraftExtraction:
            return {"claims": [
                {"text": bad, "claim_class": "live_data"},
                {"text": good, "claim_class": "general_knowledge"},
            ]}
        if schema is DraftReview:
            claims = json.loads(prompt)["claims"]
            assert [c["text"] for c in claims] == [good, bad]
            return {"checks": [approval(1, "This coverage text is absent from the draft."),
                               approval(2, bad)]}
        assert schema is DraftRepair
        assert json.loads(prompt)["open_requirements"] == {"deliv_1": "Explain availability"}
        return {"changes": []}

    result, trace = await run_case(tmp_path, handler, "What flight is cheapest tomorrow?")
    assert result.status.value == "partial"
    assert good in result.answer and bad not in result.answer
    assert any("Live data" in v.rationale for v in trace.review_verdicts)


@pytest.mark.asyncio
async def test_draft_review_ladder_does_not_consume_other_chunk(tmp_path):
    statements = [f"Proposition {i} has its own independent proof." for i in range(11)]
    call_sizes = []

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": "\n".join(statements),
                    "requirements": ["Report the final proposition"]}
        if schema is DraftExtraction:
            return {"claims": [
                {"text": text, "claim_class": "general_knowledge"} for text in statements
            ]}
        if schema is DraftReview:
            call_sizes.append(len(ctx["claims"]))
            if len(ctx["claims"]) == 10:
                return ProviderResponseError(
                    "Output limit", code="truncated_response", provider="fake", model="fake-model",
                )
            return {"checks": [approval(1, statements[-1])]}
        assert schema is DraftRepair
        return {"changes": []}

    result, trace = await run_case(
        tmp_path, handler, "Report the final proposition", draft_review_max_output_tokens=100,
        structured_recovery_max_output_tokens=400,
    )
    assert sorted(call_sizes) == [1, 10, 10]
    assert statements[-1] in result.answer and statements[0] not in result.answer
    assert result.usage.model_calls <= 16
    assert len([v for v in trace.review_verdicts if v.decision.value == "unresolved"]) == 10


@pytest.mark.asyncio
async def test_replay_all_recorded_paid_extractor_and_repair_artifacts(tmp_path):
    path = Path(__file__).parent / "fixtures" / "draft_verify_sqrt_replay.json"
    archived = json.loads(path.read_text())
    settings = CrewForgeSettings(_env_file=None, db_path=tmp_path / "replay.sqlite")
    db = Database(settings.db_path)
    retained = repairs = 0
    try:
        await db.initialize()
        await db.create_run("replay", "network", "Explain square-root calculation.",
                            settings.to_run_config())
        pipeline = DraftVerifyPipeline(
            executor=ModelExecutor(provider=FakeProvider(), database=db, settings=settings,
                                   budget_manager=BudgetManager(db, settings)),
            database=db, ledger=ClaimLedger(db),
        )
        for run in archived["runs"]:
            assert run["draft"].strip()
            for patches in run["repair_proposals"]:
                typed = [{**p, "claim_class": "general_knowledge"} for p in patches]
                output = DraftRepair.model_validate({"changes": typed})
                assert [{"replaces": p.replaces, "text": p.text}
                        for p in output.changes] == patches[:10]
                repairs += 1
            for batch in run["extractions"]:
                assert batch["proposed_count"] >= len(batch["retained"])
                for row in batch["retained"]:
                    assert row["historical_failure"] == "A numbered passage does not exist."
                    atom = DraftAtom.model_validate({
                        **row, "passages": [0, 27], "quote": "Unavailable historical citation.",
                    })
                    result = await pipeline._check(
                        "replay", "lead", None, "", atom, [], (retained, 0, 0), row["text"],
                    )
                    assert result.failure != row["historical_failure"]
                    assert result.atom.passages == [] and result.atom.quote is None
                    assert result.atom.claim_class != "record_grounded"
                    retained += 1
    finally:
        await db.close()
    assert (retained, repairs) == (97, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, None])
async def test_every_draft_stage_retries_transient_errors_once(tmp_path, status):
    claim = "The original statement is verified."
    add = "A second verified proposition fills the gap."
    attempts = {}

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        key = (schema, tuple(c["text"] for c in ctx.get("claims", [])))
        attempts[key] = attempts.get(key, 0) + 1
        if attempts[key] == 1:
            if status is None:
                return ProviderTimeoutError("Timed out.", provider="fake", model="m")
            return ProviderError("Transient HTTP response.", code="api_error", status_code=status,
                                 provider="fake", model="m")
        if schema is DraftOutput:
            return {"claims": [{"text": claim, "claim_class": "general_knowledge"}],
                    "requirements": ["Give the claim", "Fill the gap"]}
        if schema is DraftRepair:
            return {"changes": [{"text": add, "claim_class": "general_knowledge"}]}
        assert schema is DraftReview
        text = ctx["claims"][0]["text"]
        return {"checks": [approval(1, text, "deliv_1" if text == claim else "deliv_2")]}

    result, trace = await run_case(tmp_path, handler, "Give both verified results.")
    retries = [e.payload["operation"] for e in trace.events
               if e.event_type == "draft_transient_retry"]
    assert {"draft_answer", "draft_review", "draft_repair"} == set(retries)
    assert result.usage.model_calls <= 16
    assert result.status.value == "completed"
    assert claim in result.answer and add in result.answer


@pytest.mark.parametrize(("expression", "values", "proposed"), [
    ("result × result", {"result": "5"}, "25"),
    ("result x result", {"result": "5"}, "25"),
    ("x x result", {"x": "2", "result": "5"}, "10"),
    ("(x + number ÷ x) ÷ divisor", {"x": "3", "number": "10", "divisor": "2"}, "19/6"),
    ("(x + number ÷ x) ÷ divisor",
     {"x": "3", "number": "10", "divisor": "2"}, "19/6 ≈ 3.166667"),
    ("(x + number ÷ x) ÷ divisor",
     {"x": "19/6", "number": "10", "divisor": "2"}, "721/228"),
    ("total − difference ≈ 1,000", {"total": "1,050", "difference": "50"}, "1,000"),
    ("rate * subtotal", {"rate": "10％", "subtotal": "1,500"}, "150"),
    ("1,500 − 500", {"full": "1,500", "part": "500"}, "1000"),
])
def test_replay_paid_arithmetic_notation(expression, values, proposed):
    request = ArithmeticRequest(
        expression=expression, variables=values, proposed_result=proposed,
    )
    normalized = normalize_draft_arithmetic(request)
    record = DeterministicArithmeticTool.evaluate(
        run_id="run", actor="tester", request=normalized,
    )
    assert record.success and record.matches_proposed is True, record.error


def test_notation_preserves_function_arguments_modulo_and_inconsistent_approximation():
    for text in ("avg(1,234)", "10 % -3", "a≈9"):
        request = ArithmeticRequest(expression=text, proposed_result="1")
        assert normalize_draft_arithmetic(request).expression == text
    request = ArithmeticRequest(expression="rate", proposed_result="19/6 ≈ 3.9")
    assert normalize_draft_arithmetic(request).proposed_result == "19/6 ≈ 3.9"


@pytest.mark.asyncio
async def test_unparseable_calculation_reaches_reviewer_without_weakening_release(tmp_path):
    method = "Average the positive guess with the number divided by the guess."
    no_parse = "Example: For 10 and a starting guess of 3, the next guess is 19/6."
    fraction = "Example: For 10 and a guess of 3, the updated estimate is 19/6 ≈ 3.166667."
    reviewed = []

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": f"{method}\n{no_parse}\n{fraction}",
                    "requirements": ["Give an averaging method and demonstrate it"]}
        if schema is DraftExtraction:
            return {"claims": [{"text": method, "claim_class": "general_knowledge"}, *[
                {"text": text, "claim_class": "computed", "computation": {
                    "expression": expression, "variable_bindings": [
                        {"name": "guess", "value": "3", "provenance_ref": "illustrative"},
                        {"name": "number", "value": "10", "provenance_ref": "illustrative"},
                    ], "proposed_result": "19/6 ≈ 3.166667",
                }} for text, expression in (
                    (no_parse, "bad syntax!"), (fraction, "avg(guess, number ÷ guess)"),
                )
            ]]}
        if schema is DraftReview:
            reviewed.extend(ctx["claims"])
            return {"checks": [approval(c["index"], c["text"]) for c in ctx["claims"]]}
        assert schema is DraftRepair
        return {"changes": []}

    result, trace = await run_case(
        tmp_path, handler, "Describe Newton averaging.", draft_verify_mode="strict",
    )
    states = {c["text"]: c["deterministic_outcome"] for c in reviewed}
    assert states == {method: "unverifiable", no_parse: "unverifiable", fraction: "verified"}
    assert method in result.answer and fraction in result.answer and no_parse not in result.answer
    claims = {c.claim_id: c.statement for c in trace.claims}
    verdict, = [v for v in trace.review_verdicts if claims[v.claim_id] == no_parse]
    assert verdict.decision.value == "unresolved"
    assert "release requires verified evidence or arithmetic" in verdict.rationale


@pytest.mark.asyncio
async def test_how_to_checklist_prevents_false_completion_when_example_is_omitted(tmp_path):
    method = "Divide each observation by the reference value."
    stop = "Check that the reference value maps to one before using the results."

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            assert len(ctx["mandatory_checklist"]) == 3
            return {"answer": f"{method}\n{stop}", "requirements": ["Explain normalization."]}
        if schema is DraftExtraction:
            return {"claims": [
                {"text": text, "claim_class": "general_knowledge"} for text in (method, stop)
            ]}
        if schema is DraftReview:
            mark = approval(1, method)
            mark["coverage"].extend([
                {"requirement": "deliv_2", "quote": "An example absent from all released text."},
                {"requirement": "deliv_4", "quote": method},
            ])
            return {"checks": [mark, approval(2, stop, "deliv_3")]}
        assert schema is DraftRepair
        assert set(ctx["open_requirements"]) == {"deliv_2"}
        assert ctx["verified_method"] == [method]
        return {"changes": []}

    result, trace = await run_case(tmp_path, handler, "How can I normalize measurements?")
    assert result.status.value == "partial"
    assert result.verification.answer_complete is False
    assert method in result.answer and stop in result.answer
    summary = next(e.payload for e in trace.events if e.event_type == "draft_verify_summary")
    assert summary["draft_checklist"] == ["Explain normalization."]
    assert len(summary["mandatory_checklist"]) == 3
    method_item, example_item, check_item, _ = summary["checklist"]
    assert [q["quote"] for q in method_item["verified_quotes"]] == [method]
    assert example_item["verified_quotes"] == []
    assert [q["quote"] for q in check_item["verified_quotes"]] == [stop]
    assert summary["open_requirements"] == [example_item["requirement"]]
    assert summary["deterministic_outcomes"] == {"verified": 0, "disproved": 0, "unverifiable": 2}


@pytest.mark.asyncio
async def test_review_rejects_real_run_five_per_step_guarantee(tmp_path):
    false = "This gives a better estimate: new x = (x + original number ÷ x) ÷ 2."
    correction = (
        "After the first step the estimate is at least the true root, "
        "and later estimates decrease unless already exact."
    )
    method = (
        "For a positive number, start with a positive guess and average it "
        "with the number divided by that guess."
    )
    initial = True

    def handler(prompt, schema):
        nonlocal initial
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": f"{method}\n{false}", "requirements": ["Give an update rule."]}
        if schema is DraftExtraction:
            texts = (method, false) if initial else (correction,)
            return {"claims": [
                {"text": text, "claim_class": "general_knowledge"} for text in texts
            ]}
        if schema is DraftReview:
            instruction = provider.calls[-1]["system_prompt"]
            assert "Check every assertion" in instruction and "first step" in instruction
            if initial:
                return {"checks": [approval(1, method), {
                    "index": 2, "verdict": "contradicted",
                    "reason": "The update is correct; the first step can increase error: "
                              "n=4 and x=0.1 gives 20.05.",
                }]}
            return {"checks": [approval(1, correction)]}
        assert schema is DraftRepair
        claim, = ctx["failed_claims"]
        assert claim["claim"] == false and "increase error" in claim["reason"]
        initial = False
        return {"changes": [{"replaces": claim["id"], "text": correction}]}

    provider = FakeProvider(handler=claims_first_fixture(handler))
    result, trace = await run_case(
        tmp_path, handler, "Describe the update rule.", provider=provider,
    )
    assert false not in result.answer and correction in result.answer
    assert result.status.value == "completed"
    verdict, = [v for v in trace.review_verdicts if v.decision.value == "reject"]
    assert "first step can increase error" in verdict.rationale


def test_explicit_approximation_rounds_only_an_illustrative_calculation():
    request = ArithmeticRequest(
        expression="avg(guess, number ÷ guess) ≈ 3.17", proposed_result="3.17",
        variable_bindings=[
            {"name": "guess", "value": 3, "provenance_ref": "illustrative"},
            {"name": "number", "value": 10, "provenance_ref": "illustrative"},
        ],
    )
    text = "Example: For 10 and a guess of 3, the next estimate is ≈ 3.17."
    normalized = normalize_draft_arithmetic(request, statement=text)
    record = DeterministicArithmeticTool.evaluate(
        run_id="example", actor="test", request=normalized,
    )
    assert record.success and record.inputs_grounded and record.matches_proposed is True
    assert record.computed_result == "3.17"


def test_replay_every_archived_arithmetic_parser_failure():
    path = Path(__file__).parent / "fixtures" / "draft_verify_arithmetic_notation.json"
    rows = json.loads(path.read_text())
    assert len(rows) == 23 and len({row["run"] for row in rows}) == 5
    decoded = []
    for row in rows:
        request = ArithmeticRequest.model_validate(row)
        original = DeterministicArithmeticTool.evaluate(run_id="original", actor="test",
                                                        request=request)
        assert not original.success
        normalized = normalize_draft_arithmetic(request, statement=row["statement"])
        current = DeterministicArithmeticTool.evaluate(run_id="replay", actor="test",
                                                       request=normalized)
        if current.success:
            decoded.append(current.matches_proposed)
    assert len(decoded) >= 12 and all(decoded)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["strict", "advisory"])
async def test_mode_preserves_disproof_and_allows_reviewed_examples(tmp_path, mode):
    method = "Group the values and multiply to get the total."
    example = "Example: Three rows of 5 have 15 items."
    wrong = "Example: Three rows of 5 have 16 items."
    empirical = "The building has 31 seats after expansion."

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": "\n".join((method, example, wrong, empirical)),
                    "requirements": ["Explain the method", "Demonstrate it"]}
        if schema is DraftExtraction:
            return {"claims": [
                {"text": method, "claim_class": "general_knowledge"},
                {"text": example, "claim_class": "computed",
                 "computation": {"expression": "3 rows times five", "proposed_result": "15"}},
                {"text": wrong, "claim_class": "computed", "computation": {
                    "expression": "rows * per_row", "proposed_result": "16",
                    "variable_bindings": [
                        {"name": "rows", "value": 3, "provenance_ref": "illustrative"},
                        {"name": "per_row", "value": 5, "provenance_ref": "illustrative"},
                    ],
                }},
                {"text": empirical, "claim_class": "computed"},
            ]}
        if schema is DraftReview:
            claims = ctx["claims"]
            assert wrong not in [c["text"] for c in claims]
            checks = []
            for c in claims:
                verdict = approval(c["index"], c["text"],
                                   "deliv_1" if c["text"] == method else "deliv_2")
                if c["text"] == example:
                    assert c["deterministic_outcome"] == "unverifiable"
                    verdict["reason"] = "The invented example is correct because 3 times 5 is 15."
                checks.append(verdict)
            return {"checks": checks}
        assert schema is DraftRepair
        return {"changes": []}

    result, trace = await run_case(
        tmp_path, handler, "Describe the method.", draft_verify_mode=mode,
    )
    assert method in result.answer and wrong not in result.answer and empirical not in result.answer
    assert (example in result.answer) == (mode == "advisory")
    assert result.status.value == ("completed" if mode == "advisory" else "partial")
    summary = next(e.payload for e in trace.events if e.event_type == "draft_verify_summary")
    assert summary["verification_mode"] == mode
    assert summary["deterministic_outcomes"]["disproved"] == 1


def test_config_defaults_to_advisory_and_accepts_strict_override(monkeypatch):
    monkeypatch.delenv("CREWFORGE_DRAFT_VERIFY_MODE", raising=False)
    assert CrewForgeSettings(_env_file=None).draft_verify_mode == "advisory"
    monkeypatch.setenv("CREWFORGE_DRAFT_VERIFY_MODE", "strict")
    assert CrewForgeSettings(_env_file=None).draft_verify_mode == "strict"


@pytest.mark.asyncio
async def test_advisory_checks_grounded_approximation_again_at_the_gate(tmp_path):
    text = "The share per container is about 3.17 liters."

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return {"answer": text, "requirements": ["Give the share per container"]}
        if schema is DraftExtraction:
            return {"claims": [{"text": text, "claim_class": "computed", "computation": {
                "expression": "total / containers", "proposed_result": "3.17",
                "variable_bindings": [
                    {"name": "total", "value": 19, "provenance_ref": "user_prompt"},
                    {"name": "containers", "value": 6, "provenance_ref": "user_prompt"},
                ],
            }}]}
        if schema is DraftReview:
            c, = ctx["claims"]
            assert c["deterministic_outcome"] == "unverifiable"
            verdict = approval(1, text)
            verdict["reason"] = "The supplied 19 divided by 6 rounds to 3.17."
            return {"checks": [verdict]}
        assert schema is DraftRepair
        return {"changes": []}

    result, trace = await run_case(
        tmp_path, handler, "Divide 19 liters evenly into 6 containers.",
        draft_verify_mode="advisory",
    )
    assert trace.tool_executions[0].inputs_grounded
    assert trace.tool_executions[0].matches_proposed is False
    assert text in result.answer and result.status.value == "completed"
    assert trace.review_verdicts[0].review_dimension == "draft_recomputed_approximation"


def general(text):
    return {"text": text, "claim_class": "general_knowledge"}


@pytest.mark.asyncio
async def test_claims_first_keeps_order_and_isolates_invalid_rows(tmp_path):
    first = "Keep the first complete statement."
    second = "Keep the second complete statement."
    fragment = "An incomplete sentence that ends when the"
    untyped = "A missing class cannot invalidate the batch."

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return json.dumps({"claims": [
                general(first), general(fragment), general(first), {"text": untyped},
                general(second),
            ], "requirements": ["Report both valid statements"]})
        if schema is DraftReview:
            assert [c["text"] for c in ctx["claims"]] == [first, fragment, second]
            return {"checks": [approval(c["index"], c["text"]) for c in ctx["claims"]]}
        assert schema is DraftRepair
        return {"changes": []}

    result, trace = await run_case(tmp_path, handler, "Report the statements.")
    assert result.answer.index(first) < result.answer.index(second)
    assert result.answer.count(first) == 1
    assert fragment not in result.answer and untyped not in result.answer
    assert result.usage.model_calls == 3
    stage = next(e for e in trace.events if e.event_type == "draft_answer_written")
    assert untyped in stage.payload["raw_output"]
    assert not any(e.payload.get("operation") == "draft_extract" for e in trace.events)


@pytest.mark.asyncio
async def test_verify_chunks_run_concurrently_and_timeout_isolated(tmp_path):
    first = [f"Statement {i} belongs to the interrupted chunk." for i in range(10)]
    independent = "The independently verified conclusion remains available."
    second_started = asyncio.Event()
    attempted = 0

    def handler(prompt, schema):
        ctx = json.loads(prompt)
        if schema is DraftOutput:
            return {"claims": [general(text) for text in (*first, independent)],
                    "requirements": ["Report the independent conclusion", "Check the first group"]}
        if schema is DraftReview:
            assert ctx["claims"][0]["text"] == independent
            return {"checks": [approval(1, independent)]}
        assert schema is DraftRepair
        return {"changes": []}

    class ParallelProvider(FakeProvider):
        async def generate_structured(self, prompt, response_model, **kwargs):
            nonlocal attempted
            if response_model is DraftReview:
                claims = json.loads(prompt)["claims"]
                if claims[0]["text"] in first:
                    attempted += 1
                    await asyncio.wait_for(second_started.wait(), timeout=2)
                    raise ProviderTimeoutError("Only the first chunk timed out.",
                                               provider="fake", model="m")
                second_started.set()
            return await super().generate_structured(prompt, response_model, **kwargs)

    result, trace = await run_case(
        tmp_path, handler, "Report findings.", provider=ParallelProvider(handler=handler),
        max_concurrency=2,
    )
    assert attempted == 2 and second_started.is_set()
    assert independent in result.answer and first[0] not in result.answer
    assert result.status.value == "partial"
    assert any("Only the first chunk" in message for message in result.missing_information)
    assert len([v for v in trace.review_verdicts if v.decision.value == "unresolved"]) == 10


@pytest.mark.asyncio
async def test_connection_error_in_repair_preserves_verified_claim_and_reserve(tmp_path):
    text = "The confirmed part of the answer remains available."
    repairs = 0

    def handler(prompt, schema):
        if schema is DraftOutput:
            return {"claims": [general(text)],
                    "requirements": ["Give the confirmed part", "Add detail"]}
        if schema is DraftReview:
            return {"checks": [approval(1, text)]}
        assert schema is DraftRepair
        nonlocal repairs
        repairs += 1
        return ProviderConnectionError("Repair transport disconnected.", provider="fake", model="m")

    result, trace = await run_case(tmp_path, handler, "Give the confirmed part and add detail.")
    assert repairs == 2
    assert result.status.value == "partial" and text in result.answer
    assert any("Repair transport disconnected" in reason for reason in result.missing_information)
    assert result.usage.model_calls == 4
    assert any(e.event_type == "draft_transient_retry" for e in trace.events)


@pytest.mark.asyncio
async def test_rounded_equality_is_rewritten_before_independent_review(tmp_path):
    initial = "Example: For 10 and an estimate of 3, the update (3 + 10/3) / 2 = 3.1667."
    corrected = initial.replace(" = ", " ≈ ")

    def handler(prompt, schema):
        if schema is DraftOutput:
            return {"requirements": ["Show the estimate"], "claims": [{
                "text": initial, "claim_class": "computed", "computation": {
                    "expression": "(guess + number / guess) / divisor",
                    "proposed_result": "3.1667",
                    "variable_bindings": [
                        {"name": "guess", "value": 3, "provenance_ref": "illustrative"},
                        {"name": "number", "value": 10, "provenance_ref": "illustrative"},
                        {"name": "divisor", "value": 2, "provenance_ref": "illustrative"},
                    ],
                },
            }]}
        assert schema is DraftReview
        atom, = json.loads(prompt)["claims"]
        assert atom["text"] == corrected and atom["deterministic_outcome"] == "verified"
        return {"checks": [approval(1, corrected)]}

    result, trace = await run_case(tmp_path, handler, "Show the updated estimate.",
                                   draft_verify_mode="strict")
    assert corrected in result.answer and initial not in result.answer, result.error
    assert result.status.value == "completed" and result.usage.model_calls == 2
    assert any(e.event_type == "draft_rounding_rewritten" for e in trace.events)


@pytest.mark.asyncio
async def test_replay_advisory_reviews_without_inventing_definitions(tmp_path):
    path = Path(__file__).parent / "fixtures" / "draft_verify_advisory_reviewer_replay.json"
    records = json.loads(path.read_text())
    by_run = {item["run"]: item for item in records}
    for item in records:
        assert item["draft"]
        past, _ = DraftReview.model_validate_json(item["raw_review"]).reconcile(
            {item["claim_index"]}
        )
        assert past[item["claim_index"]].verdict == (
            "supported" if item["run"] == 4 else "contradicted"
        )
        for raw in item["raw_repairs"]:
            # Historical repairs were prose fields. Only supply the new shape in the replay.
            patches = json.loads(raw)["changes"]
            typed = [{**patch, "claim_class": "general_knowledge"} for patch in patches]
            repaired = DraftRepair.model_validate({"changes": typed})
            assert [patch.text for patch in repaired.changes] == [p["text"] for p in patches[:10]]

    missing_symbol = by_run[4]["claim"]
    generic_method = by_run[2]["claim"]

    def handler(prompt, schema):
        if schema is DraftOutput:
            return {"claims": [general(missing_symbol), general(generic_method)],
                    "requirements": ["Explain the general method."]}
        if schema is DraftReview:
            instruction = provider.calls[-1]["system_prompt"]
            assert "Do not supply missing definitions" in instruction
            assert "omitted condition is not grounds for rejection" in instruction
            assert [c["text"] for c in json.loads(prompt)["claims"]] == [
                missing_symbol, generic_method,
            ]
            return {"checks": [
                {"index": 1, "verdict": "unsupported",
                 "reason": "The claim never defines y; do not supply it."},
                approval(2, generic_method),
            ]}
        assert schema is DraftRepair
        return {"changes": []}

    provider = FakeProvider(handler=handler)
    result, trace = await run_case(
        tmp_path, handler, "Explain the general method.", provider=provider,
    )
    assert missing_symbol not in result.answer and generic_method in result.answer
    assert result.usage.model_calls == 3
    assert any("never defines y" in v.rationale for v in trace.review_verdicts)


@pytest.mark.asyncio
async def test_no_repair_spends_reserved_review_call(tmp_path):
    text = "The first independently checked conclusion remains."

    def handler(prompt, schema):
        if schema is DraftOutput:
            return {"claims": [general(text)], "requirements": ["Give the first conclusion",
                                                                 "Give a second conclusion"]}
        assert schema is DraftReview
        return {"checks": [approval(1, text)]}

    result, trace = await run_case(
        tmp_path, handler, "Give both conclusions.", draft_verify_max_calls=2,
    )
    assert result.status.value == "partial" and text in result.answer
    assert result.usage.model_calls == 2
    assert any("reserved for verification" in item for item in result.missing_information)
    assert not any(e.event_type == "draft_repair_proposed" for e in trace.events)
