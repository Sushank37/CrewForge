from unittest.mock import AsyncMock

import pytest

from crewforge.comparison import check_text, summarize
from crewforge.public_mcp_service import PublicJobManager


def pair(team="2 + 2 = 4.", single="2 + 2 = 4.", *, changes=(), objections=(), faster=False):
    base = {"prompt": "Find the total.", "events": [], "claims": []}

    def result(text, ms):
        return {
            "answer": text,
            "latency_ms": ms,
            "usage": {"model_calls": 1, "actual_cost_usd": 0.001, "usage_reported": True},
        }

    first = {
        **base,
        "mode": "network",
        "result": result(team, 100),
        "claims": [{"claim_id": "c", "version": 1, "statement": item} for item in objections],
        "review_verdicts": [
            {
                "claim_id": "c",
                "claim_version": 1,
                "decision": "reject",
                "rationale": "Incorrect sum.",
                "review_dimension": "draft_deterministic",
            }
            for _ in objections
        ],
        "events": [
            {"event_type": kind, "payload": data}
            for kind, data in [
                ("draft_answer_written", {"draft": next(iter(objections), team)}),
                ("draft_claims_checked", {"claims": [{"id": "c"}]}),
                ("draft_review_recorded", {"claims": ["c"]}),
                ("draft_release_diff", {"changes": list(changes)}),
            ]
        ],
    }
    return first, {**base, "mode": "baseline", "result": result(single, 50 if faster else 100)}


def test_repair_and_same_defect_in_actual_single_answer():
    change = {"change": "repaired", "before": "2 + 2 = 5.", "after": "2 + 2 = 4."}
    a, b = pair(single=change["before"], changes=[change], objections=[change["before"]])
    out = summarize(a, b, {})
    assert (
        out["verdict"] == "team" and out["single_checks"]["findings"][0]["text"] == change["before"]
    )
    assert (
        out["team_marks"] == [change["after"]]
        and out["objections"][0]["reason"] == "Incorrect sum."
    )
    b["result"]["answer"] = change["after"]
    out = summarize(a, b, {})
    assert out["verdict"] == "tie" and out["objections"] and not out["single_checks"]["findings"]


def test_source_attribute_edits_require_an_independent_baseline_finding():
    before = "Avery’s document records that she signed it."
    after = before.replace("she", "Avery")
    change = {"change": "rewritten", "before": before, "after": after}
    docs = {"doc_1": "Avery signed the document."}
    a, b = pair(team=after, single="Avery signed her document.", changes=[change])
    assert summarize(a, b, docs)["verdict"] == "team"
    b["result"]["answer"] = "Avery signed the document."
    assert summarize(a, b, docs)["verdict"] != "team"


def test_summary_excludes_private_draft_and_extra_event_fields():
    a, b = pair(
        changes=[
            {
                "change": "rewritten",
                "before": "Old.",
                "after": "New.",
                "provider_payload": "private sentinel",
            }
        ]
    )
    a["events"][0]["payload"].update(draft="private sentinel", raw_output="private sentinel")
    a["result"]["unverified_statements"] = [
        {"statement": "Visible.", "reason": "Review.", "internal": "private sentinel"}
    ]
    out = summarize(a, b, {})
    assert "draft" not in out and "private sentinel" not in str(out)


def test_weaker_equal_missing_or_unknown():
    assert summarize(*pair(faster=True), {})["verdict"] == "single"
    assert (
        summarize(*pair(changes=[{"change": "removed", "before": "A detail."}]), {})["verdict"]
        == "single"
    )
    assert summarize(*pair(team="2 + 2 = 8."), {})["verdict"] == "single"
    assert (
        summarize(*pair(team="Permission is granted.", single="Approval is pending."), {})[
            "verdict"
        ]
        == "unknown"
    )
    a, b = pair()
    a["events"] = []
    assert summarize(a, b, {})["verdict"] == "unknown"
    assert summarize(a, None, {})["verdict"] == "unknown"
    b["result"] = None
    assert summarize(a, b, {})["verdict"] == "unknown"


def test_fx_requires_shared_trace_and_exact_text():
    a, b = pair("Dated reference rate.", "Dated reference rate.")
    for t in (a, b):
        t["result"].update(synthesis_mode="deterministic_fx", status="completed")
        t["events"] = [
            {"event_type": "live_research", "payload": {"tool": "snapshot", "content_hash": "same"}}
        ]
    out = summarize(a, b, {})
    assert out["verdict"] == "tie" and out["shared_snapshot"]
    b["events"] = []
    assert summarize(a, b, {})["verdict"] == "unknown"


@pytest.mark.parametrize(
    ("text", "prompt", "docs", "kind"),
    [
        (
            "The visit at 18:00 on 5 March 2026 was before 16:00 on 4 March 2026.",
            "Apply the rules for 2026.",
            {},
            "date",
        ),
        ("The rule states “red” [doc_1].", "Apply the rule.", {"doc_1": "blue"}, "quotation"),
        ("It is permitted [doc_2].", "Use the record.", {"doc_1": "approved"}, "citation"),
        ("The fare is INR 2000 (2000 INR).", "Find a flight tomorrow.", {}, "live"),
        ("8 × 2 = 15.", "Calculate.", {}, "arithmetic"),
    ],
)
def test_checks_identify_actual_sentence(text, prompt, docs, kind):
    out = check_text(text, prompt, docs)
    assert (out["findings"][0]["text"], out["findings"][0]["kind"]) == (text, kind)


def test_no_new_price_assertion_when_the_question_supplies_it():
    assert not check_text("You supplied a $200 fare.", "Check this $200 flight tomorrow.", {})[
        "findings"
    ]


def test_unparsed_formula_and_missing_cost_stay_unknown():
    out = check_text("The solution is zz = 8.", "Calculate.", {})
    assert out["unknown"] == 1 and out["verified"] == 0
    a, b = pair()
    b["result"]["usage"]["usage_reported"] = False
    assert summarize(a, b, {})["single"]["cost"] is None


async def test_guest_pair_requires_owner_and_original_pair(monkeypatch):
    manager = object.__new__(PublicJobManager)
    rows = {
        "a": {"mode": "network"},
        "b": {"mode": "baseline", "idempotency_key": "guest-comparison:a"},
    }
    monkeypatch.setattr(
        manager, "_visible_job", lambda key, owner: rows.get(key) if owner == "owner" else None
    )
    loader = AsyncMock()
    monkeypatch.setattr("crewforge.comparison.stored_summary", loader)
    assert await manager.guest_comparison_summary("a", "b", "stranger") is None
    rows["b"]["idempotency_key"] = "guest-comparison:other"
    assert await manager.guest_comparison_summary("a", "b", "owner") is None
    loader.assert_not_awaited()
