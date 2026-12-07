"""Read-only comparison of two recorded samples. No provider or dispatch dependency."""

import asyncio
import json
import re
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from crewforge.config import sanitize_error_message
from crewforge.core.draft_text import disproved_date_order, draft_spans, quotation_missing
from crewforge.core.draft_verify import _FLIGHT, _LIVE_QUANTITY, _LIVE_REQUEST
from crewforge.core.record_prose import unsupported_record_attribute
from crewforge.tools.arithmetic import evaluate_decimal_expression

# Only judge an entire explicit numeric equality. Cutting a tail off a formula
# can change its meaning (for instance a negative sign or a division).
_EQUATION = re.compile(r"([0-9.()+*/×÷−\- \t]+)\s*=\s*([+−-]?\d+(?:\.\d+)?)")
_OPERATORS = str.maketrans("×÷−", "*/-")
WHY = {
    "arithmetic": "A different result changes the stated quantity.",
    "date": "Reversing two dates can change which rule applies.",
    "citation": "The reader cannot trace the statement to the cited record.",
    "quotation": "The attributed words must appear in the cited record.",
    "live": "A time-sensitive figure needs evidence for that time.",
    "attribute": "The records do not establish this personal attribute.",
    "review": "An independent reviewer objected to this part of the draft.",
    "deterministic": "A recorded check raised an objection to this part of the draft.",
}


def check_text(answer, prompt, docs):
    """An unknown span is never counted as a verified statement."""
    problems = []
    unknown = 0
    verified = 0
    spans = draft_spans(answer)
    passages = list(docs.items())
    record_text = "\n".join(docs.values())
    pronouns = re.compile(r"\b(?:she|her|hers|he|him|his)\b", re.I)
    for span in spans:
        sentence = answer[span.start : span.end]
        text = span.text.strip().removesuffix(".").strip()
        flags = []
        proven = False
        if docs and any(ref.startswith("doc_") and ref not in docs for ref in span.refs):
            flags.append(("citation", "The cited record identifier is absent from the input."))
        if docs and quotation_missing(span.text, list(span.refs), passages):
            flags.append(("quotation", "The quoted words were not found in the cited record."))
        if docs and pronouns.search(text) and not pronouns.search(record_text):
            attribute = unsupported_record_attribute(text, record_text)
            if attribute and "gendered" in attribute:
                flags.append(("attribute", attribute))
        try:
            date_error = disproved_date_order(text, prompt, list(docs.values()))
        except (ValueError, OverflowError):
            date_error = None
        if date_error:
            flags.append(("date", date_error))
        if (
            not docs
            and _LIVE_REQUEST.search(prompt)
            and _FLIGHT.search(prompt)
            and any(m.group() not in prompt for m in _LIVE_QUANTITY.finditer(text))
            and not re.search(
                r"\b(?:if|example|unverified|cannot|can[’']t|could not|hypothetical)\b", text, re.I
            )
        ):
            flags.append(("live", "No supplied record verifies this time-sensitive assertion."))
        eq = _EQUATION.fullmatch(text)
        if eq and len(text) <= 250:
            try:
                lhs = evaluate_decimal_expression(eq[1].strip().translate(_OPERATORS), {})
                rhs = Decimal(eq[2].translate(_OPERATORS))
                if lhs != rhs:
                    flags.append(("arithmetic", f"The left side recomputes to {lhs}."))
                else:
                    proven = True
            except (ValueError, ArithmeticError, SyntaxError):
                pass
        if flags:
            problems.extend(
                {"text": sentence, "kind": k, "reason": reason, "why": WHY[k]}
                for k, reason in flags
            )
        elif proven:
            verified += 1
        else:
            unknown += 1
    return {"findings": problems, "verified": verified, "unknown": unknown, "spans": len(spans)}


def _metrics(result):
    usage = result.get("usage") or {}
    return {
        "ms": result.get("latency_ms"),
        "calls": usage.get("model_calls"),
        "cost": usage.get("actual_cost_usd") if usage.get("usage_reported") else None,
    }


def summarize(team, single, docs):
    if not team or not single:
        return {"verdict": "unknown", "reason": "One or both stored traces are unavailable."}
    tr, sr = team.get("result") or {}, single.get("result") or {}
    if not tr.get("answer") or not sr.get("answer"):
        return {"verdict": "unknown", "reason": "Both released answers are needed."}
    if (
        team["mode"] != "network"
        or single["mode"] != "baseline"
        or team["prompt"] != single["prompt"]
    ):
        return {"verdict": "unknown", "reason": "These runs do not form a same-input comparison."}
    ta = tr.get("conversational_answer") or tr["answer"]
    sa = sr.get("conversational_answer") or sr["answer"]

    def payloads(trace, typ):
        return [e["payload"] for e in trace.get("events", []) if e["event_type"] == typ]

    drafts = payloads(team, "draft_answer_written")
    diffs = payloads(team, "draft_release_diff")
    diff = diffs[-1] if diffs else {}
    changes = [
        {key: item[key] for key in ("change", "before", "after", "reason") if key in item}
        for item in diff.get("changes", [])
    ]
    claims = {(c["claim_id"], c["version"]): c["statement"] for c in team.get("claims", [])}
    objections = []
    for v in team.get("review_verdicts", []):
        if v["decision"] not in ("reject", "needs_revision"):
            continue
        sentence = claims.get((v["claim_id"], v["claim_version"]))
        if sentence:
            kind = "deterministic" if v["review_dimension"] == "draft_deterministic" else "review"
            objections.append(
                dict(
                    text=sentence,
                    reason=sanitize_error_message(v["rationale"]),
                    kind=kind,
                    why=WHY[kind],
                )
            )

    def snapshot(trace):
        return next(
            (
                e["content_hash"]
                for e in payloads(trace, "live_research")
                if e.get("tool") == "snapshot" and e.get("content_hash")
            ),
            None,
        )

    shared = bool(snapshot(team) and snapshot(team) == snapshot(single))
    fx = tr.get("synthesis_mode") == sr.get("synthesis_mode") == "deterministic_fx"
    team_checks = check_text(ta, team["prompt"], docs)
    single_checks = check_text(sa, single["prompt"], docs)
    tm, sm = _metrics(tr), _metrics(sr)
    caveats = [
        {key: item[key] for key in ("statement", "reason") if key in item}
        for item in tr.get("unverified_statements") or []
    ]
    removed = [c for c in changes if c.get("change") == "removed"]
    release_sentences = {s.text for s in draft_spans(ta)}
    released_objections = [v for v in objections if v["text"] in release_sentences]
    reviewed = {c for e in payloads(team, "draft_review_recorded") for c in e.get("claims", [])}
    repaired = [c for c in changes if c.get("change") in ("repaired", "rewritten")]
    team_marks = [c["after"] for c in repaired if c.get("after") and c["after"] in ta]
    team_marks.extend(s for s in diff.get("additions", []) if isinstance(s, str) and s and s in ta)
    ready = bool(drafts and diffs and reviewed)
    # A shared defect needs affirmative evidence on the independent sample and
    # a recorded team change to that exact proposition. Similar topics are insufficient.
    approved = {
        claims.get((v["claim_id"], v["claim_version"]))
        for v in team.get("review_verdicts", [])
        if v["decision"] == "approve"
    }
    matched = any(
        p["text"] == c.get("before")
        and c.get("after") in team_marks
        and (c["after"] in approved or check_text(c["after"], team["prompt"], docs)["verified"])
        for p in single_checks["findings"]
        for c in repaired
    )
    # The two samples may phrase an unstated attribute differently. Count only
    # a documented single-token pronoun-to-name edit present in the release,
    # and an independent positive finding on the baseline's own words.
    attribute_fix = False
    if docs and any(f["kind"] == "attribute" for f in single_checks["findings"]):
        for change in repaired:
            before = change.get("before", "")
            after = change.get("after", "")
            if after not in team_marks:
                continue
            old, new = before.split(), after.split()
            if len(old) != len(new):
                continue
            edits = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
            if len(edits) != 1:
                continue
            pronoun, name = edits[0]
            if (
                pronoun.lower() in {"he", "she", "him", "her", "his", "hers"}
                and name.isalpha()
                and name.istitle()
                and name in before
                and any(re.search(r"\b" + re.escape(name) + r"\b", d) for d in docs.values())
                and any(
                    f["kind"] == "attribute"
                    for f in check_text(before, team["prompt"], docs)["findings"]
                )
            ):
                attribute_fix = True
                break
    verdict, reason = "unknown", "The available checks cannot establish which answer is better."
    if fx and shared and ta == sa and tr.get("status") == sr.get("status") == "completed":
        verdict, reason = (
            "tie",
            "Both runs used the same typed currency tool and returned the identical conversion.",
        )
    elif ready:
        if (caveats or released_objections or removed) and single_checks["findings"]:
            reason = "Both answers have findings. The checks cannot rank their overall quality."
        elif caveats or released_objections or team_checks["findings"]:
            verdict, reason = (
                "single",
                "The team release contains a flagged or explicitly unverified statement.",
            )
        elif removed:
            verdict, reason = (
                "single",
                "The team removed draft content. The trace alone cannot grade that omission.",
            )
        elif attribute_fix:
            verdict, reason = (
                "team",
                "The team replaced an unstated pronoun with a recorded name. "
                "Free checks also found an unstated pronoun in the single agent’s released answer.",
            )
        elif matched:
            verdict, reason = (
                "team",
                "A team correction addresses the same error flagged in the single agent’s answer.",
            )
        elif (
            ta == sa
            and not single_checks["findings"]
            and None not in (sm["ms"], tm["ms"])
            and sm["ms"] < tm["ms"]
        ):
            verdict, reason = (
                "single",
                "The released answers match exactly and the single agent was faster.",
            )
        elif (
            not single_checks["findings"]
            and not team_checks["unknown"]
            and not single_checks["unknown"]
            and single_checks["verified"]
            and team_checks["verified"]
            and ta == sa
        ):
            verdict, reason = (
                "tie",
                "No difference on this question. The team adds a trace and checks.",
            )
    return dict(
        verdict=verdict,
        reason=reason,
        team=tm,
        single=sm,
        team_checks=team_checks,
        single_checks=single_checks,
        objections=objections,
        changes=changes,
        caveats=caveats,
        released_objections=released_objections,
        team_marks=team_marks,
        shared_snapshot=shared,
        fx=fx,
        removed=len(removed),
        flagged_release=bool(caveats or released_objections or team_checks["findings"]),
        checked=len(
            {
                c["id"]
                for e in payloads(team, "draft_claims_checked")
                for c in e.get("claims", [])
                if c.get("id")
            }
        )
        if drafts
        else None,
        reviewed=len(reviewed) if drafts else None,
        repairs=len(payloads(team, "draft_repair_proposed")) if drafts else None,
        team_answer=ta,
        single_answer=sa,
    )


async def stored_summary(path, team_id, single_id, docs):
    """Load only comparison inputs, without creating or migrating a run database."""

    def load():
        def read_run(conn, run_id):
            row = conn.execute(
                "SELECT mode,prompt,result_json FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            claims = conn.execute(
                "SELECT claim_id,version,statement FROM claims WHERE run_id=?", (run_id,)
            )
            verdicts = conn.execute(
                "SELECT claim_id,claim_version,decision,review_dimension,rationale "
                "FROM review_verdicts WHERE run_id=?",
                (run_id,),
            )
            events = conn.execute(
                "SELECT event_type,payload_json FROM execution_events WHERE run_id=? "
                "AND event_type IN ('draft_answer_written','draft_release_diff',"
                "'draft_claims_checked','draft_review_recorded','draft_repair_proposed',"
                "'live_research') ORDER BY seq",
                (run_id,),
            )
            return {
                "mode": row["mode"],
                "prompt": row["prompt"],
                "result": json.loads(row["result_json"] or "null"),
                "claims": [dict(c) for c in claims],
                "review_verdicts": [dict(v) for v in verdicts],
                "events": [{"event_type": k, "payload": json.loads(p)} for k, p in events],
            }

        uri = Path(path).resolve().as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=2)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("BEGIN")
                summary = summarize(read_run(conn, team_id), read_run(conn, single_id), docs)

                # Use the public trace redactor on every free-text value, including
                # excerpts derived from released answers. Keep ordinary whitespace.
                def redact(value):
                    if isinstance(value, str):
                        safe = sanitize_error_message(value, max_length=len(value) + 1)
                        return value if value.strip() == safe else safe
                    if isinstance(value, list):
                        return [redact(item) for item in value]
                    if isinstance(value, dict):
                        return {key: redact(item) for key, item in value.items()}
                    return value

                return redact(summary)
        except (sqlite3.OperationalError, json.JSONDecodeError):
            return {"verdict": "unknown", "reason": "The stored comparison data is unavailable."}

    return await asyncio.to_thread(load)
