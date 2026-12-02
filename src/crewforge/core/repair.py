"""Targeted dispute resolution and claim-version repair engine."""

from __future__ import annotations

import ast
import json
import time
from dataclasses import dataclass, field
from graphlib import TopologicalSorter

from crewforge.config import CrewForgeSettings, sanitize_error_message
from crewforge.core.budget import BudgetError
from crewforge.core.claim_graph import ClaimDependencyGraph
from crewforge.core.executor import ModelExecutor, RunDeadlineExceededError
from crewforge.core.ledger import ClaimLedger, ClaimRevisionError
from crewforge.core.messaging import MessageBus
from crewforge.core.requirements import reviewed_deliverables
from crewforge.core.reviewer import ReviewerPool, repair_feedback
from crewforge.core.worker import MAX_ATOMS_PER_DELIVERABLE, DocumentReading, _source_passages
from crewforge.prompts.worker import build_worker_system_prompt
from crewforge.providers.base import ProviderError
from crewforge.schemas import (
    AgentSpec,
    ArithmeticRequest,
    ArithmeticVariableBinding,
    Claim,
    ClaimStatus,
    Evidence,
    ExecutionEvent,
    ExecutionPlan,
    ReviewDecision,
    ReviewVerdict,
    RevisionOutput,
    TaskSpec,
    TaskStatus,
    ToolExecutionRecord,
    VerificationStatus,
)
from crewforge.storage.database import CrossRunReferenceError, Database
from crewforge.tools.arithmetic import (
    DeterministicArithmeticTool,
    ProvenanceCatalog,
    build_provenance_catalog,
    make_tool_target,
    provenance_failures,
)


@dataclass
class RepairRoundOutcome:
    """Summary of targeted specialist repairs and independent re-reviews."""

    revised_claims: list[Claim] = field(default_factory=list)
    invalidated_dependents: list[Claim] = field(default_factory=list)
    repair_calls: int = 0
    re_review_calls: int = 0
    skipped_reason: str | None = None


def _build_revision_prompt(
    *,
    original_prompt: str,
    disputed_claims: list[Claim],
    verdicts_by_claim_key: dict[tuple[str, int], list[ReviewVerdict]],
    evidence_by_id: dict[str, Evidence],
    dependency_findings_text: str,
    provenance_catalog: ProvenanceCatalog | None = None,
    tool_by_id: dict[str, ToolExecutionRecord] | None = None,
    claims_by_id: dict[str, Claim] | None = None,
) -> str:
    blocks: list[str] = []
    tools_map = tool_by_id or {}
    claims_map = claims_by_id or {}
    for claim in disputed_claims:
        verdicts = verdicts_by_claim_key.get((claim.claim_id, claim.version), [])
        obj_lines = [
            f"  - [{v.reviewer_id}/{v.review_dimension}] {v.decision.value}: {repair_feedback(v)}"
            for v in verdicts
        ]
        evd_lines = [
            f"  - {eid}: {evidence_by_id[eid].excerpt}"
            for eid in claim.evidence_ids
            if eid in evidence_by_id
        ]
        tool_lines: list[str] = []
        for tid in claim.tool_execution_ids:
            rec = tools_map.get(tid)
            if rec is None:
                continue
            var_parts: list[str] = []
            for v_name, v_val in rec.variables.items():
                v_ref = rec.input_provenance_refs.get(v_name, "missing")
                detail = rec.provenance_details.get(v_name, {})
                resolved_id = detail.get("resolved_id")
                src_snippet = ""
                if isinstance(resolved_id, str):
                    if resolved_id in evidence_by_id:
                        src_snippet = f" -> \"{evidence_by_id[resolved_id].excerpt}\""
                    elif resolved_id in claims_map:
                        src_snippet = f" -> \"{claims_map[resolved_id].statement}\""
                var_parts.append(f"{v_name}={v_val} [{v_ref}{src_snippet}]")
            bindings_str = "; ".join(var_parts) if var_parts else "none"
            tool_lines.append(
                f"  - {rec.tool_execution_id}: expr=`{rec.expression}`, "
                f"computed={rec.computed_result} {rec.units}, "
                f"inputs_grounded={rec.inputs_grounded}, success={rec.success}, "
                f"inputs=[{bindings_str}]"
                + (f" | Tool error: {rec.error}" if rec.error else "")
            )
            tool_lines.extend(f"    - {failure}" for failure in provenance_failures(rec))
        blocks.append(
            f"Target claim: claim_id={claim.claim_id}, expected_version={claim.version}, "
            f"category={claim.category.value}\n"
            f"Current statement: {claim.statement}\n"
            f"Reviewer objections:\n" + "\n".join(obj_lines) + "\n"
            "Current evidence:\n" + ("\n".join(evd_lines) if evd_lines else "  - None") + "\n"
            "Existing deterministic calculations:\n"
            + ("\n".join(tool_lines) if tool_lines else "  - None")
        )

    prov_lines = provenance_catalog.prompt_summary_lines() if provenance_catalog else []
    prov_section = (
        "Valid provenance references and source passages:\n" + "\n".join(prov_lines) + "\n\n"
        if prov_lines
        else ""
    )

    return (
        f"Original user request:\n{original_prompt}\n\n"
        f"Relevant dependency context:\n{dependency_findings_text or 'None.'}\n\n"
        f"{prov_section}"
        "You must address the following blocking reviewer objections. Return one "
        "`TargetedClaimRevision` inside `revisions` for EACH target claim below (do not return "
        "an empty `revisions` list), specifying its exact `target_claim_id` and "
        "`expected_version`. If a claim already has a valid, grounded ToolExecution and the "
        "objection only concerns citations or wording, set `computation` to null to preserve the "
        "existing verified calculation unless recalculation is necessary. When supplying a new\n"
        "`computation` (`ArithmeticRequest`), use plain numeric strings without currency "
        "symbols. Use each failed operand's diagnostic and a verbatim source_quote when the "
        "alias contains multiple quantities. Derive any subtotal, difference, complement, or "
        "rate inside the formula or cite the current verified prior calculation. Include operand "
        "units on bindings and the output unit on the computation. Recompute stale calculations "
        "from current source values.\n\n"
        + "\n\n".join(blocks)
    )


def _rebind_calculation(
    claim: Claim,
    tools: dict[str, ToolExecutionRecord],
    owners: dict[str, Claim],
    latest: dict[str, Claim],
    *, refresh_named_operands: bool = False,
) -> ArithmeticRequest | None:
    if len(claim.tool_execution_ids) != 1:
        return None
    record = tools.get(claim.tool_execution_ids[0])
    if record is None:
        return None

    invalid = record.provenance_details.get("__claim_premises__", {}).get("values", [])
    bound_refs = {
        d.get("ref") for d in record.provenance_details.values()
        if d.get("source_tool_execution_id") in owners
    }
    if any(ref not in bound_refs and ref not in claim.depends_on_claim_ids for ref in invalid):
        return None  # An unresolvable declared premise needs an explicit specialist correction.

    named = {
        node.id for node in ast.walk(ast.parse(record.expression, mode="eval"))
        if isinstance(node, ast.Name)
    } if refresh_named_operands and record.success else set()
    rebound = False
    bindings = []
    for name, value in record.variables.items():
        ref = record.input_provenance_refs.get(name, "")
        detail = record.provenance_details.get(name, {})
        quote = detail.get("source_quote")
        resolved_id = detail.get("resolved_id", "")
        owner = owners.get(detail.get("source_tool_execution_id") or resolved_id)
        if detail.get("kind") == "supported_claim":
            premise_id = resolved_id.partition("@v")[0]
        else:
            premise_id = owner.claim_id if owner else ""
        if premise := latest.get(premise_id):
            ref = f"{premise.claim_id}@v{premise.version}"
            if premise.tool_execution_ids:
                quote = None
            rebound = True

        units = detail.get("units", "")
        # A typed result already carries its period/denominator. In a new revision
        # restore the exact source unit when the proposal supplied only its numerator.
        # Never exchange currencies, change values, or infer a conversion.
        if premise and len(premise.tool_execution_ids) == 1:
            source = tools.get(premise.tool_execution_ids[0])
            if source and units and source.units.casefold().startswith(units.casefold() + "/"):
                units = source.units
            # Only substitute a value on the same dependency edge with the same typed unit.
            # The old proposed result remains an assertion to check, even if its sign changes.
            old_source = tools.get(detail.get("source_tool_execution_id") or resolved_id)
            if (
                name in named and owner and premise.claim_id == owner.claim_id
                and old_source and source and make_tool_target(source).is_trusted
                and source.units and source.units.casefold() == old_source.units.casefold()
                and detail.get("units", "") in {"", source.units.casefold()}
                and source.computed_result is not None
            ):
                value = source.computed_result
        if premise_id and not units:
            units = detail.get("source_units", "")
            if units == "%" and detail.get("value") != detail.get("source_value"):
                units = "ratio"
        bindings.append(ArithmeticVariableBinding(
            name=name, value=value, provenance_ref=ref, source_quote=quote, units=units,
        ))

    if not rebound:
        return None
    # Keep the old proposed result to detect changes that require new prose and review.
    return ArithmeticRequest(
        expression=record.expression,
        variable_bindings=bindings,
        proposed_result=record.proposed_result,
        units=record.units,
        assumptions=record.assumptions,
    )


class TargetedRepairEngine:
    """Routes blocking review objections back to originating specialists for targeted repair."""

    def __init__(
        self,
        *,
        executor: ModelExecutor,
        database: Database,
        ledger: ClaimLedger,
        message_bus: MessageBus,
        reviewer_pool: ReviewerPool,
        settings: CrewForgeSettings,
    ) -> None:
        self._executor = executor
        self._db = database
        self._ledger = ledger
        self._bus = message_bus
        self._reviewer = reviewer_pool
        self._settings = settings
        self._graph = ClaimDependencyGraph(database)

    async def recover_document_atoms(
        self, *, run_id: str, original_prompt: str, plan: ExecutionPlan,
        tasks: dict[str, TaskSpec], run_deadline_monotonic: float | None,
        audit_missing: dict[str, str] | None = None,
    ) -> bool:
        """One repair wave for failed propositions and specific missing answer parts."""
        trace = await self._db.get_run_trace(run_id)
        if self._settings.max_revision_rounds <= 0:
            return False
        if trace is None or not (passages := _source_passages(trace.evidence)):
            return False
        operation = "document_coverage_repair" if audit_missing else "document_atom_repair"
        if any(e.event_type == "budget_reserved"
               and e.payload.get("operation") == operation for e in trace.events):
            return False
        covered = reviewed_deliverables(plan, trace.claims, trace.review_verdicts)
        completed = {t.task_ref: t.task_id for t in tasks.values()
                     if t.status == TaskStatus.COMPLETED}
        latest = {c.claim_id: c for c in sorted(trace.claims, key=lambda c: c.version)}
        supported = [c for c in latest.values() if c.status == ClaimStatus.SUPPORTED]
        defects: dict[str, list[str]] = {}
        for v in trace.review_verdicts:
            claim = latest.get(v.claim_id)
            if claim is None or claim.version != v.claim_version:
                continue
            detail = v.required_correction or (
                v.rationale if v.decision != ReviewDecision.APPROVE else None
            )
            if detail:
                for ref in claim.requirement_refs:
                    defects.setdefault(ref, []).append(detail)
        items = {d.deliverable_id: d for d in plan.deliverables
                 if d.deliverable_id not in covered and d.task_ref in completed}
        # A group of sound atoms may already answer the item. Leave those to the
        # whole-answer check unless a reviewer identified a specific missing part.
        items = {ref: d for ref, d in items.items() if ref in defects
                 or not any(ref in c.requirement_refs for c in supported)}
        if audit_missing is not None:
            items = {d.deliverable_id: d for d in plan.deliverables
                     if d.deliverable_id in audit_missing and d.task_ref in completed}
            defects.update({ref: [reason] for ref, reason in audit_missing.items()})
        if not items:
            return False
        prompt = json.dumps({
            "request": original_prompt,
            "deliverables": {ref: d.text for ref, d in items.items()},
            "missing_parts": {ref: defects.get(ref, ["No independently approved answer yet."])
                              for ref in items},
            "approved_atoms_to_keep": [c.statement for c in supported if c.requirement_refs],
            "records": [{"number": n, "text": p.excerpt} for n, p in enumerate(passages, 1)],
        }, ensure_ascii=False)
        try:
            response = await self._executor.execute_structured(
                run_id=run_id, actor="lead", operation=operation,
                prompt=prompt, response_model=DocumentReading, reserve_calls_after=2,
                system_prompt="Propose only the missing or corrected propositions. Preserve "
                "the approved atoms. Use one complete sentence per finding and cite the "
                "numbered passages for the rule and its application. Name people. Use only "
                "personal descriptions stated in the cited records. Fix only listed defects.",
                run_deadline_monotonic=run_deadline_monotonic,
            )
        except (BudgetError, ProviderError, RunDeadlineExceededError):
            return False
        output = response.parsed.proposals(
            passages, set(items), max_per_deliverable=MAX_ATOMS_PER_DELIVERABLE,
        )
        await self._db.append_event(ExecutionEvent(
            run_id=run_id, actor="lead", event_type="document_repair_candidates",
            message="Filtered the proposed repair atoms against their assigned deliverables.",
            payload={"proposed": len(response.parsed.findings),
                     "retained": sum(bool(c.requirement_refs) for c in output.claims),
                     "gaps": output.missing_information, "raw_output": response.raw_text},
        ))
        _, claims, _ = await self._ledger.record_specialist_outputs(
            run_id=run_id, agent_id="lead", task_id=None, original_prompt=original_prompt,
            dependency_findings_text="", plan_assumptions=plan.assumptions,
            evidence_proposals=output.evidence_proposals, claim_proposals=output.claims,
            recovery_tasks={ref: completed[item.task_ref] for ref, item in items.items()},
        )
        if claims:
            await self._reviewer.review_claims(
                run_id=run_id, original_prompt=original_prompt, plan=plan, target_claims=claims,
                run_deadline_monotonic=run_deadline_monotonic,
            )
        return bool(claims)

    async def resolve_disputes(
        self,
        *,
        run_id: str,
        original_prompt: str,
        plan: ExecutionPlan,
        blocking_claims: list[Claim],
        verdicts: list[ReviewVerdict],
        reserve_gap_calls: int = 0,
        run_deadline_monotonic: float | None = None,
    ) -> RepairRoundOutcome:
        """Execute up to `max_revision_rounds` of targeted specialist repair + re-review."""
        result = RepairRoundOutcome()
        if not blocking_claims or self._settings.max_revision_rounds <= 0:
            return result

        trace = await self._db.get_run_trace(run_id)
        if trace is None:
            return result

        agents_by_id: dict[str, AgentSpec] = {a.agent_id: a for a in plan.agents}
        all_agent_ids = list(agents_by_id.keys())
        evidence_by_id = {e.evidence_id: e for e in trace.evidence}
        tasks_by_id = {t.task_id: t for t in trace.tasks}

        verdicts_by_key: dict[tuple[str, int], list[ReviewVerdict]] = {}
        for v in verdicts:
            verdicts_by_key.setdefault((v.claim_id, v.claim_version), []).append(v)

        # Prioritize claims tied to user requirements first.
        pending_blocking: list[Claim] = sorted(
            blocking_claims,
            key=lambda c: (0 if c.requirement_refs else 1, c.created_at),
        )
        repair_attempts: dict[str, int] = {}
        invalid_arithmetic = {
            t.tool_execution_id for t in trace.tool_executions
            if not t.success or not t.inputs_grounded or t.matches_proposed is False
        }
        one_attempt = {
            c.claim_id for c in blocking_claims if invalid_arithmetic.intersection(
                c.tool_execution_ids
            )
        }
        max_waves = max(
            self._settings.max_revision_rounds * 2,
            self._settings.max_revision_rounds + 2,
        )

        for _wave in range(max_waves):
            if not pending_blocking:
                break

            # Dependency-aware ordering: repair upstream claims before claims that depend on them.
            pending_ids = {c.claim_id for c in pending_blocking}
            ready_claims: list[Claim] = []
            deferred_claims: list[Claim] = []
            for claim in pending_blocking:
                dep_ids = {p.claim_id for p in claim.premise_refs} | set(claim.depends_on_claim_ids)
                if dep_ids & (pending_ids - {claim.claim_id}):
                    deferred_claims.append(claim)
                else:
                    ready_claims.append(claim)
            if not ready_claims:
                ready_claims = pending_blocking
                deferred_claims = []

            # Group by originating specialist so unaffected specialists are never rerun.
            by_author: dict[str, list[Claim]] = {}
            for claim in ready_claims:
                if claim.author_agent_id in agents_by_id:
                    by_author.setdefault(claim.author_agent_id, []).append(claim)
            if not by_author:
                break

            revised_this_round: list[Claim] = []
            for author_id, claims_for_author in by_author.items():
                if (
                    run_deadline_monotonic is not None
                    and (run_deadline_monotonic - time.monotonic()) < 25.0
                ):
                    result.skipped_reason = "Insufficient deadline remaining for targeted repair."
                    await self._db.append_event(
                        ExecutionEvent(
                            run_id=run_id,
                            event_type="optional_stage_skipped",
                            actor="repair_engine",
                            message=result.skipped_reason,
                        )
                    )
                    break

                summary = await self._db.get_budget_summary(run_id)
                remaining_calls = self._settings.max_model_calls_per_run - int(
                    summary["run_committed_calls"]
                )
                # Typed metadata repair needs only independent review plus synthesis.
                if remaining_calls < 2 + reserve_gap_calls:
                    result.skipped_reason = (
                        "Remaining call budget reserved for re-review and synthesis."
                    )
                    await self._db.append_event(
                        ExecutionEvent(
                            run_id=run_id,
                            event_type="optional_stage_skipped",
                            actor="repair_engine",
                            message=result.skipped_reason,
                        )
                    )
                    break

                # Refresh ledger and provenance catalog before each repair batch.
                fresh_trace = await self._db.get_run_trace(run_id)
                if fresh_trace is None:
                    continue
                evidence_by_id = {e.evidence_id: e for e in fresh_trace.evidence}
                tasks_by_id = {t.task_id: t for t in fresh_trace.tasks}
                tool_by_id = {t.tool_execution_id: t for t in fresh_trace.tool_executions}
                fresh_latest: dict[str, Claim] = {}
                for fc in fresh_trace.claims:
                    prev = fresh_latest.get(fc.claim_id)
                    if prev is None or fc.version > prev.version:
                        fresh_latest[fc.claim_id] = fc
                claims_for_author = [
                    current for c in claims_for_author
                    if (current := fresh_latest.get(c.claim_id)) and current.status in {
                        ClaimStatus.REJECTED, ClaimStatus.STALE, ClaimStatus.ASSERTED,
                    }
                ]
                if not claims_for_author:
                    continue
                for c in claims_for_author:
                    repair_attempts[c.claim_id] = repair_attempts.get(c.claim_id, 0) + 1

                agent = agents_by_id[author_id]
                dep_texts: list[str] = []
                for c in claims_for_author:
                    if c.task_id and c.task_id in tasks_by_id:
                        task = tasks_by_id[c.task_id]
                        for dep_id in task.depends_on:
                            dep_task = tasks_by_id.get(dep_id)
                            if dep_task and dep_task.findings:
                                dep_texts.append(dep_task.findings)
                dep_blob = "\n".join(dict.fromkeys(dep_texts))

                repair_catalog = build_provenance_catalog(
                    original_prompt=original_prompt,
                    verified_evidence=[e for e in fresh_trace.evidence if e.verified_in_input],
                    all_claims=fresh_trace.claims,
                    tool_records=fresh_trace.tool_executions,
                    assumptions=plan.assumptions,
                    run_id=run_id,
                )
                # Fix metadata on an existing typed edge without regenerating a solution.
                # Only deterministic operand objections qualify. A semantic challenge must
                # go back to the specialist, even if the numerical value is unchanged.
                remaining_claims = []
                owners = {t: c for c in fresh_trace.claims for t in c.tool_execution_ids}
                for disputed in claims_for_author:
                    objections = verdicts_by_key.get((disputed.claim_id, disputed.version), [])
                    ids = disputed.tool_execution_ids
                    record = tool_by_id.get(ids[0]) if len(ids) == 1 else None
                    if not record or record.inputs_grounded or not objections or any(
                        v.review_dimension != "numbers" for v in objections
                    ):
                        remaining_claims.append(disputed)
                        continue
                    request = _rebind_calculation(disputed, tool_by_id, owners, fresh_latest)
                    if not request or any(
                        p.claim_id not in fresh_latest
                        or fresh_latest[p.claim_id].status != ClaimStatus.SUPPORTED
                        for p in disputed.premise_refs
                    ):
                        remaining_claims.append(disputed)
                        continue
                    checked = DeterministicArithmeticTool.evaluate(
                        run_id=run_id, actor=author_id, request=request, catalog=repair_catalog,
                    )
                    if not checked.inputs_grounded or checked.matches_proposed is not True:
                        remaining_claims.append(disputed)
                        continue
                    revised = await self._ledger.apply_targeted_revision(
                        run_id=run_id, original_prompt=original_prompt,
                        author_agent_id=author_id, target_claim_id=disputed.claim_id,
                        expected_version=disputed.version, new_statement=disputed.statement,
                        computation_request=request,
                        revision_notes="Rebound typed operands to current reviewed result IDs.",
                    )
                    result.revised_claims.append(revised)
                    revised_this_round.append(revised)
                    result.invalidated_dependents.extend(await self._graph.invalidate_dependents(
                        run_id=run_id, root_claim_id=revised.claim_id,
                        reason="Rebound arithmetic operand metadata.",
                        superseded_version=disputed.version,
                    ))
                claims_for_author = remaining_claims
                if not claims_for_author:
                    continue
                if remaining_calls < 3 + reserve_gap_calls:
                    result.skipped_reason = "Remaining calls reserved for re-review and synthesis."
                    continue
                # Send structured review messages from objecting reviewers via MessageBus.
                sent_review_msgs = []
                for disputed in claims_for_author:
                    c_verdicts = verdicts_by_key.get((disputed.claim_id, disputed.version), [])
                    blocking_v = [
                        v for v in c_verdicts if v.blocking_severity == "blocking"
                    ] or c_verdicts
                    sender_id = blocking_v[0].reviewer_id if blocking_v else "reviewer_combined"
                    msg_content = "; ".join(
                        repair_feedback(v) for v in blocking_v
                    )
                    sent_msg = await self._bus.send_message(
                        run_id=run_id,
                        sender_id=sender_id,
                        recipient_id=author_id,
                        all_agent_ids=all_agent_ids,
                        message_type="clarification",
                        content=(
                            f"Revision requested for {disputed.claim_id} v{disputed.version}: "
                            f"{msg_content}"
                        ),
                        related_claim_ids=[disputed.claim_id],
                    )
                    sent_review_msgs.append(sent_msg)

                inbound = await self._bus.read_inbox(
                    run_id=run_id,
                    recipient_id=author_id,
                    mark_delivered=True,
                )

                revision_prompt = _build_revision_prompt(
                    original_prompt=original_prompt,
                    disputed_claims=claims_for_author,
                    verdicts_by_claim_key=verdicts_by_key,
                    evidence_by_id=evidence_by_id,
                    dependency_findings_text=dep_blob,
                    provenance_catalog=repair_catalog,
                    tool_by_id=tool_by_id,
                    claims_by_id=fresh_latest,
                )
                try:
                    res = await self._executor.execute_structured(
                        run_id=run_id,
                        actor=author_id,
                        operation="revision",
                        prompt=revision_prompt,
                        response_model=RevisionOutput,
                        reserve_calls_after=2 + reserve_gap_calls,
                        system_prompt=build_worker_system_prompt(agent),
                        run_deadline_monotonic=run_deadline_monotonic,
                    )
                    result.repair_calls += 1
                except Exception as exc:
                    await self._db.append_event(
                        ExecutionEvent(
                            run_id=run_id,
                            event_type="repair_failed",
                            actor=author_id,
                            message=sanitize_error_message(
                                f"Targeted repair failed for {agent.role}: {exc}"
                            ),
                        )
                    )
                    continue

                await self._bus.mark_consumed(
                    run_id=run_id,
                    recipient_id=author_id,
                    messages=inbound,
                )

                if not res.parsed.revisions:
                    await self._db.append_event(
                        ExecutionEvent(
                            run_id=run_id,
                            event_type="revision_empty",
                            actor=author_id,
                            message=f"Specialist {agent.role} returned no targeted revisions.",
                        )
                    )

                new_evd, _, _ = await self._ledger.record_specialist_outputs(
                    run_id=run_id,
                    agent_id=author_id,
                    task_id=claims_for_author[0].task_id or plan.tasks[0].task_id,
                    original_prompt=original_prompt,
                    dependency_findings_text=dep_blob,
                    evidence_proposals=res.parsed.evidence_proposals,
                    claim_proposals=[],
                )
                for e in new_evd:
                    evidence_by_id[e.evidence_id] = e

                allowed_targets = {(c.claim_id, c.version) for c in claims_for_author}
                for rev in res.parsed.revisions:
                    if (rev.target_claim_id, rev.expected_version) not in allowed_targets:
                        await self._db.append_event(ExecutionEvent(
                            run_id=run_id, actor=author_id, event_type="revision_rejected",
                            message="Revision targeted a claim outside this repair batch.",
                        ))
                        continue
                    evd_ids = [
                        new_evd[e_idx].evidence_id
                        for e_idx in rev.evidence_indices
                        if 0 <= e_idx < len(new_evd)
                    ]
                    try:
                        revised_claim = await self._ledger.apply_targeted_revision(
                            run_id=run_id,
                            target_claim_id=rev.target_claim_id,
                            expected_version=rev.expected_version,
                            new_statement=rev.new_statement,
                            author_agent_id=author_id,
                            original_prompt=original_prompt,
                            dependency_findings_text=dep_blob,
                            category=rev.category,
                            additional_evidence_ids=evd_ids,
                            premise_claim_ids=rev.premise_claim_ids or None,
                            computation_request=rev.computation,
                            plan_assumptions=plan.assumptions,
                            assumptions=rev.assumptions or None,
                            revision_notes=rev.revision_notes,
                            is_unresolved=rev.is_unresolved,
                            confidence=rev.confidence,
                            require_same_author=True,
                        )
                    except (ClaimRevisionError, CrossRunReferenceError) as exc:
                        await self._db.append_event(
                            ExecutionEvent(
                                run_id=run_id,
                                event_type="revision_rejected",
                                actor=author_id,
                                message=sanitize_error_message(str(exc)),
                            )
                        )
                        continue

                    result.revised_claims.append(revised_claim)
                    revised_this_round.append(revised_claim)

                    # Transitive invalidation of downstream claims referencing prior version.
                    stale = await self._graph.invalidate_dependents(
                        run_id=run_id,
                        root_claim_id=revised_claim.claim_id,
                        reason="Upstream premise revised.",
                        superseded_version=rev.expected_version,
                    )
                    result.invalidated_dependents.extend(stale)

            if not revised_this_round:
                break

            # Independently re-review revised claims, then revalidate any stale dependents
            # whose upstream premises are now all supported.
            to_rereview = list(revised_this_round)
            review_outcome = await self._reviewer.review_claims(
                run_id=run_id,
                original_prompt=original_prompt,
                plan=plan,
                target_claims=to_rereview, reserve_calls_after=1 + reserve_gap_calls,
                run_deadline_monotonic=run_deadline_monotonic,
            )
            result.re_review_calls += review_outcome.reviewer_calls
            for v in review_outcome.verdicts:
                verdicts_by_key.setdefault((v.claim_id, v.claim_version), []).append(v)

            dep_calls, dep_verdicts, blocking_from_deps = await self._revalidate_stale_dependents(
                run_id=run_id,
                original_prompt=original_prompt,
                plan=plan,
                verdicts_by_key=verdicts_by_key, reserve_calls_after=1 + reserve_gap_calls,
                run_deadline_monotonic=run_deadline_monotonic,
            )
            result.re_review_calls += dep_calls

            # Prepare any remaining blocking or deferred claims for potential next wave.
            next_pending_map: dict[str, Claim] = {}
            latest_after_wave = {
                c.claim_id: c
                for c in await self._db.get_claims_for_run(run_id, latest_only=True)
            }
            for claim in [*review_outcome.blocking_claims, *blocking_from_deps, *deferred_claims]:
                latest_c = latest_after_wave.get(claim.claim_id, claim)
                if (
                    latest_c.status in {ClaimStatus.REJECTED, ClaimStatus.ASSERTED}
                    and repair_attempts.get(latest_c.claim_id, 0)
                    < (1 if latest_c.claim_id in one_attempt
                       else self._settings.max_revision_rounds)
                ):
                    next_pending_map[latest_c.claim_id] = latest_c
            pending_blocking = list(next_pending_map.values())

        # Ensure any unrevised rejected claims or un-rereviewed stale claims stay non-approved.
        latest_all = await self._db.get_claims_for_run(run_id, latest_only=True)
        for claim in latest_all:
            if claim.status == ClaimStatus.ASSERTED and claim.is_material:
                await self._db.update_claim_verification_state(
                    run_id=run_id,
                    claim_id=claim.claim_id,
                    version=claim.version,
                    status=ClaimStatus.UNRESOLVED,
                    verification_status=claim.verification_status,
                )

        return result

    async def _revalidate_stale_dependents(
        self,
        *,
        run_id: str,
        original_prompt: str,
        plan: ExecutionPlan,
        verdicts_by_key: dict[tuple[str, int], list[ReviewVerdict]],
        reserve_calls_after: int = 1,
        run_deadline_monotonic: float | None,
    ) -> tuple[int, list[ReviewVerdict], list[Claim]]:
        """Re-submit stale dependent claims once all upstream premises are supported."""
        total_calls = 0
        all_verdicts: list[ReviewVerdict] = []
        all_blocking: list[Claim] = []
        # Each wave promotes at least one new version or stops. The review reservation
        # bounds depth while permitting long unchanged-value dependency chains.
        attempted: set[tuple[str, tuple[int, ...]]] = set()
        for _pass in range(self._settings.max_model_calls_per_run):
            summary = await self._db.get_budget_summary(run_id)
            remaining = self._settings.max_model_calls_per_run - summary["run_committed_calls"]
            if remaining <= reserve_calls_after:
                break
            latest_all = await self._db.get_claims_for_run(run_id, latest_only=True)
            latest_by_id = {c.claim_id: c for c in latest_all}
            ready: list[Claim] = []
            trace = await self._db.get_run_trace(run_id)
            if trace is None:
                break
            tools = {t.tool_execution_id: t for t in trace.tool_executions}
            owners = {tid: c for c in trace.claims for tid in c.tool_execution_ids}

            staged = set()
            graph = {
                c.claim_id: set(c.depends_on_claim_ids) | {p.claim_id for p in c.premise_refs}
                for c in latest_all
            }
            for cid in TopologicalSorter(graph).static_order():
                claim = latest_by_id.get(cid)
                if not claim or not (
                    claim.status == ClaimStatus.STALE
                    or claim.verification_status == VerificationStatus.STALE_PENDING_REVIEW
                ):
                    continue
                up_ids = sorted(graph[cid])
                if not up_ids or not all(
                    uid in staged or (
                        (up := latest_by_id.get(uid)) and up.status == ClaimStatus.SUPPORTED
                        and up.verification_status != VerificationStatus.STALE_PENDING_REVIEW
                    ) for uid in up_ids
                ):
                    continue
                key = (claim.claim_id, tuple(latest_by_id[uid].version for uid in up_ids))
                if key in attempted:
                    continue
                attempted.add(key)

                new_claim = await self._ledger.apply_targeted_revision(
                    run_id=run_id,
                    target_claim_id=claim.claim_id,
                    expected_version=claim.version,
                    new_statement=claim.statement,
                    author_agent_id=claim.author_agent_id,
                    original_prompt=original_prompt,
                    premise_claim_ids=up_ids,
                    computation_request=_rebind_calculation(
                        claim, tools, owners, latest_by_id, refresh_named_operands=True,
                    ),
                    plan_assumptions=plan.assumptions,
                    revision_notes="Revalidate dependent claim using current premise versions.",
                )
                ready.append(new_claim)
                latest_by_id[cid] = new_claim
                if new_claim.tool_execution_ids:
                    current_tools = await self._db.get_tool_executions_for_run(run_id)
                    tools.update({t.tool_execution_id: t for t in current_tools})
                    if not all(
                        tid in tools and make_tool_target(tools[tid]).is_trusted
                        for tid in new_claim.tool_execution_ids
                    ):
                        continue
                    owners.update(dict.fromkeys(new_claim.tool_execution_ids, new_claim))
                staged.add(cid)  # Provisional until this whole batch is independently reviewed.

            if not ready:
                break

            await self._db.append_event(
                ExecutionEvent(
                    run_id=run_id,
                    event_type="claims_revalidation_started",
                    actor="claim_graph",
                    message=f"Queued {len(ready)} stale dependent claim(s) for revalidation.",
                    payload={"claim_ids": [c.claim_id for c in ready]},
                )
            )
            sub_outcome = await self._reviewer.review_claims(
                run_id=run_id,
                original_prompt=original_prompt,
                plan=plan,
                target_claims=ready, reserve_calls_after=reserve_calls_after,
                run_deadline_monotonic=run_deadline_monotonic,
            )
            total_calls += sub_outcome.reviewer_calls
            all_verdicts.extend(sub_outcome.verdicts)
            all_blocking.extend(sub_outcome.blocking_claims)
            for v in sub_outcome.verdicts:
                verdicts_by_key.setdefault((v.claim_id, v.claim_version), []).append(v)

        return total_calls, all_verdicts, all_blocking
