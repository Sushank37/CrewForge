"""Dynamic Lead planner that decomposes arbitrary prompts into validated ExecutionPlans."""

from __future__ import annotations

from collections import deque
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, StringConstraints

from crewforge.config import CrewForgeSettings
from crewforge.core.executor import ModelExecutor
from crewforge.prompts.planner import (
    build_plan_repair_prompt,
    build_planner_system_prompt,
    build_planner_user_prompt,
)
from crewforge.providers.base import ProviderResponseError
from crewforge.schemas import (
    AgentSpec,
    ExecutionEvent,
    ExecutionPlan,
    PlannedAgentSpec,
    PlannedTaskSpec,
    PlannerOutput,
    RequirementDeliverable,
    TaskSpec,
    TaskStatus,
    diagnostic_text,
)
from crewforge.storage.database import Database


class PlanValidationError(Exception):
    """Raised when a model-generated execution plan fails structural validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


class RequestedOutput(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    kind: Literal["calculation", "comparison", "explanation", "recommendation", "conditional"]


class Assignment(BaseModel):
    role: str = Field(min_length=1, max_length=120)
    instruction: str = Field(min_length=1, max_length=1200)
    outputs: list[RequestedOutput] = Field(min_length=1, max_length=16)
    prerequisite_assignments: list[int] = Field(default_factory=list, max_length=16)


class AssignmentPlan(BaseModel):
    """Small models describe the work once. The application supplies all cross-references."""

    goal: diagnostic_text(500, 1)
    assignments: list[Assignment] = Field(min_length=1, max_length=16)

    def materialize(self) -> PlannerOutput:
        agents = []
        tasks = []
        checklist = []
        for number, assignment in enumerate(self.assignments, start=1):
            if any(dep < 1 or dep >= number for dep in assignment.prerequisite_assignments):
                raise PlanValidationError(["Prerequisites must be earlier 1-based assignments."])
            role, task = f"a{number}", f"t{number}"
            agents.append(PlannedAgentSpec(
                agent_ref=role, role=assignment.role, instructions=assignment.instruction,
            ))
            outputs = [output.text for output in assignment.outputs]
            tasks.append(PlannedTaskSpec(
                task_ref=task, assigned_agent_ref=role, title=assignment.role,
                description=assignment.instruction, expected_deliverables=outputs,
                acceptance_criteria=outputs,
                depends_on=[f"t{dep}" for dep in assignment.prerequisite_assignments],
            ))
            for output in assignment.outputs:
                index = len(checklist) + 1
                if index > 48:
                    raise PlanValidationError(["At most 48 independently reviewable outputs."])
                checklist.append(RequirementDeliverable(
                    deliverable_id=f"deliv_{index}", requirement_ref=f"req_{index}",
                    task_ref=task, text=output.text, kind=output.kind,
                ))
        requested = [item.text for item in checklist]
        return PlannerOutput(
            goal=self.goal, agents=agents, tasks=tasks, user_requirements=requested,
            deliverables=checklist, acceptance_criteria=requested,
        )


DOCUMENT_RECONCILER = "Record reconciler"


class DocumentPlan(BaseModel):
    """A checklist of cross-source obligations grouped into independent assignments."""

    deliverables: list[Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=600,
    )]] = Field(min_length=1, max_length=8)

    subrequirements: list[list[Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=400,
    )]]] = Field(default_factory=list, max_length=8)

    def materialize(self, max_partitions: int = 1) -> PlannerOutput:
        count = min(max_partitions, len(self.deliverables))
        width, extra = divmod(len(self.deliverables), count)
        assignments = []
        start = 0
        for index in range(count):
            stop = start + width + (index < extra)
            assignments.append(Assignment(
                role=DOCUMENT_RECONCILER,
                instruction="Resolve only the assigned obligations against the supplied records.",
                outputs=[RequestedOutput(text=text, kind="explanation")
                         for text in self.deliverables[start:stop]],
            ))
            start = stop
        plan = AssignmentPlan(
            goal="Reconcile the supplied records and answer the request",
            assignments=assignments,
        ).materialize()
        if self.subrequirements and len(self.subrequirements) != len(self.deliverables):
            raise PlanValidationError(["Supply one ordered subrequirement array per deliverable."])
        for index, item in enumerate(plan.deliverables or []):
            parts = self.subrequirements[index] if self.subrequirements else [item.text]
            item.subrequirements = list(dict.fromkeys(parts or [item.text]))
        return plan


def validate_and_materialize_plan(
    *,
    run_id: str,
    raw_plan: PlannerOutput,
    settings: CrewForgeSettings,
    require_deliverables: bool = True,
) -> ExecutionPlan:
    """Validate a new PlannerOutput and assign trusted identifiers.

    The opt-out exists for constructing historical plan fixtures without checklists.
    """
    errors: list[str] = []
    allowed_caps = set(settings.allowed_capabilities)
    max_workers = settings.effective_max_workers
    max_tasks = settings.effective_max_tasks

    if len(raw_plan.agents) > max_workers:
        errors.append(f"Agent count {len(raw_plan.agents)} exceeds max_workers ({max_workers}).")
    if len(raw_plan.tasks) > max_tasks:
        errors.append(f"Task count {len(raw_plan.tasks)} exceeds max_tasks ({max_tasks}).")
    if not [c for c in raw_plan.acceptance_criteria if c.strip()]:
        errors.append("Plan must define at least one non-empty acceptance criterion.")
    if not [r for r in raw_plan.user_requirements if r.strip()]:
        errors.append("Plan must define at least one non-empty user requirement.")

    agent_refs: dict[str, AgentSpec] = {}
    for idx, p_agent in enumerate(raw_plan.agents, start=1):
        ref = p_agent.agent_ref.strip()
        if not ref:
            errors.append(f"Agent #{idx} has empty agent_ref.")
            continue
        if ref in agent_refs:
            errors.append(f"Duplicate agent_ref '{ref}'.")
            continue
        if p_agent.model_override is not None:
            errors.append(
                f"Agent '{ref}' specified model_override='{p_agent.model_override}', "
                "which is prohibited in same-model runs."
            )
        unsupported_caps = [cap for cap in p_agent.capabilities if cap not in allowed_caps]
        if unsupported_caps:
            errors.append(f"Agent '{ref}' requested unsupported capabilities: {unsupported_caps}.")

        agent_id = f"agt_{run_id[-6:]}_{idx}_{uuid4().hex[:4]}"
        agent_refs[ref] = AgentSpec(
            agent_id=agent_id,
            agent_ref=ref,
            run_id=run_id,
            role=p_agent.role.strip(),
            instructions=p_agent.instructions.strip(),
            capabilities=list(dict.fromkeys(p_agent.capabilities)) or ["reasoning"],
            model_override=None,
            created_by="lead",
        )

    task_ref_to_id: dict[str, str] = {}
    seen_task_refs: set[str] = set()
    for idx, p_task in enumerate(raw_plan.tasks, start=1):
        t_ref = p_task.task_ref.strip()
        if not t_ref:
            errors.append(f"Task #{idx} has empty task_ref.")
            continue
        if t_ref in seen_task_refs:
            errors.append(f"Duplicate task_ref '{t_ref}'.")
            continue
        seen_task_refs.add(t_ref)
        task_ref_to_id[t_ref] = f"tsk_{run_id[-6:]}_{idx}_{uuid4().hex[:4]}"

    adjacency: dict[str, list[str]] = {ref: [] for ref in seen_task_refs}
    in_degree: dict[str, int] = dict.fromkeys(seen_task_refs, 0)
    plan_id = f"pln_{uuid4().hex[:12]}"
    materialized_tasks: list[TaskSpec] = []

    for p_task in raw_plan.tasks:
        t_ref = p_task.task_ref.strip()
        if t_ref not in task_ref_to_id:
            continue
        if p_task.assigned_agent_ref not in agent_refs:
            errors.append(
                f"Task '{t_ref}' references unknown assigned_agent_ref "
                f"'{p_task.assigned_agent_ref}'."
            )
        cleaned_deliverables = [d.strip() for d in p_task.expected_deliverables if d.strip()]
        if not cleaned_deliverables:
            errors.append(f"Task '{t_ref}' must define at least one non-empty deliverable.")

        dep_ids: list[str] = []
        seen_deps: set[str] = set()
        for dep_ref in p_task.depends_on:
            dep_clean = dep_ref.strip()
            if dep_clean == t_ref:
                errors.append(f"Task '{t_ref}' cannot depend on itself.")
                continue
            if dep_clean not in task_ref_to_id:
                errors.append(f"Task '{t_ref}' depends on unknown task_ref '{dep_clean}'.")
                continue
            if dep_clean not in seen_deps:
                seen_deps.add(dep_clean)
                dep_ids.append(task_ref_to_id[dep_clean])
                adjacency[dep_clean].append(t_ref)
                in_degree[t_ref] += 1

        if p_task.assigned_agent_ref in agent_refs:
            materialized_tasks.append(
                TaskSpec(
                    task_id=task_ref_to_id[t_ref],
                    task_ref=t_ref,
                    run_id=run_id,
                    plan_id=plan_id,
                    title=p_task.title.strip(),
                    description=p_task.description.strip(),
                    assigned_agent_id=agent_refs[p_task.assigned_agent_ref].agent_id,
                    depends_on=dep_ids,
                    expected_outputs=cleaned_deliverables,
                    acceptance_criteria=[
                        c.strip() for c in p_task.acceptance_criteria if c.strip()
                    ],
                    status=TaskStatus.PENDING,
                    created_by="lead",
                )
            )

    queue: deque[str] = deque(ref for ref, deg in in_degree.items() if deg == 0)
    visited_count = 0
    while queue:
        current = queue.popleft()
        visited_count += 1
        for nxt in adjacency[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if seen_task_refs and visited_count != len(seen_task_refs):
        errors.append("Task dependency graph contains a cycle.")

    requirements = [r.strip() for r in raw_plan.user_requirements if r.strip()]
    if require_deliverables and len(requirements) != len(raw_plan.user_requirements):
        errors.append("Every numbered user requirement must contain text.")
    if require_deliverables and not raw_plan.deliverables:
        errors.append("A non-empty deliverable checklist is required for every new plan.")
    elif raw_plan.deliverables is not None:
        req_ids = {f"req_{i}" for i in range(1, len(requirements) + 1)}
        assigned_req_ids = {d.requirement_ref for d in raw_plan.deliverables}
        deliverable_ids = {d.deliverable_id for d in raw_plan.deliverables}
        if req_ids != assigned_req_ids:
            errors.append("Deliverables must cover every numbered user requirement.")
        if len(deliverable_ids) != len(raw_plan.deliverables):
            errors.append("Deliverable IDs must be unique.")
        for d in raw_plan.deliverables:
            if d.task_ref not in seen_task_refs or not d.text.strip():
                errors.append(f"Deliverable {d.deliverable_id} needs text and a valid task_ref.")

    if errors:
        raise PlanValidationError(errors)

    return ExecutionPlan(
        plan_id=plan_id,
        run_id=run_id,
        goal=raw_plan.goal.strip(),
        user_requirements=requirements,
        deliverables=raw_plan.deliverables or [],
        acceptance_criteria=[c.strip() for c in raw_plan.acceptance_criteria if c.strip()],
        agents=list(agent_refs.values()),
        tasks=materialized_tasks,
        assumptions=[a.strip() for a in raw_plan.assumptions if a.strip()],
        missing_information=[m.strip() for m in raw_plan.missing_information if m.strip()],
        created_by="lead",
    )


class LeadPlanner:
    """Generates, validates, optionally repairs (at most once), and persists ExecutionPlans."""

    def __init__(
        self,
        *,
        executor: ModelExecutor,
        database: Database,
        settings: CrewForgeSettings,
    ) -> None:
        self._executor = executor
        self._db = database
        self._settings = settings

    def _materialize(
        self, output: PlannerOutput | AssignmentPlan | DocumentPlan,
    ) -> PlannerOutput:
        if isinstance(output, DocumentPlan):
            # Reserve the planner itself and four calls for verification and bounded repair.
            partitions = min(
                self._settings.document_worker_max_partitions,
                self._settings.effective_max_workers, self._settings.effective_max_tasks,
                max(1, self._settings.max_model_calls_per_run - 5),
            )
            return output.materialize(partitions)
        return output.materialize() if isinstance(output, AssignmentPlan) else output

    async def create_plan(
        self,
        *,
        run_id: str,
        user_prompt: str,
        reconcile_documents: bool = False,
        run_deadline_monotonic: float | None = None,
    ) -> ExecutionPlan:
        """Generate and persist a validated ExecutionPlan for an arbitrary prompt."""
        system_prompt = build_planner_system_prompt(
            max_workers=self._settings.effective_max_workers,
            max_tasks=self._settings.effective_max_tasks,
            allowed_capabilities=self._settings.allowed_capabilities,
        )
        schema: type[PlannerOutput] | type[AssignmentPlan] | type[DocumentPlan] = PlannerOutput
        if self._settings.enable_compact_construction and self._settings.enable_v7_collaboration:
            schema = AssignmentPlan
            limit = min(self._settings.effective_max_tasks, self._settings.effective_max_workers)
            system_prompt = (
                f"Plan a direct answer using 1 to {limit} specialist assignments. Use one for "
                "a lookup and its explanation from the same records. A role is an occupation. "
                "Each assignment has role, instruction, outputs and prerequisite_assignments. "
                "Each output has text and kind. Write each requested result as "
                "a question or instruction, without supplying the answer. List each reason or "
                "uncertainty once in outputs. Split compound questions. Input facts are evidence. "
                "Include a prerequisite only when an earlier specialist's answer is needed, "
                "using 1-based positions. Review and synthesis already run automatically. "
                "Keep each instruction and output brief."
            )
        if reconcile_documents:
            schema = DocumentPlan
            system_prompt = (
                "List the distinct answers explicitly requested by the user, as short questions "
                "or deliverable descriptions. Split compound requests into separately checkable "
                "decisions, prerequisites, and explanations. Include "
                "evidence attribution in the same deliverable as each conclusion. Do not list "
                "document-by-document reading steps, policies, source names, or proposed answers. "
                "Do not create a separate citation deliverable; citations accompany each finding. "
                "For each deliverable provide a corresponding ordered array in subrequirements. "
                "Split compound obligations into independently quotable checks, including exactly "
                "which action, actor, eligibility, conditions, and conflicts the request asks for. "
                "For next actions separately ask who must act, what must be done, and under what "
                "conditions it counts. Do not supply the answer in the checklist."
            )
        planner_prompt = build_planner_user_prompt(user_prompt)

        previous_raw_json = ""
        validation_errors: list[str] = []

        try:
            res = await self._executor.execute_structured(
                run_id=run_id,
                actor="lead",
                operation="planner",
                prompt=planner_prompt,
                response_model=schema,
                system_prompt=system_prompt,
                run_deadline_monotonic=run_deadline_monotonic,
            )
            previous_raw_json = res.raw_text
            plan = validate_and_materialize_plan(
                run_id=run_id,
                raw_plan=self._materialize(res.parsed),
                settings=self._settings,
            )
        except (PlanValidationError, ProviderResponseError) as exc:
            validation_errors = (
                exc.errors if isinstance(exc, PlanValidationError) else [exc.message]
            )
            await self._db.append_event(
                ExecutionEvent(
                    run_id=run_id,
                    event_type="plan_validation_failed",
                    actor="lead",
                    message="Initial plan failed validation; attempting single budgeted repair.",
                    payload={"errors": validation_errors},
                )
            )
            repair_prompt = build_plan_repair_prompt(
                user_prompt=user_prompt,
                previous_plan_json=previous_raw_json or "{}",
                validation_errors=validation_errors,
            )
            repair_res = await self._executor.execute_structured(
                run_id=run_id,
                actor="lead",
                operation="plan_repair",
                reserve_calls_after=2 + int(self._settings.enable_independent_review),
                prompt=repair_prompt,
                response_model=schema,
                system_prompt=system_prompt,
                run_deadline_monotonic=run_deadline_monotonic,
            )
            plan = validate_and_materialize_plan(
                run_id=run_id,
                raw_plan=self._materialize(repair_res.parsed),
                settings=self._settings,
            )
            await self._db.append_event(
                ExecutionEvent(
                    run_id=run_id,
                    event_type="plan_repaired",
                    actor="lead",
                    message="Plan repair succeeded and passed validation.",
                    payload={"plan_id": plan.plan_id},
                )
            )

        await self.persist_plan(plan)
        return plan

    async def persist_plan(self, plan: ExecutionPlan) -> None:
        """Make a validated roster and task graph visible before any assignment runs."""
        await self._db.save_execution_plan(plan)
        await self._db.append_event(
            ExecutionEvent(
                run_id=plan.run_id,
                event_type="plan_created",
                actor="lead",
                message=(
                    f"Persisted execution plan with {len(plan.agents)} specialist(s) "
                    f"and {len(plan.tasks)} task(s)."
                ),
                payload={
                    "plan_id": plan.plan_id,
                    "roles": [a.role for a in plan.agents],
                    "task_refs": [t.task_ref for t in plan.tasks],
                    "assignments": [
                        {"task_id": t.task_id, "agent_id": t.assigned_agent_id,
                         "depends_on": t.depends_on}
                        for t in plan.tasks
                    ],
                    "capabilities": {a.agent_id: a.capabilities for a in plan.agents},
                    "call_limit": self._settings.max_model_calls_per_run,
                },
            )
        )
