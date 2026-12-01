"""Bounded exact enumeration for validated integer optimization programs."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import operator
import re
import time
from collections.abc import Callable
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic.json_schema import SkipJsonSchema

from crewforge.schemas import Claim, ToolExecutionRecord

MAX_STATES = 120_000
MAX_SECONDS = 1.0
MAX_WITNESSES = 4
Name = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,23}$")]
Index = Annotated[int, Field(ge=0, le=159)]
SmallInt = Annotated[int, Field(ge=-100_000, le=100_000)]
Rational = Annotated[str, Field(pattern=r"^-?[0-9]{1,12}(/[1-9][0-9]{0,11})?$")]
Opcode = Literal[
    "number", "var", "add", "sub", "mul", "div", "min", "max", "abs",
    "le", "lt", "eq", "and", "or", "not", "if",
]
Status = Literal["proven_optimal", "feasible", "infeasible", "unknown"]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Domain(_Contract):
    name: Name
    lower: SmallInt
    upper: SmallInt


class Node(_Contract):
    op: Opcode
    args: list[Index] = Field(max_length=3)
    value: str | None = Field(default=None, max_length=26)


_BINARY = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv,
    "min": min, "max": max, "le": operator.le, "lt": operator.lt, "eq": operator.eq,
}


class DiscreteProgram(_Contract):
    """Expression DAG using zero-based backward references into nodes."""

    label: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9 ()/,+.-]{0,79}$")] | None = None
    domains: list[Domain] = Field(min_length=1, max_length=16)
    nodes: list[Node] = Field(min_length=1, max_length=160)
    constraints: list[Index] = Field(max_length=32)
    objective: Index
    direction: Literal["min", "max"]
    parameter: Name | None = None
    sweep: list[Rational] = Field(default_factory=list, max_length=24)

    report_columns: SkipJsonSchema[
        dict[Annotated[str, Field(pattern=r"^[a-z ]{1,48}$")], Index]
    ] = Field(default_factory=dict, exclude_if=lambda columns: not columns, max_length=8)

    @model_validator(mode="after")
    def valid_program(self) -> DiscreteProgram:
        names = {domain.name for domain in self.domains}
        if len(names) != len(self.domains) or self.parameter in names:
            raise ValueError("Duplicate variable or parameter name")
        if any(not 0 <= d.upper - d.lower <= 499 for d in self.domains):
            raise ValueError("Every domain needs 1 to 500 integer values")
        if bool(self.parameter) != bool(self.sweep):
            raise ValueError("The sweep values and its parameter must be supplied together")
        if len(set(map(Fraction, self.sweep))) != len(self.sweep):
            raise ValueError("Duplicate sweep point")
        names.add(self.parameter)
        types: list[bool] = []  # True denotes Boolean, False denotes numeric.
        for idx, node in enumerate(self.nodes):
            arity = {"number": 0, "var": 0, "not": 1, "abs": 1, "if": 3}.get(node.op, 2)
            if len(node.args) != arity or any(i >= idx for i in node.args):
                raise ValueError("Wrong arity or non-backward expression reference")
            args = tuple(types[i] for i in node.args)
            if node.op == "number":
                if not re.fullmatch(r"-?[0-9]{1,12}(/[1-9][0-9]{0,11})?", node.value or ""):
                    raise ValueError("Invalid exact rational literal")
            elif node.op == "var":
                if node.value is None or node.value not in names:
                    raise ValueError("Unknown variable")
            elif node.value is not None:
                raise ValueError("Only literal and variable nodes can have a value")
            if node.op in {"and", "or", "not"} and not all(args):
                raise ValueError("Boolean operands required")
            if node.op == "if" and args != (True, False, False):
                raise ValueError("A piecewise node needs a condition and two numeric branches")
            if node.op in {*_BINARY, "abs"} and any(args):
                raise ValueError("Numeric operands required")
            types.append(node.op in {"le", "lt", "eq", "and", "or", "not"})
        if any(i >= len(types) or not types[i] for i in self.constraints):
            raise ValueError("Constraints must reference Boolean expressions")
        if self.objective >= len(types) or types[self.objective]:
            raise ValueError("Objective must reference a numeric expression")
        if any(index >= len(types) or types[index] for index in self.report_columns.values()):
            raise ValueError("Report columns must reference numeric expressions")
        return self


class SearchPoint(_Contract):
    parameter_value: str | None
    status: Status
    objective: str | None = None
    witnesses: list[dict[Name, SmallInt]] = Field(default_factory=list, max_length=MAX_WITNESSES)
    tied_count: int = Field(default=0, ge=0, le=MAX_STATES)
    examined: int = Field(default=0, ge=0, le=MAX_STATES)
    pruned: int = Field(default=0, ge=0)
    feasible_count: int = Field(default=0, ge=0, le=MAX_STATES)
    reason: Literal[
        "search_space_limit", "time_limit", "undefined_or_oversized_arithmetic",
    ] | None = None


class SearchCertificate(_Contract):
    program_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    label: str | None = Field(default=None, max_length=80)
    states_per_point: int = Field(ge=1)
    points: list[SearchPoint] = Field(min_length=1, max_length=24)


def _evaluator(
    program: DiscreteProgram, bindings: dict[str, Fraction],
    literals: dict[int, Fraction] | None = None,
) -> Callable[[int], Fraction | bool]:
    if literals is None:
        literals = {i: Fraction(n.value) for i, n in enumerate(program.nodes) if n.op == "number"}
    values: dict[int, Fraction | bool] = {}

    def visit(index: int) -> Fraction | bool:
        if index in values:
            return values[index]
        node = program.nodes[index]
        args = node.args
        if node.op == "number":
            result = literals[index]
        elif node.op == "var":
            result = bindings[node.value]
        elif node.op == "if":
            result = visit(args[1] if visit(args[0]) else args[2])
        elif node.op == "and":
            result = bool(visit(args[0]) and visit(args[1]))
        elif node.op == "or":
            result = bool(visit(args[0]) or visit(args[1]))
        elif node.op == "not":
            result = not visit(args[0])
        elif node.op == "abs":
            result = abs(visit(args[0]))
        else:
            result = _BINARY[node.op](visit(args[0]), visit(args[1]))
        if isinstance(result, Fraction) and max(
            result.numerator.bit_length(), result.denominator.bit_length(),
        ) > 128:
            raise ArithmeticError("Exact intermediate exceeds magnitude limit")
        values[index] = result
        return result

    return visit


def _evaluate(
    program: DiscreteProgram, bindings: dict[str, Fraction], literals: dict[int, Fraction],
) -> Fraction | None:
    visit = _evaluator(program, bindings, literals)
    if all(visit(index) for index in program.constraints):
        return visit(program.objective)
    return None


def excluded_examples(program: DiscreteProgram, deadline: float) -> dict[int, dict[str, int]]:
    """Find one assignment excluded solely by each guard for the source auditor."""
    domains = [range(d.lower, d.upper + 1) for d in program.domains]
    if program.parameter or not program.constraints or math.prod(map(len, domains)) > 2048:
        return {}
    stop = min(deadline, time.monotonic() + 0.05)
    examples: dict[int, dict[str, int]] = {}
    names = [domain.name for domain in program.domains]
    literals = {i: Fraction(n.value) for i, n in enumerate(program.nodes) if n.op == "number"}
    for values in itertools.product(*domains):
        if time.monotonic() >= stop or len(examples) == len(program.constraints):
            break
        assignment = dict(zip(names, values, strict=True))
        visit = _evaluator(program, {k: Fraction(v) for k, v in assignment.items()}, literals)
        try:
            excluded = [i for i, node in enumerate(program.constraints) if not visit(node)]
        except ArithmeticError:
            continue
        if len(excluded) == 1:
            examples.setdefault(excluded[0], assignment)
    return examples


def enumerate_discrete(
    program: DiscreteProgram, *, deadline: float | None = None,
) -> SearchCertificate:
    """Enumerate exactly. Only complete searches can prove optimality or infeasibility."""
    # Revalidate once even if an in-process caller mutated a list inside a frozen model.
    program = DiscreteProgram.model_validate_json(program.model_dump_json())
    domains = [range(d.lower, d.upper + 1) for d in program.domains]
    state_count = math.prod(map(len, domains))
    digest = hashlib.sha256(program.model_dump_json().encode()).hexdigest()
    points = []
    sweep = program.sweep or [None]
    stop = min(time.monotonic() + MAX_SECONDS, deadline if deadline is not None else math.inf)
    from crewforge.tools.constraint_bounds import infer_bounds

    propagation = infer_bounds(program)
    can_prune = bool(propagation.sums or propagation.upper_pairs)
    too_large = not can_prune and state_count * len(sweep) > MAX_STATES
    literals = {i: Fraction(n.value) for i, n in enumerate(program.nodes) if n.op == "number"}
    names = [d.name for d in program.domains]
    better = operator.lt if program.direction == "min" else operator.gt
    lows = {d.name: d.lower for d in program.domains}
    highs = {d.name: d.upper for d in program.domains}
    visits = 0

    class EnumerationLimit(Exception):
        pass

    def pruned_assignments(index: int, partial: dict[str, int]):
        nonlocal visits
        visits += 1
        if visits > MAX_STATES or time.monotonic() >= stop:
            raise EnumerationLimit
        if index == len(names):
            yield tuple(partial[n] for n in names)
            return
        name = names[index]
        lo, hi = propagation.interval(name, partial, lows, highs)
        for value in range(lo, hi + 1):
            partial[name] = value
            yield from pruned_assignments(index + 1, partial)
        partial.pop(name, None)

    for p in sweep:
        best = None
        examined = feasible_count = ties = 0
        witnesses: list[dict[str, int]] = []
        failure = "search_space_limit" if too_large else None
        if not failure:
            assignments = pruned_assignments(0, {}) if can_prune else itertools.product(*domains)
            try:
                for values in assignments:
                    if time.monotonic() >= stop:
                        failure = "time_limit"
                        break
                    bindings = {name: Fraction(v) for name, v in zip(names, values, strict=True)}
                    if p is not None:
                        bindings[program.parameter] = Fraction(p)
                    try:
                        value = _evaluate(program, bindings, literals)
                    except ArithmeticError:
                        failure = "undefined_or_oversized_arithmetic"
                        break
                    examined += 1
                    if value is None:
                        continue
                    feasible_count += 1
                    if best is None or better(value, best):
                        best, witnesses, ties = value, [], 0
                    if value == best:
                        ties += 1
                        if len(witnesses) < MAX_WITNESSES:
                            witnesses.append(dict(zip(names, values, strict=True)))
            except EnumerationLimit:
                failure = "time_limit" if time.monotonic() >= stop else "search_space_limit"
        status: Status
        if failure:
            status = "feasible" if witnesses else "unknown"
        else:
            status = "proven_optimal" if witnesses else "infeasible"
        points.append(SearchPoint(
            parameter_value=p, status=status, objective=str(best) if best is not None else None,
            witnesses=witnesses, tied_count=ties, examined=examined,
            feasible_count=feasible_count, reason=failure,
            pruned=state_count - examined if can_prune and not failure else 0,
        ))
    return SearchCertificate(
        program_sha256=digest, label=program.label, states_per_point=state_count, points=points,
    )


def _adjacent_minimum_proof(program: DiscreteProgram, certificate: SearchCertificate) -> str:
    """Explain a failed predecessor using exact values from a simple lower bound."""
    if len(program.domains) != 1 or program.parameter or program.direction != "min":
        return ""
    domain = program.domains[0]
    point = certificate.points[0]
    objective = program.nodes[program.objective]
    if (point.status != "proven_optimal" or not point.witnesses
            or objective.op != "var" or objective.value != domain.name):
        return ""
    count = point.witnesses[0][domain.name]
    if count <= domain.lower:
        return ""
    for index in program.constraints:
        node = program.nodes[index]
        if node.op != "le":
            continue
        threshold, total = (program.nodes[i] for i in node.args)
        if threshold.op != "number" or total.op != "mul":
            continue
        factors = [program.nodes[i] for i in total.args]
        variable = next((v for v in factors if v.op == "var" and v.value == domain.name), None)
        rate = next((v for v in factors if v.op == "number"), None)
        if variable is None or rate is None:
            continue
        required, per_unit = Fraction(threshold.value), Fraction(rate.value)
        previous, chosen = (count - 1) * per_unit, count * per_unit
        if per_unit > 0 and previous < required <= chosen:
            name = domain.name.replace("_", " ")
            return (
                f"Minimum: {count} {name}. "
                f"{count} × {per_unit} = {chosen}, meeting the required {required}. "
                f"One fewer ({count - 1} {name}) gives {count - 1} × {per_unit} = {previous}, "
                f"below {required}, so it is infeasible."
            )
    return ""


def render_certificates(
    certificates: list[SearchCertificate] | tuple[SearchCertificate, ...],
    programs: list[DiscreteProgram] | None = None,
) -> str:
    sections = []
    for index, cert in enumerate(certificates):
        proof = _adjacent_minimum_proof(programs[index], cert) if programs else ""
        body = render_certificate(cert)
        if proof:
            body = f"{proof}\n{body}"
        if programs and (columns := programs[index].report_columns):
            model = programs[index]
            for point in cert.points:
                if point.status != "proven_optimal" or not point.witnesses or model.parameter:
                    continue
                for witness in point.witnesses:
                    visit = _evaluator(model, {name: Fraction(value)
                                              for name, value in witness.items()})
                    usage = ", ".join(f"{label}: {visit(node)}" for label, node in columns.items())
                    assignment = ", ".join(f"{key}={value}" for key, value in witness.items())
                    body += f"\nResource usage for {assignment}: {usage}."
                body += (
                    f"\nAmong all {cert.states_per_point} bounded choices, "
                    f"{point.feasible_count} met every constraint. The reported score is the "
                    "best among those feasible choices."
                )
        sections.append(f"{cert.label or f'Search {index + 1}'}:\n{body}")
    return "\n".join(sections)


def matches_search_record(record: ToolExecutionRecord, claim: Claim) -> bool:
    if (
        record.tool_name != "bounded_discrete" or not record.success
        or not record.inputs_grounded or record.formula_appropriate is not True
        or record.run_id != claim.run_id or record.actor != claim.author_agent_id
        or record.task_id != claim.task_id or not claim.evidence_ids
    ):
        return False
    data = record.provenance_details.get("certificate", {})
    if not isinstance(data, dict):
        return False
    if data.get("portfolio_program") is not None:
        from crewforge.tools.portfolio import (
            PortfolioCertificate,
            PortfolioProgram,
            portfolio_digest,
            render_portfolio,
        )

        try:
            program = PortfolioProgram.model_validate(data["portfolio_program"])
            result = PortfolioCertificate.model_validate_json(
                json.dumps(data.get("portfolio_result")),
            )
        except ValidationError:
            return False
        memo = data.get("memo", "")
        return (
            result.complete and result.model_sha256 == portfolio_digest(program)
            and [q.name for q in result.queries] == [q.name for q in program.queries]
            and isinstance(memo, str) and len(memo) <= 3500
            and data.get("evidence_ids") == claim.evidence_ids
            and data.get("rendered") == claim.statement == render_portfolio(result, memo)
        )
    programs, results = data.get("programs"), data.get("results")
    if not isinstance(programs, list) or not isinstance(results, list):
        return False
    if not 1 <= len(programs) == len(results) <= 3:
        return False
    try:
        parsed = [SearchCertificate.model_validate(value) for value in results]
        models = [DiscreteProgram.model_validate(p) for p in programs]
    except ValidationError:
        return False
    return (
        data.get("evidence_ids") == claim.evidence_ids
        and all(_certificate_matches(p, c) for p, c in zip(models, parsed, strict=True))
        and data.get("rendered") == claim.statement
        and claim.statement in (render_certificates(parsed), render_certificates(parsed, models))
    )


def _certificate_matches(program: DiscreteProgram, certificate: SearchCertificate) -> bool:
    """Check persisted result shape and recompute witness values without repeating the search."""
    bounds = {d.name: (d.lower, d.upper) for d in program.domains}
    literals = {i: Fraction(n.value) for i, n in enumerate(program.nodes) if n.op == "number"}
    size = math.prod(upper - lower + 1 for lower, upper in bounds.values())
    if (
        certificate.program_sha256 != hashlib.sha256(program.model_dump_json().encode()).hexdigest()
        or certificate.label != program.label or certificate.states_per_point != size
        or [point.parameter_value for point in certificate.points] != (program.sweep or [None])
    ):
        return False
    from crewforge.tools.constraint_bounds import infer_bounds

    propagation = infer_bounds(program)
    can_prune = bool(propagation.sums or propagation.upper_pairs)
    oversized = not can_prune and size * len(certificate.points) > MAX_STATES
    for point in certificate.points:
        if (
            not can_prune and oversized != (point.reason == "search_space_limit")
            or oversized and point.examined
            or (point.pruned and (not can_prune or point.reason))
        ):
            return False
        complete = point.status in {"proven_optimal", "infeasible"}
        has_witness = point.status in {"proven_optimal", "feasible"}
        if (
            complete != (point.reason is None)
            or (complete and point.examined + point.pruned != size)
            or not 0 <= point.tied_count <= point.feasible_count <= point.examined <= size
            or len(point.witnesses) != min(point.tied_count, MAX_WITNESSES)
            or has_witness != bool(point.witnesses)
            or has_witness != (point.objective is not None)
            or has_witness != bool(point.feasible_count)
        ):
            return False
        for witness in point.witnesses:
            if witness.keys() != bounds.keys() or any(
                not bounds[name][0] <= value <= bounds[name][1] for name, value in witness.items()
            ):
                return False
            bindings = {name: Fraction(value) for name, value in witness.items()}
            if program.parameter is not None:
                bindings[program.parameter] = Fraction(point.parameter_value)
            try:
                objective = _evaluate(program, bindings, literals)
            except ArithmeticError:
                return False
            if objective is None or str(objective) != point.objective:
                return False
    return True


def render_certificate(certificate: SearchCertificate) -> str:
    """Render results without a model-generated allocation or optimality claim."""
    lines = []
    for point in certificate.points:
        label = (
            f"At parameter {point.parameter_value}: " if point.parameter_value is not None else ""
        )
        detail = f"examined {point.examined} of {certificate.states_per_point} assignments"
        if point.pruned:
            detail += f", excluded {point.pruned} by explicit constraints"
        if point.status == "infeasible":
            text = f"no feasible assignment ({detail})"
        elif point.status == "unknown":
            text = f"result unknown, {point.reason} ({detail})"
        else:
            witnesses = "; ".join(
                ", ".join(f"{key}={value}" for key, value in witness.items())
                for witness in point.witnesses
            )
            label_optimal = (
                "proven optimum" if point.status == "proven_optimal"
                else "feasible, not proven optimal"
            )
            text = (
                f"{label_optimal} {point.objective}; {point.tied_count} tied assignments "
                f"found ({detail}); witnesses: {witnesses}"
            )
        lines.append(label + text + ".")
    return "\n".join(lines)
