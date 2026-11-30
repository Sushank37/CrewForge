"""Bounded exact scenario tables and shared-key minimax queries."""

from __future__ import annotations

import hashlib
import math
import time
from fractions import Fraction
from typing import Literal

from pydantic import Field, model_validator

from crewforge.tools.discrete import DiscreteProgram, Index, Name, SmallInt, _Contract, _evaluator

MAX_VISITS = 120_000
MAX_ROWS = 8_000
MAX_REDUCTIONS = 500_000
MAX_SECONDS = 3.0
MAX_SHOWN = 8
MAX_RESULT_WITNESSES = 900
MAX_RENDERED = 32_000


class SumGroup(_Contract):
    variables: list[Name] = Field(min_length=1, max_length=16)
    total: SmallInt


class UpperBound(_Contract):
    variable: Name
    at_most: Name


class NamedNode(_Contract):
    name: Name
    node: Index


class Scenario(_Contract):
    name: Name
    program: DiscreteProgram
    keys: list[NamedNode] = Field(min_length=1, max_length=8)
    columns: list[NamedNode] = Field(min_length=1, max_length=24)
    sums: list[SumGroup] = Field(default_factory=list, max_length=8)
    bounds: list[UpperBound] = Field(default_factory=list, max_length=16)
    # An existential suffix gives one feasible witness per prefix. Keys and metrics
    # must be invariant under suffix choices.
    project_suffix: int = Field(default=0, ge=0, le=15)

    @model_validator(mode="after")
    def validate_table(self) -> Scenario:
        names = [d.name for d in self.program.domains]
        prefix = set(names[:len(names) - self.project_suffix])
        if self.program.parameter or not prefix:
            raise ValueError("Invalid table projection, grouping or parameter")
        for fields in (self.keys, self.columns):
            if len({field.name for field in fields}) != len(fields):
                raise ValueError("Duplicate key or column names")
        groups = [n for g in self.sums for n in g.variables]
        if len(set(groups)) != len(groups) or set(groups) - set(names):
            raise ValueError("Sum groups must be disjoint and use declared variables")
        bounded = [b.variable for b in self.bounds]
        if len(set(bounded)) != len(bounded) or any(
            b.variable not in names or b.at_most not in names
            or names.index(b.at_most) >= names.index(b.variable) for b in self.bounds
        ):
            raise ValueError("A dependent upper bound must reference an earlier variable")
        dependencies = []
        for node in self.program.nodes:
            dependencies.append(
                {node.value} if node.op == "var"
                else set().union(*(dependencies[i] for i in node.args)),
            )
        for node in [field.node for field in [*self.keys, *self.columns]]:
            if node >= len(dependencies) or not dependencies[node] <= prefix:
                raise ValueError("Keys and metrics must depend only on the enumerated prefix")
        return self


class Metric(_Contract):
    column: Name
    subtract_parameter_times: Name | None = None


class NamedMetric(_Contract):
    name: Name
    metric: Metric


class Ceiling(_Contract):
    metric: Metric
    upper: SmallInt | None = None
    lower: SmallInt | None = None

    @model_validator(mode="after")
    def validate_bound(self) -> Ceiling:
        if self.lower is None and self.upper is None:
            raise ValueError("A numeric metric bound needs at least one endpoint")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("Metric interval is empty")
        return self


class KeySelection(_Contract):
    query: Name
    scenario: Name


class Leg(_Contract):
    scenario: Name
    objective: Metric
    limits: list[Ceiling] = Field(max_length=8)
    report: list[NamedMetric] = Field(default_factory=list, max_length=8)


class Query(_Contract):
    name: Name
    legs: list[Leg] = Field(min_length=1, max_length=3)
    mode: Literal["separate", "common"]
    show: Literal["all_keys", "optimal_keys"]
    required_keys: list[Name] | None = Field(default=None, max_length=8)
    required_keys_from: KeySelection | None = None
    sweep: list[SmallInt] = Field(default_factory=list, max_length=64)


class PortfolioProgram(_Contract):
    scenarios: list[Scenario] = Field(min_length=1, max_length=3)
    queries: list[Query] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def validate_queries(self) -> PortfolioProgram:
        scenarios = {s.name: s for s in self.scenarios}
        if len(scenarios) != len(self.scenarios):
            raise ValueError("Scenario names must be unique")
        if len({q.name for q in self.queries}) != len(self.queries):
            raise ValueError("Query names must be unique")
        previous: dict[str, Query] = {}
        for q in self.queries:
            if q.required_keys_from:
                ref = q.required_keys_from
                prior = previous.get(ref.query)
                if (
                    q.required_keys is not None or prior is None or prior.sweep
                    or prior.mode != "separate" or prior.show != "optimal_keys"
                    or ref.scenario not in {leg.scenario for leg in prior.legs}
                ):
                    raise ValueError("Query must refer to an earlier scenario optimum")
            previous[q.name] = q
            if (len(set(q.sweep)) != len(q.sweep)
                    or len({leg.scenario for leg in q.legs}) != len(q.legs)):
                raise ValueError("Sweep points and query legs must be unique")
            elif q.mode == "common" and q.show == "all_keys":
                raise ValueError("Use a separate query for full per-key scenario results")
            key_names = None
            for leg in q.legs:
                scenario = scenarios.get(leg.scenario)
                if scenario is None:
                    raise ValueError("Query references an undeclared scenario")
                names = {field.name for field in scenario.keys}
                if key_names is not None and names != key_names:
                    raise ValueError("Scenario legs must expose the same grouping keys")
                key_names = names
                if q.required_keys is not None and (
                    len(set(q.required_keys)) != len(q.required_keys)
                    or set(q.required_keys) - key_names
                ):
                    raise ValueError("Invalid required keys")
                if len({field.name for field in leg.report}) != len(leg.report):
                    raise ValueError("Duplicate report metric name")
                columns = {field.name for field in scenario.columns}
                metrics = [
                    leg.objective, *(lim.metric for lim in leg.limits),
                    *(field.metric for field in leg.report),
                ]
                for metric in metrics:
                    if metric.column not in columns or (
                        metric.subtract_parameter_times is not None
                        and (not q.sweep or metric.subtract_parameter_times not in columns)
                    ):
                        raise ValueError("Query references an undefined metric or parameter")
        return self


class Witness(_Contract):
    assignment: dict[Name, SmallInt]
    columns: dict[Name, str]


class Minimum(_Contract):
    keys: tuple[Name, ...]
    objective: str
    tie_count: int
    witnesses: tuple[Witness, ...]


class Point(_Contract):
    parameter: int | None
    scenarios: dict[Name, tuple[Minimum, ...]]
    # The set of operational keys is stored once per scenario in the certificate.
    # A key absent from the all_keys minimum table is financially infeasible.
    common: bool = False
    common_objective: str | None = None
    common_keys: tuple[tuple[Name, ...], ...] = ()


class QueryResult(_Contract):
    name: Name
    points: tuple[Point, ...]


class TableSummary(_Contract):
    row_count: int
    operational_keys: tuple[tuple[Name, ...], ...]


class PortfolioCertificate(_Contract):
    model_sha256: str
    complete: bool
    reason: str | None = None
    tables: dict[Name, TableSummary] = Field(default_factory=dict)
    queries: tuple[QueryResult, ...] = ()


def portfolio_digest(program: PortfolioProgram) -> str:
    return hashlib.sha256(program.model_dump_json().encode()).hexdigest()


class _Limit(Exception):
    pass


def _table(scenario: Scenario, stop: float) -> list[tuple[tuple[str, ...], Witness]]:
    domains = scenario.program.domains
    names = [domain.name for domain in domains]
    uppers = {domain.name: domain.upper for domain in domains}
    lowers = {domain.name: domain.lower for domain in domains}
    bounds = {b.variable: b.at_most for b in scenario.bounds}
    groups = {n: (g.variables, g.total) for g in scenario.sums for n in g.variables}
    prefix = len(names) - scenario.project_suffix
    assigned: dict[str, int] = {}
    rows = []
    visited = 0
    if scenario.project_suffix and math.prod(len(range(d.lower, d.upper + 1))
                                             for d in domains[:prefix]) > MAX_VISITS * 10:
        raise _Limit("prefix_search_limit")

    def walk(index: int) -> bool:
        nonlocal visited
        visited += 1
        if visited > MAX_VISITS or time.monotonic() >= stop:
            raise _Limit("table_visit_or_time_limit")
        if index == len(names):
            visit = _evaluator(scenario.program, {k: Fraction(v) for k, v in assigned.items()})
            if not all(visit(i) for i in scenario.program.constraints):
                return False
            key_values = {field.name: visit(field.node) for field in scenario.keys}
            if any(v not in (0, 1) for v in key_values.values()):
                raise _Limit("grouping_keys_must_be_boolean")
            keys = tuple(sorted(k for k, v in key_values.items() if v))
            values = {field.name: visit(field.node) for field in scenario.columns}
            if any(isinstance(value, bool) for value in values.values()):
                raise _Limit("metrics_must_be_numeric")
            rows.append((keys, Witness(
                assignment=assigned.copy(), columns={k: str(v) for k, v in values.items()},
            )))
            if len(rows) > MAX_ROWS:
                raise _Limit("table_row_limit")
            return True
        name = names[index]
        lower, upper = lowers[name], uppers[name]
        if name in bounds:
            upper = min(upper, assigned[bounds[name]])
        if name in groups:
            members, total = groups[name]
            spent = sum(assigned[m] for m in members if m in assigned)
            later = [m for m in members if m not in assigned and m != name]
            lower = max(lower, total - spent - sum(uppers[m] for m in later))
            upper = min(upper, total - spent - sum(lowers[m] for m in later))
        found = False
        for value in range(lower, upper + 1):
            assigned[name] = value
            if walk(index + 1):
                found = True
                if index >= prefix:
                    break
        assigned.pop(name, None)
        return found

    walk(0)
    return rows


def _metric(metric: Metric, columns: dict[str, Fraction], parameter: int | None) -> Fraction:
    value = columns[metric.column]
    if metric.subtract_parameter_times is not None and parameter is not None:
        value -= parameter * columns[metric.subtract_parameter_times]
    return value


def _within(bound: Ceiling, columns: dict[str, Fraction], parameter: int | None) -> bool:
    value = _metric(bound.metric, columns, parameter)
    return (bound.lower is None or bound.lower <= value) and (
        bound.upper is None or value <= bound.upper
    )


def _point(query: Query, parameter: int | None, tables: dict,
           eligible: set[tuple[str, ...]] | None) -> Point:
    minima: dict[str, dict[tuple[str, ...], Minimum]] = {}
    for leg in query.legs:
        groups: dict[tuple[str, ...], tuple[Fraction, int, list[Witness]]] = {}
        for keys, witness, columns in tables[leg.scenario]:
            if eligible is not None and keys not in eligible:
                continue
            if not all(_within(lim, columns, parameter) for lim in leg.limits):
                continue
            objective = _metric(leg.objective, columns, parameter)
            best, count, examples = groups.get(keys, (objective, 0, []))
            if objective < best:
                best, count, examples = objective, 0, []
            if objective == best:
                if len(examples) < MAX_SHOWN:
                    additions = {
                        field.name: str(_metric(field.metric, columns, parameter))
                        for field in leg.report
                    }
                    examples.append(witness.model_copy(update={
                        "columns": witness.columns | additions,
                    }) if additions else witness)
                groups[keys] = (best, count + 1, examples)
        minima[leg.scenario] = {
            keys: Minimum(keys=keys, objective=str(value), tie_count=count,
                          witnesses=tuple(examples))
            for keys, (value, count, examples) in sorted(groups.items())
        }
    shared: tuple[tuple[str, ...], ...] = ()
    common_value = None
    if query.mode == "common":
        intersection = set.intersection(*(set(m) for m in minima.values()))
        scores = {key: max(Fraction(m[key].objective) for m in minima.values())
                  for key in intersection}
        if scores:
            common_value = min(scores.values())
            shared = tuple(sorted(k for k, v in scores.items() if v == common_value))
        # Retain all feasible keys for threshold comparison, including losers.
        selected = {
            name: tuple(groups[k] for k in sorted(intersection))
            for name, groups in minima.items()
        }
    else:
        selected = {}
        for name, groups in minima.items():
            best = min((Fraction(m.objective) for m in groups.values()), default=None)
            selected[name] = tuple(
                m for m in groups.values() if query.show == "all_keys"
                or Fraction(m.objective) == best
            )
    return Point(parameter=parameter, scenarios=selected, common_keys=shared,
                 common=query.mode == "common",
                 common_objective=str(common_value) if common_value is not None else None)


def enumerate_portfolio(program: PortfolioProgram, *, deadline: float) -> PortfolioCertificate:
    program = PortfolioProgram.model_validate_json(program.model_dump_json())
    digest = portfolio_digest(program)
    stop = min(deadline, time.monotonic() + MAX_SECONDS)
    try:
        rows = {scenario.name: _table(scenario, stop) for scenario in program.scenarios}
        summary = {name: TableSummary(row_count=len(table), operational_keys=tuple(sorted(
            {keys for keys, _ in table},
        ))) for name, table in rows.items()}
        reductions = sum(
            max(1, len(q.sweep)) * sum(len(rows[leg.scenario]) for leg in q.legs)
            for q in program.queries
        )
        if reductions > MAX_REDUCTIONS:
            raise _Limit("query_size_limit")
        tables = {
            name: [(keys, w, {k: Fraction(v) for k, v in w.columns.items()}) for keys, w in table]
            for name, table in rows.items()
        }
        results: dict[str, QueryResult] = {}
        witnesses_kept = 0
        for query in program.queries:
            eligible = None
            if query.required_keys is not None:
                eligible = {tuple(sorted(query.required_keys))}
            if query.required_keys_from is not None:
                ref = query.required_keys_from
                eligible = {
                    m.keys for m in results[ref.query].points[0].scenarios[ref.scenario]
                }
                if len(eligible) > 1:
                    raise _Limit("prior_roster_tie_requires_explicit_choice")
            points = []
            for value in query.sweep or [None]:
                if time.monotonic() >= stop:
                    raise _Limit("query_time_limit")
                point = _point(query, value, tables, eligible)
                witnesses_kept += sum(
                    len(minimum.witnesses) for minima in point.scenarios.values()
                    for minimum in minima
                )
                if witnesses_kept > MAX_RESULT_WITNESSES:
                    raise _Limit("result_size_limit")
                points.append(point)
            results[query.name] = QueryResult(name=query.name, points=tuple(points))
        certificate = PortfolioCertificate(
            model_sha256=digest, complete=True, tables=summary, queries=tuple(results.values()),
        )
        if len(render_portfolio(certificate)) > MAX_RENDERED:
            raise _Limit("render_size_limit")
        return certificate
    except (_Limit, ArithmeticError) as exc:
        reason = str(exc) if isinstance(exc, _Limit) else "undefined_or_oversized_arithmetic"
        return PortfolioCertificate(model_sha256=digest, complete=False, reason=reason)


def render_portfolio(certificate: PortfolioCertificate, memo: str = "") -> str:
    """Render all results compactly. Full witnesses remain in the certificate."""
    if not certificate.complete:
        return f"Portfolio result unknown ({certificate.reason})."
    parts = []
    for name, summary in certificate.tables.items():
        keys = ", ".join("+".join(keys) or "empty" for keys in summary.operational_keys)
        parts.append(f"{name}: {summary.row_count} operational rows, exact keys {keys}.")
    for query in certificate.queries:
        points = []
        seen_witnesses = set()
        for point in query.points:
            legs = []
            for name, minima in point.scenarios.items():
                values = ", ".join(
                    f"{'+'.join(m.keys) or 'empty'}={m.objective}"
                    + (f" ({m.tie_count} local ties)" if m.tie_count > 1 else "")
                    for m in minima
                )
                legs.append(f"{name}: {values or 'infeasible'}")
                for minimum in minima:
                    shown = MAX_SHOWN if point.parameter is not None else 1
                    for witness in minimum.witnesses[:shown]:
                        identity = (name, tuple(witness.assignment.items()))
                        if point.parameter is not None and identity in seen_witnesses:
                            continue
                        seen_witnesses.add(identity)
                        assignment = ", ".join(f"{k}={v}" for k, v in witness.assignment.items())
                        metrics = ", ".join(f"{k}={v}" for k, v in witness.columns.items())
                        key = "+".join(minimum.keys) or "empty"
                        legs.append(f"{name} {key} [ {assignment} | {metrics} ]")
            if point.common and point.common_objective is None:
                points.append("No common feasible key." if point.parameter is None
                              else f"{point.parameter}: no common feasible key.")
                continue
            common = ""
            if point.common_objective is not None:
                keys = ", ".join("+".join(k) or "empty" for k in point.common_keys)
                common = f", shared optimum {point.common_objective} ({keys})"
            prefix = f"{point.parameter}: " if point.parameter is not None else ""
            points.append(prefix + " | ".join(legs) + common + ".")
        parts.append(f"{query.name.replace('_', ' ')}:\n" + "\n".join(points))
    return "\n\n".join([*([memo] if memo else []), *parts])
