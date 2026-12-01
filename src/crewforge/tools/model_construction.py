"""Compile named, bounded expressions into CrewForge's exact enumerators."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import Field

from crewforge.tools.arithmetic import _extract_word_number_spans
from crewforge.tools.discrete import (
    _BINARY,
    DiscreteProgram,
    Domain,
    Name,
    Rational,
    SmallInt,
    _Contract,
)
from crewforge.tools.portfolio import PortfolioProgram, Query, SumGroup, UpperBound

FormulaText = Annotated[str, Field(min_length=1, max_length=400)]
Requirement = Annotated[str, Field(min_length=1, max_length=480)]
_TOKEN = re.compile(
    r"[A-Za-z][A-Za-z0-9_]{0,23}|[0-9]{1,12}(?:\.[0-9]{1,12})?|<=|>=|==|[+*/=<>()\-,]|\s+"
)
_INFIX = {
    "=": (1, "eq"), "==": (1, "eq"), "<=": (1, "le"), ">=": (1, "ge"),
    "<": (1, "lt"), ">": (1, "gt"), "+": (2, "add"), "-": (2, "sub"),
    "*": (3, "mul"), "/": (3, "div"),
}
_OPERATORS = {op: 2 for op in _BINARY} | {
    "ge": 2, "gt": 2, "and": 2, "or": 2, "not": 1, "abs": 1, "if": 3, "indicator": 1,
}


class BoundParameter(_Contract):
    name: Name
    value: Rational
    source: str = Field(min_length=1, max_length=96)
    quote: str = Field(min_length=1, max_length=280)


class ModelBrief(_Contract):
    requirements: list[Requirement] = Field(min_length=1, max_length=16)
    parameters: list[BoundParameter] = Field(max_length=40)
    model_notes: list[Requirement] = Field(max_length=12)


class Formula(_Contract):
    name: Name
    expression: FormulaText


class DomainOverride(_Contract):
    name: Name
    lower: SmallInt
    upper: SmallInt


class ScenarioSpec(_Contract):
    name: Name
    overrides: list[DomainOverride] = Field(max_length=16)
    additional_constraints: list[FormulaText] = Field(max_length=16)


class NamedProgram(_Contract):
    domains: list[Domain] = Field(min_length=1, max_length=16)
    formulas: list[Formula] = Field(max_length=96)
    constraints: list[FormulaText] = Field(max_length=32)
    objective: FormulaText
    direction: Literal["min", "max"]


class NamedPortfolio(_Contract):
    domains: list[Domain] = Field(min_length=1, max_length=16)
    formulas: list[Formula] = Field(max_length=96)
    constraints: list[FormulaText] = Field(max_length=32)
    scenarios: list[ScenarioSpec] = Field(min_length=1, max_length=3)
    keys: list[Formula] = Field(min_length=1, max_length=8)
    columns: list[Formula] = Field(min_length=1, max_length=24)
    sums: list[SumGroup] = Field(max_length=8)
    bounds: list[UpperBound] = Field(max_length=16)
    project_suffix: int = Field(ge=0, le=15)
    queries: list[Query] = Field(min_length=1, max_length=12)


class ConstructionDraft(_Contract):
    programs: list[NamedProgram] = Field(max_length=3)
    portfolio: NamedPortfolio | None
    unresolved: list[Requirement] = Field(max_length=16)


def bind_parameters(brief: ModelBrief, sources: dict[str, str]) -> dict[str, str]:
    """Verify exact quotations and the presence of the asserted numeric literal."""
    params: dict[str, str] = {}
    for param in brief.parameters:
        if param.name in params or param.quote not in sources.get(param.source, ""):
            raise ValueError(f"Duplicate or ungrounded parameter {param.name}.")
        quote = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", param.quote)
        tokens = re.findall(r"(?<!\w)-?\d+(?:/\d+|\.\d+)?", quote)
        numbers = {
            Fraction(token) for token in tokens
            if "/" not in token or int(token.split("/")[1]) != 0
        }
        numbers.update(Fraction(value) for value, *_ in _extract_word_number_spans(param.quote))
        if Fraction(param.value) not in numbers:
            raise ValueError(f"Declared value of {param.name} is absent from its quotation.")
        params[param.name] = param.value
    return params


class Compiler:
    def __init__(self, domains, parameters, formulas):
        self.nodes: list[dict] = []
        self.cache: dict[tuple, int] = {}
        self.names: dict[str, int] = {}
        for domain in domains:
            self._define(domain.name, self._node("var", value=domain.name))
        for name, value in parameters.items():
            self._define(name, self._node("number", value=value))
        for formula in formulas:
            try:
                self._define(formula.name, self.expression(formula.expression))
            except ValueError as exc:
                raise ValueError(f"Formula {formula.name}: {exc}") from exc

    def _define(self, name, index):
        if name in self.names:
            raise ValueError(f"Duplicate name {name}.")
        self.names[name] = index

    def _node(self, op, args=(), *, value=None):
        key = op, args, value
        if key not in self.cache:
            if len(self.nodes) >= 160:
                raise ValueError("Compiled expression graph exceeds 160 nodes.")
            self.cache[key] = len(self.nodes)
            self.nodes.append({"op": op, "args": list(args), "value": value})
        return self.cache[key]

    def expression(self, expression: str) -> int:
        if len(expression) > 400:
            raise ValueError("Expression exceeds 400 characters.")
        parts = _TOKEN.findall(expression)
        if "".join(parts) != expression:
            raise ValueError("Invalid expression token.")
        tokens = [part for part in parts if not part.isspace()]
        cursor = 0

        def peek():
            return tokens[cursor] if cursor < len(tokens) else None

        def take(expected=None):
            nonlocal cursor
            value = peek()
            if value is None or (expected is not None and value != expected):
                raise ValueError(f"Expected {expected or 'an operand'} at token {cursor + 1}.")
            cursor += 1
            return value

        def operation(name, args):
            if name in {"ge", "gt"}:
                return self._node("le" if name == "ge" else "lt", tuple(reversed(args)))
            if name == "indicator":
                return self._node("if", (args[0], self._node("number", value="1"),
                                         self._node("number", value="0")))
            return self._node(name, tuple(args))

        def parse(depth=0, precedence=1):
            if depth >= 16:
                raise ValueError("Expression nesting exceeds 16.")
            token = take()
            if token == "(":
                left = parse(depth + 1)
                take(")")
            elif token == "-":
                if (peek() or "").isdigit():
                    left = self._node("number", value="-" + take())
                else:
                    left = self._node("sub", (self._node("number", value="0"), parse(depth + 1, 4)))
            elif token[0].isdigit():
                left = self._node("number", value=str(Fraction(token)))
            elif peek() == "(":
                if token not in _OPERATORS:
                    raise ValueError(f"Operator {token} is not allowed.")
                take("(")
                args = []
                for index in range(_OPERATORS[token]):
                    if index:
                        take(",")
                    args.append(parse(depth + 1))
                take(")")
                left = operation(token, args)
            elif token in self.names:
                left = self.names[token]
            else:
                raise ValueError(f"Unknown or forward expression reference {token}.")
            while peek() in _INFIX:
                rank, name = _INFIX[peek()]
                if rank < precedence:
                    break
                take()
                right = parse(depth + 1, rank + 1)
                left = operation(name, [left, right])
            return left

        # Preserve the compact literal representation used by existing certificates.
        if re.fullmatch(r"-?[0-9]{1,12}/[1-9][0-9]{0,11}", expression.strip()):
            return self._node("number", value=expression.strip())
        result = parse()
        if cursor != len(tokens):
            raise ValueError("Unexpected trailing expression tokens.")
        return result

    def program(self, domains, constraints, objective, direction, *, report_columns=None):
        guards = []
        for index, expression in enumerate(constraints):
            try:
                guards.append(self.expression(expression))
            except ValueError as exc:
                raise ValueError(f"Constraint {index + 1} ({expression}): {exc}") from exc
        try:
            target = self.expression(objective)
        except ValueError as exc:
            raise ValueError(f"Objective ({objective}): {exc}") from exc
        return DiscreteProgram(
            domains=domains, nodes=self.nodes, constraints=guards, objective=target,
            direction=direction,
            report_columns={label: self.expression(expr)
                            for label, expr in (report_columns or {}).items()},
        )


def compile_construction(
    draft: ConstructionDraft, parameters: dict[str, str],
) -> tuple[list[DiscreteProgram], PortfolioProgram | None]:
    if draft.portfolio is not None and draft.programs:
        raise ValueError("Provide named programs or one named portfolio.")
    if draft.portfolio is None:
        return [
            Compiler(p.domains, parameters, p.formulas).program(
                p.domains, p.constraints, p.objective, p.direction,
            )
            for p in draft.programs
        ], None
    spec = draft.portfolio
    scenarios = []
    for scenario in spec.scenarios:
        overrides = {d.name: d for d in scenario.overrides}
        if len(overrides) != len(scenario.overrides) or set(overrides) - {
            d.name for d in spec.domains
        }:
            raise ValueError(f"Duplicate or unknown domain override in {scenario.name}.")
        domains = [
            Domain.model_validate(overrides[d.name].model_dump()) if d.name in overrides else d
            for d in spec.domains
        ]
        compiler = Compiler(domains, parameters, spec.formulas)
        keys = [{"name": f.name, "node": compiler.expression(f.expression)} for f in spec.keys]
        columns = [
            {"name": f.name, "node": compiler.expression(f.expression)} for f in spec.columns
        ]
        scenarios.append({
            "name": scenario.name, "keys": keys, "columns": columns, "sums": spec.sums,
            "bounds": spec.bounds, "project_suffix": spec.project_suffix,
            "program": compiler.program(
                domains, [*spec.constraints, *scenario.additional_constraints], "0", "min",
            ),
        })
    return [], PortfolioProgram(scenarios=scenarios, queries=spec.queries)
