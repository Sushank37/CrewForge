"""Source-indexed affine objective construction for bounded integer models."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from pydantic import Field

from crewforge.tools.discrete import DiscreteProgram, Name, _Contract

_NUMBER = re.compile(r"(?<![\w.])-?[0-9]{1,9}(?:/[1-9][0-9]{0,8}|\.[0-9]{1,9})?(?!\w|[./][0-9])")


@dataclass(frozen=True)
class NumericOccurrence:
    source: str
    text: str
    start: int
    end: int
    context: str

    def prompt_record(self, number: int) -> dict:
        return {"id": number, "value": self.text, "source": self.source, "context": self.context,
                "offset": [self.start, self.end]}


def index_objective_operands(sources: dict[str, str]) -> tuple[NumericOccurrence, ...]:
    """Assign stable IDs to exact numeric occurrences in the supplied source slices."""
    operands = []
    for source, text in sources.items():
        for match in _NUMBER.finditer(text):
            start, end = match.span()
            left = start
            while left > 0 and start - left < 100 and text[left - 1] not in ".!?\n":
                left -= 1
            right = end
            while right < len(text) and right - end < 100 and text[right] not in ".!?\n":
                right += 1
            operands.append(NumericOccurrence(source, match[0], start, end,
                                              text[left:right].strip()))
            if len(operands) >= 80:
                return tuple(operands)
    return tuple(operands)


class IndexedTerm(_Contract):
    variable: Name
    coefficient_id: int = Field(ge=1, le=80)


class IndexedObjective(_Contract):
    """Each coefficient selects an existing occurrence, never a model-transcribed number."""
    direction: Literal["min", "max"]
    terms: list[IndexedTerm] = Field(max_length=16)

    def bindings(self, operands: tuple[NumericOccurrence, ...]) -> list[dict]:
        return [
            operands[term.coefficient_id - 1].prompt_record(term.coefficient_id)
            | {"variable": term.variable}
            for term in self.terms if term.coefficient_id <= len(operands)
        ]

    def expression(self, variables: set[str], operands: tuple[NumericOccurrence, ...]) -> str:
        if not self.terms:
            raise ValueError("No source-indexed terms were specified.")
        seen = set()
        expressions = []
        for term in self.terms:
            if term.variable not in variables or term.variable in seen:
                raise ValueError(f"Objective variable is unknown or repeated: {term.variable}.")
            if term.coefficient_id > len(operands):
                raise ValueError(f"Objective source number {term.coefficient_id} does not exist.")
            seen.add(term.variable)
            coefficient = Fraction(operands[term.coefficient_id - 1].text)
            # Division syntax makes a rational coefficient unambiguous inside a product.
            expressions.append(f"({coefficient})*{term.variable}")
        return "+".join(expressions)


def bound_activity_columns(program: DiscreteProgram, excerpts: list[str]) -> dict[str, int]:
    """Report the activity side of an explicit bound with an unambiguous source unit label."""
    columns = {}
    ambiguous = set()
    for index, excerpt in zip(program.constraints, excerpts, strict=True):
        guard = program.nodes[index]
        if guard.op not in {"le", "lt", "eq"}:
            continue
        left, right = guard.args
        literal, activity = (left, right) if program.nodes[left].op == "number" else (right, left)
        bound = program.nodes[literal]
        if bound.op != "number" or program.nodes[activity].op not in {"add", "sub", "mul"}:
            continue
        labels = set()
        for match in _NUMBER.finditer(excerpt):
            if Fraction(match[0]) != Fraction(bound.value):
                continue
            tail = re.split(r"[.,;!?]|\s+and\s+(?=[0-9])", excerpt[match.end():], maxsplit=1)[0]
            tail = re.sub(r"\s+(?:is|are) available$", "", tail.strip(), flags=re.I)
            if re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){0,4}", tail) and len(tail) <= 48:
                labels.add(tail.lower())
        if len(labels) == 1:
            label = labels.pop()
            if label in columns and columns[label] != activity:
                ambiguous.add(label)
            columns[label] = activity
    return {name: node for name, node in list(columns.items())[:8] if name not in ambiguous}


class ConstraintTerm(_Contract):
    variable: Name
    coefficient_id: int | None = Field(default=None, ge=1, le=80)


class IndexedConstraint(_Contract):
    """Exact comparison with separate source IDs for bound and per-variable rates."""

    terms: list[ConstraintTerm] = Field(min_length=1, max_length=16)
    relation: Literal["at_most", "at_least", "equal"]
    bound_id: int | None = Field(default=None, ge=1, le=80)
    right_variable: Name | None = None

    def materialize(
        self, variables: set[str], operands: tuple[NumericOccurrence, ...],
    ) -> tuple[str, list[dict]]:
        if (self.bound_id is None) == (self.right_variable is None):
            raise ValueError("Specify exactly one numeric bound ID or right-side variable.")
        if self.right_variable is not None and self.right_variable not in variables:
            raise ValueError(f"Unknown comparison variable: {self.right_variable}.")
        bindings = []

        def value(index: int, role: str) -> str:
            if not 1 <= index <= len(operands):
                raise ValueError(f"Constraint source number {index} does not exist.")
            occurrence = operands[index - 1]
            bindings.append(occurrence.prompt_record(index) | {"role": role})
            return f"({Fraction(occurrence.text)})"

        seen = set()
        terms = []
        for term in self.terms:
            if term.variable not in variables or term.variable in seen:
                raise ValueError(f"Constraint variable is unknown or repeated: {term.variable}.")
            seen.add(term.variable)
            coefficient = value(term.coefficient_id, term.variable) if term.coefficient_id else "1"
            terms.append(f"{coefficient}*{term.variable}")
        rhs = value(self.bound_id, "bound") if self.bound_id else self.right_variable
        relation = {"at_most": "<=", "at_least": ">=", "equal": "="}[self.relation]
        return f"{'+'.join(terms)}{relation}{rhs}", bindings


class IndexedConstraints(_Contract):
    constraints: list[IndexedConstraint] = Field(max_length=32)

    def materialize(self, variables, operands):
        return [row.materialize(variables, operands) for row in self.constraints]
