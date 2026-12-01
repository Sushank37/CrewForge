"""Construct candidate affine bounds from explicit capacities and per-item source facts."""

from __future__ import annotations

import re
from collections import defaultdict

from crewforge.tools.indexed_objective import (
    ConstraintTerm,
    IndexedConstraint,
    IndexedConstraints,
    NumericOccurrence,
)

_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
_MINIMUM = re.compile(r"\b(?:at least|no fewer than|no less than|minimum(?: of)?)\s*$", re.I)
_MAXIMUM = re.compile(r"\b(?:at most|no more than|at a maximum of|maximum(?: of)?)\s*$", re.I)
_EXACT = re.compile(r"\b(?:exactly|equal to)\s*$", re.I)
_WORDS = r"[a-z]+(?: [a-z]+){0,4}"
_ITEM_LINE = re.compile(rf"^(?:a|an|each|per) ({_WORDS}) ", re.I)
_ALIAS = r"\b{name}\s+(?:is|denotes|means)\s+(?:the )?(?:integer )?number of ({words})"
_OUTSIDE_AFFINE = re.compile(
    r"\b(?:unless|whereas|only if|if and only if|even|odd|multiple of|either .+ or)\b", re.I,
)


def _singular(phrase: str) -> str:
    return phrase[:-2] if phrase.endswith(("ches", "shes", "sses", "xes", "zes")) else (
        phrase[:-1] if phrase.endswith("s") else phrase
    )


def _quantity_tail(tail: str) -> str | None:
    match = re.match(rf"^\s*({_WORDS})(?=\s*[,.;]|\s+and\b|\s*$)", tail, re.I)
    if not match:
        return None
    phrase = re.split(r"\s+(?:and|in total|are available|altogether)\b",
                      match[1].strip().lower())[0]
    return phrase or None


def explicit_affine_bounds(
    sources: dict[str, str], variables: set[str], operands: tuple[NumericOccurrence, ...],
) -> IndexedConstraints | None:
    """Assemble explicit linear limits; ambiguous facts leave the model to the specialist."""
    if len(variables) < 2 or sum(len(text) for text in sources.values()) > 12_000:
        return None
    if any(_OUTSIDE_AFFINE.search(text) for text in sources.values()):
        return None
    aliases = {name: {name} for name in variables}
    for name in variables:
        pattern = _ALIAS.format(name=re.escape(name), words=_WORDS)
        for text in sources.values():
            for match in re.finditer(pattern, text, re.I):
                description = re.split(r"\s+and\b", match[1].lower())[0]
                aliases[name].add(_singular(description))

    coefficients = defaultdict(dict)
    ambiguous = set()
    facts = []
    comparisons = []
    for source, text in sources.items():
        cursor = 0
        for sentence in _SENTENCES.split(text):
            if not sentence:
                continue
            start = text.index(sentence, cursor)
            cursor = start + len(sentence)
            item = _ITEM_LINE.match(sentence.lower())
            metric_owner = None
            if item:
                owners = [name for name, choices in aliases.items()
                          if any(item[1] == a or item[1].startswith(a + " ") for a in choices)]
                if len(owners) == 1:
                    metric_owner = owners[0]
            for index, operand in enumerate(operands, 1):
                if operand.source != source or not start <= operand.start < cursor:
                    continue
                before, after = text[start:operand.start], text[operand.end:cursor]
                label = _quantity_tail(after)
                if label is None:
                    continue
                relation = next((name for pattern, name in (
                    (_MINIMUM, "at_least"), (_MAXIMUM, "at_most"), (_EXACT, "equal"),
                ) if pattern.search(before)), None)
                if relation:
                    facts.append((label, relation, index))
                elif metric_owner:
                    identity = (metric_owner, label)
                    existing = coefficients[label].get(metric_owner)
                    if existing is not None and operands[existing - 1].text != operand.text:
                        ambiguous.add(identity)
                    coefficients[label][metric_owner] = index

            for lhs in sorted(variables):
                for rhs in sorted(variables - {lhs}):
                    variable_comparison = re.search(
                        rf"\b{re.escape(lhs)} (?:must be|is) (at least|at most) "
                        rf"{re.escape(rhs)}\b", sentence, re.I,
                    )
                    named_comparison = any(
                        re.search(rf"\bat least as many {re.escape(left)}s as "
                                  rf"{re.escape(right)}s\b", sentence, re.I)
                        for left in aliases[lhs] for right in aliases[rhs]
                    )
                    if variable_comparison or named_comparison:
                        relation = ("at_most" if variable_comparison
                                    and variable_comparison[1].lower() == "at most" else "at_least")
                        comparisons.append(IndexedConstraint(
                            terms=[ConstraintTerm(variable=lhs)], relation=relation,
                            right_variable=rhs,
                        ))
    constraints = []
    for label, relation, index in facts:
        if label in coefficients:
            rates = coefficients[label]
            if set(rates) != variables or any((name, label) in ambiguous for name in variables):
                return None
            terms = [ConstraintTerm(variable=name, coefficient_id=rates[name])
                     for name in sorted(variables)]
        elif label in {"items", "sessions", "batches", "units", "loads", "trays", "jobs", "runs"}:
            terms = [ConstraintTerm(variable=name) for name in sorted(variables)]
        else:
            # It may be a per-variable domain bound or a limit the grammar cannot express.
            return None
        constraints.append(IndexedConstraint(terms=terms, relation=relation, bound_id=index))
    if not constraints or not any(row.terms[0].coefficient_id for row in constraints):
        return None
    return IndexedConstraints(constraints=[*constraints, *comparisons])
