"""Sound interval propagation from explicit top-level conjunctions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from crewforge.tools.discrete import DiscreteProgram


@dataclass
class ConstraintBounds:
    sums: list[tuple[tuple[str, ...], int]]
    upper_pairs: list[tuple[str, str]]

    def interval(self, name, assigned, lows, highs) -> tuple[int, int]:
        low, high = lows[name], highs[name]
        for smaller, larger in self.upper_pairs:
            if name == smaller:
                high = min(high, assigned.get(larger, highs[larger]))
            if name == larger:
                low = max(low, assigned.get(smaller, lows[smaller]))
        for members, total in self.sums:
            if name not in members:
                continue
            others = [member for member in members if member != name]
            low = max(low, total - sum(assigned.get(v, highs[v]) for v in others))
            high = min(high, total - sum(assigned.get(v, lows[v]) for v in others))
        return low, high


def infer_bounds(program: DiscreteProgram) -> ConstraintBounds:
    @lru_cache(maxsize=160)
    def variables(index: int) -> tuple[str, ...]:
        node = program.nodes[index]
        if node.op == "var" and node.value != program.parameter:
            return (node.value,)
        if node.op == "add":
            left, right = map(variables, node.args)
            if left and right and not set(left).intersection(right):
                return left + right
        return ()

    sums = []
    pairs = []
    stack = list(program.constraints)
    seen = set()
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        node = program.nodes[i]
        if node.op == "and":
            stack.extend(node.args)
        if node.op == "eq":
            a, b = node.args
            for lhs, rhs in ((a, b), (b, a)):
                terms, constant = variables(lhs), program.nodes[rhs]
                if terms and constant.op == "number" and "/" not in constant.value:
                    sums.append((terms, int(constant.value)))
        if node.op == "le":
            a, b = (program.nodes[j] for j in node.args)
            if a.op == b.op == "var" and program.parameter not in (a.value, b.value):
                pairs.append((a.value, b.value))
    return ConstraintBounds(sums, pairs)
