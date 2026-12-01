"""Conservative recognition of a fully stated, standalone bounded allocation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from crewforge.tools.discrete import Domain

_WORDS = r"[a-z][a-z]*(?: [a-z]+){0,4}"
_NUMBER = r"[0-9]{1,5}"


@dataclass(frozen=True)
class LinearAllocation:
    domains: list[Domain]
    objective: str
    constraints: list[tuple[str, str]]
    columns: dict[str, str]
    direction: str
    objective_quote: str
    requirements: list[str]


def recognize_linear_allocation(prompt: str) -> LinearAllocation | None:
    """Consume every sentence, declining variations outside this small grammar."""
    sentences = re.findall(r"[^.!?]+[.!?]", prompt)
    if "".join(sentences).strip() != prompt.strip() or len(sentences) != 10:
        return None
    opening, naming, interval, first, second, capacity, quotas, objective, report, proof = (
        sentence.strip() for sentence in sentences
    )
    variables = re.fullmatch(
        rf"Let ([a-z]) be the number of ({_WORDS}) and ([a-z]) be the number of ({_WORDS})\.",
        naming, re.I,
    )
    limits = re.fullmatch(
        rf"Each count can be any integer from ({_NUMBER}) through ({_NUMBER}) inclusive\.",
        interval, re.I,
    )
    target = re.fullmatch(rf"(Minimize|Maximize) total ({_WORDS})\.", objective, re.I)
    if not (variables and limits and target):
        return None
    a, item_a, b, item_b = (v.casefold() for v in variables.groups())
    names = [a, b]
    items = [item_a, item_b]
    if (a == b or item_a == item_b or not all(item.endswith("s") for item in items)
            or not re.fullmatch(rf"A {_WORDS} makes integer batches of {_WORDS} and {_WORDS}\.",
                                opening, re.I)):
        return None
    lower, upper = map(int, limits.groups())
    if upper < lower or upper - lower >= 500:
        return None

    coefficients = []
    metric = target[2].casefold()
    for item, sentence in zip(items, (first, second), strict=True):
        singular = item[:-2] if item.endswith(("ches", "shes", "sses", "xes", "zes")) else item[:-1]
        rule = re.fullmatch(
            rf"Each {re.escape(singular)} uses ({_NUMBER}) ({_WORDS}) and "
            rf"({_NUMBER}) ({_WORDS}) and earns ({_NUMBER}) {re.escape(metric)}\.",
            sentence, re.I,
        )
        if not rule or rule[2].casefold() == rule[4].casefold():
            return None
        coefficients.append({rule[2].casefold(): int(rule[1]), rule[4].casefold(): int(rule[3]),
                             "objective": int(rule[5])})

    caps = re.fullmatch(
        rf"At most ({_NUMBER}) ({_WORDS}) and ({_NUMBER}) ({_WORDS}) are available\.",
        capacity, re.I,
    )
    quota = re.fullmatch(
        rf"The {_WORDS} must make at least ({_NUMBER}) {_WORDS} in total and at least "
        rf"as many ({_WORDS}) as ({_WORDS})\.",
        quotas, re.I,
    )
    expected_report = (
        rf"Report the best values of {a} and {b}, the "
        rf"{'maximum' if target[1].lower() == 'maximize' else 'minimum'} {re.escape(metric)}, "
        rf"and {_WORDS} used for each resource\."
    )
    comparison = "higher" if target[1].lower() == "maximize" else "lower"
    if (not caps or not quota or not re.fullmatch(expected_report, report, re.I)
            or not re.fullmatch(rf"Explain why no other feasible plan scores {comparison}\.",
                                proof, re.I)):
        return None
    cap_labels = [caps[2].casefold(), caps[4].casefold()]
    if (len(set(cap_labels)) != 2
            or any(set(row) != {*cap_labels, "objective"} for row in coefficients)
            or {quota[2].casefold(), quota[3].casefold()} != set(items)):
        return None

    def expression(key: str) -> str:
        return "+".join(f"{row[key]}*{name}" for name, row in zip(names, coefficients, strict=True))

    columns = {label: expression(label) for label in cap_labels}
    larger, smaller = (names[items.index(quota[i].casefold())] for i in (2, 3))
    return LinearAllocation(
        domains=[Domain(name=name, lower=lower, upper=upper) for name in names],
        objective=expression("objective"),
        constraints=[
            *((f"{columns[label]}<={cap}", capacity)
              for label, cap in zip(cap_labels, (caps[1], caps[3]), strict=True)),
            (f"{quota[1]}<={a}+{b}", quotas), (f"{smaller}<={larger}", quotas),
        ],
        columns=columns,
        direction="max" if comparison == "higher" else "min",
        objective_quote=objective,
        requirements=[
            f"Identify the optimal quantities of {item_a} and {item_b}.",
            f"Report the optimal total {metric}.",
            "Report usage for each constrained resource.",
            f"Explain why no feasible plan scores {comparison}.",
        ],
    )
