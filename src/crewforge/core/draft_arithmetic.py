"""Conservative notation normalization before the bounded arithmetic tool."""

import re
from decimal import Decimal

from crewforge.schemas import ArithmeticRequest, ArithmeticVariableBinding
from crewforge.tools.arithmetic import (
    MalformedExpressionError,
    UnsafeExpressionError,
    evaluate_decimal_expression,
    format_decimal,
)

_SIGNS = str.maketrans({"×": "*", "÷": "/", "−": "-", "％": "%"})
_GROUPED = r"[0-9]{1,3}(?:[,\u00a0\u202f][0-9]{3})+"
_GROUPING = re.compile(rf"(?<![\w.]){_GROUPED}(?![\w])")
_FRACTION = re.compile(r"([+-]?\d{1,12})\s*/\s*([+-]?\d{1,12})")
_DECIMAL = re.compile(r"[+-]?\d{1,12}(?:\.\d{1,12})?")
_PERCENT = re.compile(r"(?<![\w.])(\d{1,12}(?:\.\d{1,12})?)\s*%(?=\s*(?:$|[),*/]))")
_APPROX_DECIMAL = re.compile(
    r"(?:≈|\babout\b|\bapproximately\b)\s*"
    r"([+-]?\d{1,12}\.\d{1,12})(?!\w|\.\d)", re.I,
)
_COMPARISON = re.compile(r"≈|(?<![<>=!])=(?!=)")
_IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*\b")
_INFIX_X = re.compile(r"(?<=[\w)])\s+[xX]\s+(?=[\w(])|(?<=\d)[xX](?=\d)")


def _ungroup(text: str) -> str:
    return _GROUPING.sub(lambda m: re.sub(r"[,\u00a0\u202f]", "", m[0]), text)


def _scalar(value: str | int | float | None) -> str | int | float | None:
    if not isinstance(value, str):
        return value
    text = _ungroup(value.translate(_SIGNS)).strip()
    if "≈" in text:
        lhs, _, rhs = text.partition("≈")
        exact, displayed = _scalar(lhs), rhs.strip()
        if isinstance(exact, str) and _DECIMAL.fullmatch(displayed):
            try:
                numeric, approx = Decimal(exact), Decimal(displayed)
                half_last_place = Decimal(5).scaleb(approx.as_tuple().exponent - 1)
                if numeric.is_finite() and abs(numeric - approx) <= half_last_place:
                    return exact
            except ArithmeticError:
                pass
        return text
    match = _FRACTION.fullmatch(text)
    if match:
        try:
            return format_decimal(evaluate_decimal_expression(
                "numerator / denominator",
                {"numerator": match[1], "denominator": match[2]},
            ))
        except (ArithmeticError, MalformedExpressionError, UnsafeExpressionError):
            return text
    return text


def _display_precision(text: str, proposed: str | int | float | None) -> int | None:
    for match in _APPROX_DECIMAL.finditer(_ungroup(text.translate(_SIGNS))):
        shown = match[1]
        if shown == str(proposed):
            return len(shown.rsplit(".", 1)[1])
    return None


def displayed_approximation_agrees(
    text: str, proposed: str | None, computed: str | None,
) -> bool:
    precision = _display_precision(text, proposed)
    if precision is None or proposed is None or computed is None:
        return False
    return abs(Decimal(proposed) - Decimal(computed)) <= Decimal(5).scaleb(-precision - 1)


def normalize_draft_arithmetic(
    request: ArithmeticRequest, *, statement: str = "",
) -> ArithmeticRequest:
    """Normalize notation only. Binding identities and provenance remain untouched."""
    expression = request.expression.translate(_SIGNS)
    # A comma in a function call can separate arguments. Keep it in that context.
    if not re.search(r"\b[a-zA-Z_]\w*\s*\(", expression):
        expression = _ungroup(expression)
    expression = _INFIX_X.sub(" * ", expression)
    comparison = _COMPARISON.search(expression)
    proposed = _scalar(request.proposed_result)
    if comparison:
        shown = _scalar(expression[comparison.end():])
        if isinstance(shown, str):
            if proposed is None and _DECIMAL.fullmatch(shown):
                proposed = shown
            is_result_label = (
                shown.isidentifier() and shown not in request.variables
                and proposed is not None and _DECIMAL.fullmatch(str(proposed))
            )
            if shown == str(proposed) or is_result_label:
                expression = expression[:comparison.start()].strip()
    expression = _PERCENT.sub(lambda m: format_decimal(Decimal(m[1]) / 100), expression)
    bindings = [binding.model_copy(update={"value": _scalar(binding.value)})
                for binding in request.variable_bindings]
    precision = _display_precision(statement, proposed)
    if precision is None:
        precision = _display_precision(request.expression, proposed)
    if precision is not None and bindings and all(
        b.provenance_ref == "illustrative" for b in bindings
    ):
        used_names = set(_IDENTIFIER.findall(expression))
        available = [
            b.name for b in bindings if b.name.isidentifier()
            and b.name not in used_names and str(b.value) == str(precision)
        ]
        name = available[0] if len(available) == 1 else "draft_display_precision"
        rounded_expression = f"round({expression}, {name})"
        if len(rounded_expression) <= 256 and name not in used_names:
            if name not in request.variables:
                bindings.append(ArithmeticVariableBinding(
                    name=name, value=precision, provenance_ref="illustrative",
                ))
                expression = rounded_expression
            elif name in available:
                expression = rounded_expression
    return request.model_copy(update={
        "expression": expression, "proposed_result": proposed, "variable_bindings": bindings,
    })


_NUMERIC_EQUALITY = re.compile(
    r"(?<![<>=!])=(?!=)\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{1,12})(?!\w|\.\d)"
)


def rewrite_rounded_equality(text: str, proposed: str | None, computed: str | None) -> str:
    """Correct a single displayed rounding equality when the numeric evidence is clear."""
    if proposed is None or computed is None or not _DECIMAL.fullmatch(proposed):
        return text
    matches = [
        match for match in _NUMERIC_EQUALITY.finditer(text)
        if Decimal(match[1].replace(",", "")) == Decimal(proposed)
    ]
    if len(matches) != 1 or Decimal(proposed) == Decimal(computed):
        return text
    match = matches[0]
    precision = len(match[1].rsplit(".", 1)[1])
    if abs(Decimal(proposed) - Decimal(computed)) > Decimal(5).scaleb(-precision - 1):
        return text
    return text[:match.start()] + "≈" + text[match.start() + 1:]
