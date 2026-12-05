"""Parse explicit FX requests. Ambiguous requests stay with the bounded planner."""

import re
from datetime import datetime
from decimal import Decimal

# Names identify currencies, not countries or individual words such as "pound".
_NAMES = {
    "US dollars?": "USD",
    "United States dollars?": "USD",
    "euros?": "EUR",
    "Japanese yen": "JPY",
    "yen": "JPY",
    "Indian rupees?": "INR",
    "British pounds?": "GBP",
    "pounds? sterling": "GBP",
    "Canadian dollars?": "CAD",
    "Australian dollars?": "AUD",
    "Swiss francs?": "CHF",
    "Chinese yuan": "CNY",
}
_NAMES_RE = re.compile(r"\b(?:" + "|".join(_NAMES) + r")\b", re.I)
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DATE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+" + _MONTH + r"\s+\d{4})\b", re.I)
_VALUE = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


def fx_intent(text: str) -> bool:
    return bool(
        re.search(r"\b(?:convert|exchange rate|currency conversion)\b", text, re.I)
        or re.search(r"\b[A-Z]{3}\s*(?:to|in|/)\s*[A-Z]{3}\b", text)
        or (_NAMES_RE.search(text) and re.search(r"\brate\b", text, re.I))
    )


def parse_fx(text: str):
    if not fx_intent(text):
        return None
    for name, code in _NAMES.items():
        text = re.sub(r"\b" + name + r"\b", code, text, flags=re.I)
    if re.search(r"\b(?:million|billion|thousand|hundred|each|per cent|percent)\b|%", text, re.I):
        return None
    if re.search(
        r"(?:\band\b|\balso\b|;)\s*(?:explain|find|show|give|compare|calculate)", text, re.I
    ):
        return None
    dates = _DATE.findall(text)
    on = None
    if dates:
        if len(dates) != 1:
            return None
        for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y"):
            try:
                on = datetime.strptime(dates[0], fmt).date()
                break
            except ValueError:
                continue
        if on is None:
            return None
        text = text.replace(dates[0], " ")
    if re.search(
        r"\b(?:yesterday|last|next|tomorrow|ago|between|average|inverse|historical)\b", text, re.I
    ):
        return None
    codes = list(dict.fromkeys(re.findall(r"\b[A-Z]{3}\b", text)))
    if len(codes) != 2 or not re.search(
        r"\b"
        + codes[0]
        + r"\b.*?(?:\b(?:to|in|into)\b|/)\s*(?:[A-Za-z ]{0,20}\s)?"
        + codes[1]
        + r"\b",
        text,
    ):
        return None
    nums = re.findall(_VALUE, text)
    if len(nums) > 1 or (
        nums
        and not re.search(
            re.escape(nums[0])
            + r"\s*"
            + codes[0]
            + r"\b|\b"
            + codes[0]
            + r"\s*"
            + re.escape(nums[0]),
            text,
        )
    ):
        return None
    return dict(
        base=codes[0],
        quote=codes[1],
        amount=Decimal(nums[0].replace(",", "")) if nums else None,
        on=on,
    )
