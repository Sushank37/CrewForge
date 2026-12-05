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
_VALUE = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"


def fx_intent(text: str) -> bool:
    return bool(
        re.search(r"\b(?:convert|exchange rate|currency conversion)\b", text, re.I)
        or re.search(r"\b[A-Z]{3}\s*(?:to|in|/)\s*[A-Z]{3}\b", text)
        or (_NAMES_RE.search(text) and re.search(r"\brate\b", text, re.I))
    )


# Recognised codes anchor the request to money. An unknown counter-currency
# can still receive the provider's honest unsupported-pair response.
_CODES = frozenset(
    """
AED AFN ALL AMD AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BRL BSD BTN BWP
BYN BZD CAD CDF CHF CLP CNY COP CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP
GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR IQD IRR ISK JMD JOD JPY KES
KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU
MUR MVR MWK MXN MYR MZN NAD NGN NIO NOK NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON
RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SOS SRD SSP STN SVC SYP SZL THB TJS TMT TND
TOP TRY TTD TWD TZS UAH UGX USD UYU UZS VED VES VND VUV WST XAF XCD XCG XOF XPF YER ZAR
ZMW ZWG
""".split()  # noqa: SIM905
)
_FX_WORDS = frozenset(
    """
a an the what is was are were would be how much do i get please give me show tell calculate
convert conversion of for and at from to into in as on per today s latest current published
reference foreign exchange rate rates monetary amount worth equal equals value using with
monday tuesday wednesday thursday friday saturday sunday
""".split()  # noqa: SIM905
)


def parse_fx(text: str, *, standalone=False):
    for name, code in _NAMES.items():
        text = re.sub(r"\b" + name + r"\b", code, text, flags=re.I)
    if standalone:
        text = re.sub(
            r"\b[a-zA-Z]{3}\b", lambda m: m[0].upper() if m[0].upper() in _CODES else m[0], text
        )
    if not fx_intent(text):
        return None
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
    if standalone:
        # Consume the entire request. A currency pair embedded in a longer
        # document question or unit conversion does not authorize a lookup.
        if re.search(rf"\b{codes[1]}\s*(?:to|in|into|/)\s*{codes[0]}\b", text, re.I):
            return None
        if not _CODES.intersection(codes):
            return None
        rest = re.sub(r"\b(?:" + "|".join(codes) + r")\b", " ", text)
        if codes[0] == "USD":
            rest = re.sub(r"\$(?=[+-]?\d)", "", rest)
        rest = re.sub(_VALUE, " ", rest)
        if (
            re.search(r"[^a-zA-Z\s?!.,/'’]", rest)
            or not set(re.findall(r"[a-z]+", rest.casefold())) <= _FX_WORDS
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
    amount = Decimal(nums[0].replace(",", "")) if nums else None
    if amount is not None and (
        len(amount.as_tuple().digits) > 32 or abs(amount.as_tuple().exponent) > 12
    ):
        return None
    return dict(
        base=codes[0],
        quote=codes[1],
        amount=amount,
        on=on,
    )
