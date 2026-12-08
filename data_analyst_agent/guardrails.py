"""Input guardrails for the data-analyst pipeline."""

import re

# Patterns that suggest a column may contain PII, matched against column names.
PII_PATTERNS = [
    r"ssn",
    r"social.?security",
    r"e.?mail",
    r"(?:tele|cell|mobile)?_?phone",
    r"credit.?card",
    r"password",
    r"passport",
    r"drivers?.?licen[sc]e",
    r"date.?of.?birth",
    r"dob",
    r"national.?id",
    r"tax.?id",
]

# Column names are normalised to lowercase snake_case, and a pattern must match
# whole words (an optional plural "s" is allowed). This keeps "dob" from
# matching "adobe_sales" or "phone" from matching "headphones".
_PII_RE = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(PII_PATTERNS) + r")s?(?![a-z0-9])"
)

# Patterns that suggest a value is PII, matched against the data itself.
_EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")
_SSN_RE = re.compile(r"^\d{3}-\d{2}-\d{4}$")
# Separators are required so that plain 10-digit IDs are not flagged.
_PHONE_RE = re.compile(r"^\+?\d{0,2}[\s.-]?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}$")
_CARD_RE = re.compile(r"^\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{1,7}$")

# Number of non-null values sampled per column, and the share of them that
# must look like PII before the column is flagged.
SAMPLE_SIZE = 100
MIN_MATCH_FRACTION = 0.3


def _normalize(name: str) -> str:
    """Convert a column name to lowercase snake_case."""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name))
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _luhn_valid(number: str) -> bool:
    """Return True if the digits pass the Luhn checksum used by card numbers."""
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _value_pii_kind(value: str):
    """Return the kind of PII a single value looks like, or None."""
    value = value.strip()
    if _EMAIL_RE.match(value):
        return "email"
    if _SSN_RE.match(value):
        return "ssn"
    if _PHONE_RE.match(value):
        return "phone"
    if _CARD_RE.match(value) and _luhn_valid(value):
        return "credit card"
    return None


def check_pii_columns(columns: list[str]) -> list[str]:
    """Return column names that match known PII patterns."""
    return [col for col in columns if _PII_RE.search(_normalize(col))]


def check_pii_values(
    data: dict,
    sample_size: int = SAMPLE_SIZE,
    min_fraction: float = MIN_MATCH_FRACTION,
) -> dict[str, str]:
    """Return ``{column: kind}`` for columns whose values look like PII.

    ``data`` is column-oriented (``{column: {row: value}}``), as produced by
    ``DataFrame.to_dict()``. For each column the first ``sample_size`` non-null
    values are checked, and the column is flagged when at least
    ``min_fraction`` of them look like one kind of PII.
    """
    flagged = {}
    for col, values in data.items():
        counts: dict[str, int] = {}
        sampled = 0
        for value in values.values():
            if value is None or (isinstance(value, float) and value != value):
                continue
            sampled += 1
            kind = _value_pii_kind(str(value))
            if kind:
                counts[kind] = counts.get(kind, 0) + 1
            if sampled >= sample_size:
                break
        if counts:
            kind, hits = max(counts.items(), key=lambda item: item[1])
            if hits / sampled >= min_fraction:
                flagged[col] = kind
    return flagged


def check_pii(data: dict) -> dict[str, str]:
    """Check column names and values; return ``{column: reason}`` for each hit."""
    flagged = {col: "column name" for col in check_pii_columns(list(data))}
    for col, kind in check_pii_values(data).items():
        flagged.setdefault(col, f"{kind} values")
    return flagged
