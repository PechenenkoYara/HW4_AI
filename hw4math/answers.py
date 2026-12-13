"""Answer extraction from model text + normalization to the competition's canonical format.

Canonical format: integer `1220`, decimal with dot and no trailing zeros `17.7`,
fraction `a/b` in lowest terms `9/10`.
"""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction

# fraction | number with thousand separators | plain number (comma or dot decimal)
_NUM = r"-?\d+\s*/\s*\d+|-?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|-?\d+(?:[.,]\d+)?"
NUM_RE = re.compile(_NUM)
ANSWER_MARK_RE = re.compile(r"відповідь|answer", re.IGNORECASE)
DECIMAL_IN_TEXT_RE = re.compile(r"\d,\d|\d\.\d")


def _clean(text: str) -> str:
    t = text.replace("\u2212", "-").replace("−", "-")
    t = re.sub(r"\\d?frac\{\s*(-?\d+)\s*\}\{\s*(\d+)\s*\}", r"\1/\2", t)
    t = re.sub(r"\\boxed\{([^}]*)\}", r"\1", t)
    t = t.replace("\\,", "").replace("\\ ", " ").replace("$", "").replace("*", "")
    return t


def canonicalize(raw: str | None) -> str | None:
    """Turn one numeric token ('17,70', '1 220', '6/8', '3.0') into canonical form."""
    if raw is None:
        return None
    s = re.sub(r"[\s\u00a0\u202f]", "", str(raw)).replace(",", ".")
    if not s:
        return None
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            f = Fraction(int(num), int(den))
            return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
        d = Decimal(s)
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return None
    if d == d.to_integral_value():
        return str(int(d))
    out = format(d.normalize(), "f")
    return out


def extract_answer(text: str) -> str | None:
    """First number after the last 'Відповідь' marker; otherwise the last number in the text."""
    if not text:
        return None
    t = _clean(text)
    marks = list(ANSWER_MARK_RE.finditer(t))
    if marks:
        tail = t[marks[-1].end():]
        m = NUM_RE.search(tail)
        if m:
            return canonicalize(m.group(0))
    nums = NUM_RE.findall(t)
    return canonicalize(nums[-1]) if nums else None


def fix_format(pred: str | None, statement: str) -> str | None:
    """Dataset convention (holds on 100% of train.csv): if the statement has no decimal
    numbers, the answer is an integer or a fraction a/b; if it has decimals, the answer
    is a decimal. This converts the *form* of the model's number, it never computes it."""
    if pred is None:
        return None
    has_dec = bool(re.search(r"\d,\d", statement))
    try:
        if not has_dec and "." in pred:
            f = Fraction(Decimal(pred)).limit_denominator(10000)
            return canonicalize(f"{f.numerator}/{f.denominator}")
        if has_dec and "/" in pred:
            f = Fraction(pred)
            d = Decimal(f.numerator) / Decimal(f.denominator)
            # only terminating decimals are safe to convert
            if Fraction(d) == f:
                return canonicalize(str(d))
    except (ValueError, ZeroDivisionError, InvalidOperation):
        pass
    return pred


def majority_vote(preds: list[str | None]) -> str | None:
    """Self-consistency: most common non-empty answer; ties broken by first occurrence."""
    valid = [p for p in preds if p is not None]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    for p in valid:
        if counts[p] == best:
            return p
    return None


CANON_RE = re.compile(r"^-?\d+(\.\d*[1-9])?$|^-?\d+/\d+$")


def is_canonical(ans: str) -> bool:
    return bool(CANON_RE.match(str(ans)))
