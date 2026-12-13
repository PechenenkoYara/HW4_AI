"""Tool use: run the Python code the MODEL wrote and read `answer` from it.

Every program runs in a separate isolated interpreter with a timeout.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from .answers import canonicalize, extract_answer

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

_FOOTER = r'''

def __fmt(v):
    from fractions import Fraction
    from decimal import Decimal
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, Fraction):
        return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
    if isinstance(v, float):
        v = round(v, 9)
        return str(int(v)) if v == int(v) else repr(v)
    if isinstance(v, Decimal):
        return format(v.normalize(), "f")
    return str(v)

try:
    print("__ANSWER__=" + __fmt(answer))
except NameError:
    pass
'''


def extract_code(text: str) -> str | None:
    blocks = CODE_RE.findall(text or "")
    return blocks[-1] if blocks else None


def run_code(code: str, timeout: float = 5.0) -> str | None:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code + _FOOTER)
        try:
            out = subprocess.run(
                [sys.executable, "-I", path], cwd=tmp, capture_output=True,
                text=True, timeout=timeout, stdin=subprocess.DEVNULL,
            ).stdout
        except subprocess.TimeoutExpired:
            return None
    m = re.search(r"__ANSWER__=(.*)", out)
    return canonicalize(m.group(1).strip()) if m else None


def pot_answer(text: str) -> str | None:
    """Execute the model's code; if there is no code or it fails, fall back to text parsing."""
    code = extract_code(text)
    if code:
        res = run_code(code)
        if res is not None:
            return res
    return extract_answer(text)


def pot_answers(texts: list[str], workers: int = 8) -> list[str | None]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(pot_answer, texts))
