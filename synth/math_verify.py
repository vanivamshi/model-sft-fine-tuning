"""Answer extraction and SymPy-based equivalence checking."""
import re
from collections import Counter

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr, standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

_HASH_ANS = re.compile(r"####\s*(.+?)\s*$", re.MULTILINE)
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


def extract_answer(text: str) -> str | None:
    """Final answer from '#### x', else \\boxed{x}, else None."""
    m = _HASH_ANS.findall(text)
    if m:
        return m[-1]
    m = _BOXED.findall(text)
    if m:
        return m[-1]
    return None


def last_line(text: str) -> str | None:
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else None


def _latex_to_plain(s: str) -> str:
    s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "")
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    return s.replace("{", "(").replace("}", ")")


def normalize(ans: str) -> str:
    s = ans.strip().strip(".").strip()
    s = s.replace("$", "").replace("\\%", "").replace("%", "")
    s = _latex_to_plain(s)
    # numbers with thousands separators: 1,234 -> 1234
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # drop trailing units/words, keep the leading numeric expression: "18 dollars" -> "18"
    if re.search(r"[A-Za-z]", s) and not re.search(r"sqrt|pi", s):
        m = re.match(r"^[\s\-+*/().\d]+", s)
        if m and _NUMBER.search(m.group(0)):
            s = m.group(0)
    return s.strip()


def to_sympy(ans: str):
    try:
        expr = parse_expr(normalize(ans), transformations=_TRANSFORMS, evaluate=True)
        if not isinstance(expr, sympy.Expr):
            return None
        return sympy.nsimplify(expr, rational=True) if expr.is_Float else expr
    except Exception:
        return None


def equivalent(a: str | None, b: str | None, tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return False
    if normalize(a) == normalize(b):
        return True
    ea, eb = to_sympy(a), to_sympy(b)
    if ea is None or eb is None:
        return False
    try:
        if sympy.simplify(ea - eb) == 0:
            return True
        fa, fb = complex(ea.evalf()), complex(eb.evalf())
        return abs(fa - fb) <= tol * max(1.0, abs(fb))
    except Exception:
        return False


def is_integer_answer(ans: str | None) -> bool:
    e = to_sympy(ans) if ans else None
    try:
        return e is not None and e.is_number and bool(e.is_integer)
    except Exception:
        return False


def canonical(ans: str) -> str:
    """Canonical string for the final '#### x' line (integers as ints, else simplified)."""
    e = to_sympy(ans)
    if e is None:
        return normalize(ans)
    if e.is_Integer:
        return str(int(e))
    if e.is_Rational:
        return str(float(e)).rstrip("0").rstrip(".")
    return str(e)


def majority(answers: list[str | None]) -> tuple[str | None, int]:
    """Majority vote with SymPy-equivalence clustering. Returns (answer, count)."""
    clusters: list[list[str]] = []
    for a in answers:
        if a is None:
            continue
        for c in clusters:
            if equivalent(a, c[0]):
                c.append(a)
                break
        else:
            clusters.append([a])
    if not clusters:
        return None, 0
    best = max(clusters, key=len)
    return best[0], len(best)
