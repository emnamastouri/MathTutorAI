"""Answer extraction and equivalence grading for GSM8K / MATH-500 / AIME.

Deliberately dependency-light (SymPy only; ``parse_latex`` additionally needs
``antlr4-python3-runtime==4.11``).  Grading is layered, cheapest first, and every
verdict records WHICH layer decided so grader behaviour can be audited:

    exact   normalised strings are identical
    number  both sides are numbers (int / decimal / fraction / percent) -> tolerance
    list    both sides are tuples / intervals / lists -> element-wise (recursive)
    sympy   both sides parse as expressions and simplify(a-b) == 0 (+ numeric probe)

A prediction that cannot be extracted or parsed is graded wrong (never skipped).
"""
from __future__ import annotations

import re
import threading
from fractions import Fraction
from typing import Optional, Tuple

# --------------------------------------------------------------------------- #
#  Extraction                                                                  #
# --------------------------------------------------------------------------- #
def last_boxed(text: str) -> Optional[str]:
    """Content of the LAST \\boxed{...} / \\fbox{...} with balanced braces."""
    best = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text or ""):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            best = text[m.end():i - 1]
    return best


_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def extract_answer(text: str, task: str = "math") -> Optional[str]:
    """Final-answer string from a model completion.

    Priority: \\boxed{} > '####' > 'answer is' > (GSM8K only) last number.
    """
    if not text:
        return None
    b = last_boxed(text)
    if b is not None:
        return b.strip()
    m = re.findall(r"####\s*(.+)", text)
    if m:
        return m[-1].strip()
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*(.+)", text, flags=re.I)
    if m:
        return m[-1].strip().rstrip(".")
    if task == "gsm8k":
        nums = re.findall(_NUM, text)
        return nums[-1] if nums else None
    return None


# --------------------------------------------------------------------------- #
#  Normalisation                                                               #
# --------------------------------------------------------------------------- #
_UNIT_WORDS = r"(?:dollars?|cents?|units?|square|sq|cm|mm|km|meters?|metres?|inches|inch|feet|foot|ft|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|years?|degrees?|miles?|mph|kg|grams?|pounds?|lbs?|liters?|litres?|gallons?|people|students?|ways?|items?|apples?)"


def normalize(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    s = re.sub(r"\\text\{\s*([^}]*)\}", r" \1 ", s)           # \text{cm} -> cm
    s = re.sub(r"\\(?:mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", " ")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "").replace("\\$", "").replace("$", "")
    s = s.replace("\\dots", "").replace("\\ldots", "")
    s = re.sub(r"^\s*[a-zA-Z]\s*=\s*", "", s)                  # "x = 5" -> "5"
    s = re.sub(r"\s*" + _UNIT_WORDS + r"(\^\{?\d\}?)?\s*$", "", s, flags=re.I)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)              # 1,000 -> 1000
    s = re.sub(r"(\d)\s*\.0+(?!\d)", r"\1", s)                 # 5.00 -> 5
    s = s.replace("{,}", "")
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s


# --------------------------------------------------------------------------- #
#  Layers                                                                      #
# --------------------------------------------------------------------------- #
def _to_number(s: str) -> Optional[Fraction]:
    t = normalize(s)
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", t) or re.fullmatch(r"(-?)\\frac(\d)(\d)", t)
    if m:
        den = int(m.group(3))
        return None if den == 0 else Fraction(int(m.group(2)), den) * (-1 if m.group(1) else 1)
    m = re.fullmatch(r"(-?\d+)/(\d+)", t)
    if m:
        den = int(m.group(2))
        return None if den == 0 else Fraction(int(m.group(1)), den)
    try:
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def _split_top(s: str) -> list:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


_PAIRS = {"(": ")", "[": "]", "\\{": "\\}"}


def _bracketed(t: str) -> Optional[Tuple[str, str, str]]:
    for o, c in _PAIRS.items():
        if t.startswith(o) and t.endswith(c):
            return o, c, t[len(o):-len(c)]
    return None


def _with_timeout(fn, seconds: float):
    box = {}

    def run():
        try:
            box["v"] = fn()
        except Exception:
            box["v"] = None

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(seconds)
    return box.get("v")


def _parse_expr(s: str):
    e = _parse_expr_raw(s)
    try:                                   # "e" in Baccalaureate answers is Euler's number
        import sympy
        if e is not None and isinstance(e, sympy.Basic) and sympy.Symbol("e") in e.free_symbols:
            e = e.subs(sympy.Symbol("e"), sympy.E)
    except Exception:
        pass
    return e


def _parse_expr_raw(s: str):
    from sympy.parsing.latex import parse_latex
    t = normalize(s)
    if not t or len(t) > 200:
        return None
    # students type "ln(5)", "sqrt(2)": give bare function names their LaTeX backslash so they are not read as l*n
    t = re.sub(r"(?<![\\A-Za-z])(ln|log|exp|sin|cos|tan|sqrt|pi)(?![A-Za-z])", r"\\\1", t)
    try:
        return parse_latex(t)
    except Exception:
        pass
    try:
        from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                                implicit_multiplication_application, convert_xor)
        u = t.replace("\\sqrt", "sqrt").replace("\\pi", "pi").replace("^", "**")
        u = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", u).replace("{", "(").replace("}", ")")
        return parse_expr(u, transformations=standard_transformations +
                          (implicit_multiplication_application, convert_xor))
    except Exception:
        return None


def _sympy_equal(a: str, b: str) -> bool:
    import sympy

    def work():
        ea, eb = _parse_expr(a), _parse_expr(b)
        if ea is None or eb is None:
            return None
        if isinstance(ea, sympy.Basic) and isinstance(eb, sympy.Basic):
            if ea == eb:
                return True
            if isinstance(ea, sympy.Rel) or isinstance(eb, sympy.Rel):
                return False
            # numeric probing first (fast, cannot run away like simplify); simplify only if probing is impossible
            syms = sorted(ea.free_symbols | eb.free_symbols, key=str)
            if ea.free_symbols == eb.free_symbols and len(syms) <= 3:
                import random as _r
                rng, agree = _r.Random(11), 0
                for _ in range(5):
                    pt = {s: rng.uniform(0.3, 2.7) for s in syms}
                    try:
                        x, y = complex(ea.evalf(subs=pt)), complex(eb.evalf(subs=pt))
                    except Exception:
                        break
                    if abs(x - y) > 1e-9 * max(1.0, abs(x)):
                        return False
                    agree += 1
                if agree == 5:
                    return True
            d = sympy.simplify(ea - eb)
            if d == 0:
                return True
            try:  # numeric probe for transcendental constants (pi, e, sqrt) only
                if not d.free_symbols:
                    return bool(abs(complex(d.evalf(30))) < 1e-9)
            except Exception:
                pass
        return False

    return bool(_with_timeout(work, 5.0))


def grade(pred: Optional[str], gold: str, rel_tol: float = 1e-6) -> Tuple[bool, str]:
    """(correct, deciding_layer).  ``pred`` None -> (False, 'no_answer')."""
    if pred is None or not str(pred).strip():
        return False, "no_answer"
    np_, ng = normalize(pred), normalize(gold)
    if np_ == ng and np_ != "":
        return True, "exact"
    fp, fg = _to_number(pred), _to_number(gold)
    if fp is not None and fg is not None:
        ok = abs(fp - fg) <= rel_tol * max(1, abs(fg))
        return ok, "number"
    bp, bg = _bracketed(np_), _bracketed(ng)
    if bp and bg and bp[0] == bg[0] and bp[1] == bg[1]:
        xs, ys = _split_top(bp[2]), _split_top(bg[2])
        if len(xs) == len(ys) and all(grade(x, y, rel_tol)[0] for x, y in zip(xs, ys)):
            return True, "list"
        return False, "list"
    if "," in np_ and "," in ng and not (bp or bg):                # unwrapped multi-answer: unordered
        xs, ys = _split_top(np_), _split_top(ng)
        if len(xs) == len(ys):
            left = list(ys)
            for x in xs:
                hit = next((i for i, y in enumerate(left) if grade(x, y, rel_tol)[0]), None)
                if hit is None:
                    return False, "list"
                left.pop(hit)
            return True, "list"
        return False, "list"
    if "," in np_ or "," in ng:       # sympy's LaTeX parser silently drops list tails
        return False, "list"
    if _sympy_equal(pred, gold):
        return True, "sympy"
    return False, "sympy"


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)
