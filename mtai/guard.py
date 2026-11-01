"""Leak guard.

Masking every number equal to an answer value would also mask the givens of the problem ("in the … days, that is … weeks")
and damage hints that merely restate the statement.  The guard therefore:
  * masks a numeric value of the answer only if it is NOT a given of the problem, or if it follows an answer cue
    ("the answer is 6", "donc 6", "= 6" right after "réponse"),
  * compares by VALUE, so 4/5, 0.8, 0,8, 80 % and \\frac{4}{5} are all caught,
  * catches approximations of a non-integer answer (0.33 for 1/3) when written with 1-3 decimals,
  * masks symbolic answer parts (e.g. 2x/(x^2+1)) textually, and multiple-choice / true-false answer lists,
  * skips question labels ("question 2", "2)") so structure words are never blanked,
  * protects the members of a chain "a = 18 = 2 x 9" and the numbers of an
    answer tuple, and compares the math segments of the reply with the symbolic answer parts by SymPy equivalence, so a
    rewritten answer (3 (1/2)^n for 3 \\frac{1}{2}^n) is caught unless it restates something given in the statement.
``scrub`` returns (text, leaked, masked_items).  The tutor regenerates once when something had to be masked, so students
rarely see the mask at all.
"""
from __future__ import annotations

import os
import re
from fractions import Fraction
from typing import List, Tuple

from .answer import _clean, _top_split, part_labels, split_reference
from .mathgrade import _sympy_equal, _to_number, _with_timeout

MASK = "…"
_NUM_TOKEN = re.compile(r"\\frac\{\s*-?\d+\s*\}\{\s*-?\d+\s*\}|-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?(?:\s*%)?")
_CUE_BEFORE = re.compile(r"((r[ée]ponse|r[ée]sultat|answer|result)\s*(finale?|final)?\s*(est|is|serait|would be|should be|vaut|=|:)?"
                         r"|donc|alors|so|thus|hence|therefore|equals?|[ée]gal(?:e)?\s+[àa]|vaut|c'est|it'?s|should get"
                         r"|dois trouver|devrais trouver|trouves?)\W{0,6}$", re.I)
_LABEL_BEFORE = re.compile(r"(question|partie|part|étape|step|q)\s*$", re.I)
_CHOICE = re.compile(r"^(?:vrai|faux|oui|non|true|false|[a-e]|\d{1,2})$", re.I)


def _value(tok: str):
    t = tok.strip()
    pct = t.endswith("%")
    t = t.rstrip("%").strip().replace(" ", "")
    if re.fullmatch(r"-?\d+,\d+", t):
        t = t.replace(",", ".")
    v = _to_number(t)
    if v is None:
        return None, pct, False
    return (v / 100 if pct else v), pct, ("." in t)


def _answer_values(reference: str):
    nums, syms = [], []
    for p in split_reference(reference):
        for v in p["values"]:
            n = _to_number(v.replace(",", "."))
            if n is not None:
                nums.append(n)
            elif len(re.sub(r"\s", "", v)) >= 3 and re.search(r"[=^/*+\\]|\d[a-z]|[a-z]\d", v):
                syms.append(v)
    return nums, syms


_SEG = re.compile(r"\\\((.+?)\\\)|\$(.+?)\$", re.S)
_MAX_SYM_CHECKS = 24                         # SymPy comparisons per reply: keeps a turn fast on long replies


def _chain_and_tuple_values(reference: str) -> List[Fraction]:
    """Members of '=' chains and numbers of answer tuples, which split_reference (last member, whole tuple) does not expose."""
    out = []
    ref = _clean(reference)
    for a, b, _ in reversed(part_labels(ref)):                                 # question labels would unbalance the brackets
        ref = ref[:a] + " ; " + ref[b:]
    ref = re.sub(r"(?:(?<=\s)|^)\d+\s*/\s", " ; ", ref)
    for part in _top_split(ref):
        members = [m.strip() for m in part.split("=")]
        for m in members[1:]:
            n = _to_number(m.replace(",", "."))
            if n is not None:
                out.append(n)
        if re.fullmatch(r"\(.*\)", members[-1]):
            for tok in re.split(r"[,;]", members[-1].strip("()")):             # (1, 2) and vectors (1 ; 2 ; 3)
                n = _to_number(tok.strip())
                if n is not None and abs(n) > 2:
                    out.append(n)
    return out


def _no_constant(s: str) -> str:
    """A primitive without its "(+ C)", which would stop the SymPy comparison."""
    return re.sub(r"\(?\s*\+\s*(?:\\,)?\s*C\s*\)?\s*$", "", s).strip()


def _chunks(text: str) -> List[str]:
    """Sides of the equalities in the math segments of a text."""
    return [c.strip() for m in _SEG.finditer(text or "") for c in re.split(r"=|\\approx|≈", m.group(1) or m.group(2))
            if len(re.sub(r"\s", "", c)) >= 3 and re.search(r"[a-zA-Z\\]", c)]


def _equiv(a: str, b: str) -> bool:
    """SymPy equality under either parser: the LaTeX grammar reads x(x+2) as a function call, the steps parser does not."""
    if _sympy_equal(a, b):
        return True
    import sympy as sp

    from .steps import parse_math, same

    def work():
        ea, eb = parse_math(a), parse_math(b)
        if not (isinstance(ea, sp.Basic) and isinstance(eb, sp.Basic)) or ea.free_symbols != eb.free_symbols:
            return False
        return bool(same(ea, eb))

    return bool(_with_timeout(work, 5.0))


def _symbolic_hits(msg: str, syms: List[str], problem: str) -> List[str]:
    """Chunks of the reply SymPy-equal to a symbolic answer part and not to anything in the statement."""
    givens, hits, left = _chunks(problem), [], _MAX_SYM_CHECKS
    for c in _chunks(msg):
        for s in syms:
            if left <= 0:
                return hits
            left -= 1
            if _equiv(c, s):
                if not any(_equiv(c, g) for g in givens[:_MAX_SYM_CHECKS]):
                    hits.append(c)
                break
    return hits


def _choice_list(reference: str):
    tail = _clean(reference).split(":", 1)[-1].strip()
    toks = [t for t in re.split(r"[\s,;)]+", tail) if t]
    return tail if len(toks) >= 2 and all(_CHOICE.match(t) for t in toks) else None


def _flex(s: str) -> str:
    return r"\s*".join(re.escape(ch) for ch in s if not ch.isspace())


def _clauses(reference: str) -> List[str]:
    """The reference itself and its clauses of >= 15 non-space characters (prose answers carry results without numbers:
    "Ω, B et I sont alignés")."""
    ref = str(reference or "").strip()
    parts = [ref] + re.split(r"\s*(?:[,;.]\s+|\s+et\s+|\s+and\s+|\\\)\s*,)", ref)
    return [p for p in dict.fromkeys(parts) if len(re.sub(r"\s", "", p)) >= 15]


def scrub(message: str, reference: str, problem: str = "") -> Tuple[str, bool, List[str]]:
    msg = str(message or "")
    if not msg or not str(reference or "").strip():
        return msg, False, []
    nums, syms = _answer_values(reference)
    extended = os.environ.get("MTAI_BASELINE") != "1"           # the baseline guard has none of the rules below
    if extended:
        nums = nums + _chain_and_tuple_values(reference)
    givens = set()
    for tok in _NUM_TOKEN.findall(_clean(problem)):
        v, _, _ = _value(tok)
        if v is not None:
            givens.add(v)
    masked: List[str] = []
    prob_flat = re.sub(r"\s", "", _clean(problem))

    # copies of the reference or of one of its clauses, unless that text is already in the problem
    prob_raw = re.sub(r"\s", "", str(problem or "")).lower()
    for c in sorted(_clauses(reference), key=len, reverse=True):
        if re.sub(r"\s", "", _clean(c)).lower() in prob_flat.lower() or re.sub(r"\s", "", c).lower() in prob_raw:
            continue
        rx = re.compile(_flex(c), re.I)
        if rx.search(msg):
            msg = rx.sub(MASK, msg)
            masked.append(c)

    # symbolic parts (longest first), unless the same text is a given of the problem
    for s in sorted(set(syms), key=len, reverse=True):
        flat = re.sub(r"\s", "", s)
        if flat and flat in prob_flat:
            continue
        rx = re.compile(_flex(s))
        if rx.search(msg):
            msg = rx.sub(MASK, msg)
            masked.append(s)
    if extended and syms:
        for c in _symbolic_hits(msg, sorted({_no_constant(s) for s in syms}, key=len, reverse=True), problem):
            if c in msg:
                msg = msg.replace(c, MASK)
                masked.append(c)
    ch = _choice_list(reference)
    if ch:
        rx = re.compile(_flex(ch), re.I)
        if rx.search(msg):
            msg = rx.sub(MASK, msg)
            masked.append(ch)

    # numeric values
    out, last = [], 0
    for m in _NUM_TOKEN.finditer(msg):
        tok = m.group(0)
        before = msg[max(0, m.start() - 30):m.start()]
        after = msg[m.end():m.end() + 2]
        v, _, has_dot = _value(tok)
        if v is None or _LABEL_BEFORE.search(before) or re.match(r"\s*[\)\.](\s|$)", after) and re.search(r"(^|\n)\s*$", before):
            continue
        hit = any(v == a for a in nums)
        if not hit and has_dot:            # rounded approximation of a non-integer answer
            hit = any(a.denominator != 1 and abs(float(v) - float(a)) <= 0.005 * max(1.0, abs(float(a))) for a in nums)
        if hit and (v not in givens or _CUE_BEFORE.search(before)):
            out.append(msg[last:m.start()])
            out.append(MASK)
            last = m.end()
            masked.append(tok.strip())
    out.append(msg[last:])
    msg = "".join(out)
    return msg, bool(masked), masked


def leaks(message: str, reference: str, problem: str = "") -> bool:
    return scrub(message, reference, problem)[1]
