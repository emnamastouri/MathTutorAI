"""SymPy confirmation of the self-consistency vote in free-problem mode.

A pasted problem is certified only when it has a symbolic form SymPy can solve on its own and SymPy's answer equals the
majority answer of the vote.  Recognised forms (French and English wording): solve an equation in x over the reals, the
derivative of f(x) = ..., a definite integral \\int_a^b ... dx, a limit \\lim_{x \\to a} ..., and the value of a numeric
expression.  Anything else (word problems in particular) has no symbolic form: the reference stays UNCERTIFIED, whatever the
agreement of the vote.  ``MTAI_BASELINE=1`` applies the vote alone (agreement >= 2/3 -> AGREED), for comparison.
"""
from __future__ import annotations

import re
from typing import List, Optional

import sympy as sp

from .steps import X, parse_math, same

_V_EQ = re.compile(r"\b(r[ée]soudre|r[ée]sous|solve|trouver\s+(?:les?\s+)?(?:r[ée]els?\s+)?x|find\s+(?:all\s+)?x)\b", re.I)
_V_DER = re.compile(r"\b(d[ée]riv[ée]e|d[ée]river|derivative|differentiate)\b", re.I)
_V_EVAL = re.compile(r"\b(calculer|calcule|compute|evaluate|simplifier|simplify|valeur\s+(?:exacte\s+)?de|value\s+of)\b", re.I)
_FDEF = re.compile(r"\b([a-zA-Z])\s*\(\s*x\s*\)\s*=\s*(.+?)(?=(?:[.;](?:\s|$))|\n|$|\s+(?:et|and|sur|on|pour|for)\s)")
_INT = re.compile(r"\\int_\{?([^{}\s^]+)\}?\s*\^\s*\{?([^{}\s]+)\}?\s*(.+?)\s*(?:\\,|\\;|\s)*d\s*x\b")
_LIM = re.compile(r"\\lim_\{?\s*x\s*\\to\s*([^{}]+?)\s*\}?\s+(.+)$")
_EMPTY = re.compile(r"(\\emptyset|\\varnothing|∅|aucune|pas\s+de\s+solution|no\s+(?:real\s+)?solution|none)", re.I)


def _math_text(problem: str) -> str:
    """Problem with LaTeX delimiters removed (the parsers below read the inner math)."""
    return re.sub(r"\\\(|\\\)|\\\[|\\\]|\$\$|\$", " ", problem or "")


def _parse(s: str):
    """parse_math with a bare ``e`` read as Euler's number."""
    e = parse_math(s)
    return e.subs(sp.Symbol("e"), sp.E) if e is not None else None


_PLAIN_EQ = re.compile(r"[0-9x+\-*/^().\s]*=[0-9x+\-*/^().\s]*")


def _equation(problem: str):
    """(lhs, rhs) of the single equation in x: a math segment with exactly one '=', else a run of math characters."""
    segs = [a or b or c for a, b, c in re.findall(r"\\\((.+?)\\\)|\$(.+?)\$|\\\[(.+?)\\\]", problem or "", re.S)]
    cands = [s for s in segs if s.count("=") == 1 and "x" in s]
    if not segs:
        cands = [m.group(0) for m in _PLAIN_EQ.finditer(problem or "") if "x" in m.group(0) and m.group(0).count("=") == 1]
    if len(cands) != 1:
        return None
    lhs, rhs = cands[0].split("=")
    return lhs.strip(" .;,"), rhs.strip(" .;,")


def _bound(s: str):
    s = s.strip().replace("\\infty", "oo").replace("∞", "oo").replace("+oo", "oo")
    return sp.oo if s == "oo" else (-sp.oo if s == "-oo" else _parse(s))


def symbolic_task(problem: str) -> Optional[dict]:
    """{'kind', 'answer' (sympy), 'answer_tex'} when the problem has a recognised symbolic form, else None."""
    t = _math_text(problem)
    try:
        m = _INT.search(t)
        if m:
            a, b, f = _bound(m.group(1)), _bound(m.group(2)), _parse(m.group(3))
            if None not in (a, b, f) and f.free_symbols <= {X}:
                v = sp.simplify(sp.integrate(f, (X, a, b)))
                return {"kind": "integral", "answer": v, "answer_tex": sp.latex(v)}
        m = _LIM.search(t.strip().split("\n")[0]) or _LIM.search(t)
        if m:
            a = _bound(m.group(1))
            f = _parse(re.split(r"(?<=\S)[.;](?:\s|$)", m.group(2))[0])
            if a is not None and f is not None and f.free_symbols <= {X}:
                v = sp.limit(f, X, a)
                return {"kind": "limit", "answer": v, "answer_tex": sp.latex(v)}
        fdef = _FDEF.search(t)
        if _V_DER.search(t) and fdef:
            f = _parse(fdef.group(2))
            if f is not None and f.free_symbols <= {X}:
                d = sp.simplify(sp.diff(f, X))
                return {"kind": "derivative", "answer": d, "answer_tex": sp.latex(d)}
        if _V_EQ.search(t):
            eq = _equation(problem)
            if eq:
                lhs, rhs = _parse(eq[0]), _parse(eq[1])
                if lhs is not None and rhs is not None and (lhs - rhs).free_symbols == {X}:
                    sol = sp.solveset(sp.Eq(lhs, rhs), X, sp.S.Reals)
                    if isinstance(sol, sp.FiniteSet) or sol == sp.S.EmptySet:
                        vals = sorted(sol, key=lambda v: float(sp.N(v)))
                        return {"kind": "equation", "answer": vals,
                                "answer_tex": ", ".join(sp.latex(v) for v in vals) or "\\emptyset"}
        if _V_EVAL.search(t):
            if fdef and re.search(r"\b" + fdef.group(1) + r"\s*\(\s*([^x()]+?)\s*\)", t[fdef.end():]):
                f = _parse(fdef.group(2))
                arg = parse_math(re.search(r"\b" + fdef.group(1) + r"\s*\(\s*([^x()]+?)\s*\)", t[fdef.end():]).group(1))
                if f is not None and arg is not None and not arg.free_symbols:
                    v = sp.simplify(f.subs(X, arg))
                    return {"kind": "value", "answer": v, "answer_tex": sp.latex(v)}
            m = re.search(r"(?:calculer|calcule|compute|evaluate|simplifier|simplify|valeur\s+(?:exacte\s+)?de|value\s+of)\s*:?\s*"
                          r"(?:[A-Z]\s*=\s*)?(.+?)(?=(?:[.;?](?:\s|$))|\n|$)", t, re.I)
            if m:
                e = _parse(m.group(1))
                if e is not None and not e.free_symbols:
                    v = sp.nsimplify(sp.simplify(e)) if e.is_number else sp.simplify(e)
                    return {"kind": "value", "answer": v, "answer_tex": sp.latex(v)}
    except Exception:
        return None
    return None


def _answer_values(ans: str) -> Optional[List]:
    """'x = 1 ou x = -2', '\\{-2; 1\\}', '-2, 1', '∅' -> sympy values (None if unparsable)."""
    s = re.sub(r"\\(?:text|mathrm|textrm)\{([^{}]*)\}", r" \1 ", _math_text(ans))   # "4 \text{ et } 5"
    if _EMPTY.search(s):
        return []
    s = re.sub(r"\\left\\\{|\\right\\\}|\\\{|\\\}|S\s*=", " ", s).strip()      # set braces only: \frac{a}{b} keeps its own
    if s.startswith("{") and s.endswith("}") and "\\" not in s:                  # plain-text set {2; 3}
        s = s[1:-1]
    parts = [p for p in re.split(r"\s*(?:,|;|\bou\b|\bor\b|\bet\b|\band\b)\s*", s) if p.strip()]
    vals = []
    for p in parts:
        p = re.sub(r"^\s*x\s*(?:_\d)?\s*=\s*", "", p)
        v = _parse(p)
        if v is None or v.free_symbols:
            return None
        vals.append(v)
    return vals


def _num_equal(a, b) -> bool:
    if a.has(sp.oo, -sp.oo, sp.zoo) or b.has(sp.oo, -sp.oo, sp.zoo):
        return a == b
    try:
        x, y = complex(sp.N(a, 30)), complex(sp.N(b, 30))
    except Exception:
        return False
    return abs(x - y) <= 1e-9 * max(1.0, abs(y))


def confirm(task: dict, answer: Optional[str]) -> bool:
    """True when the vote's answer equals SymPy's answer for the recognised task."""
    if not task or not answer:
        return False
    if task["kind"] == "equation":
        vals = _answer_values(answer)
        if vals is None or len(vals) != len(task["answer"]):
            return False
        left = list(task["answer"])
        for v in vals:
            hit = next((i for i, w in enumerate(left) if _num_equal(v, w)), None)
            if hit is None:
                return False
            left.pop(hit)
        return True
    rhs = _math_text(answer).split("=")[-1]
    rhs = rhs.replace("\\infty", "oo").replace("∞", "oo").replace("+oo", "oo")
    v = _parse(rhs.strip())
    if v is None:
        return False
    if task["kind"] == "derivative":
        return bool(same(v, task["answer"]))
    return not v.free_symbols and _num_equal(v, task["answer"])


def certify(problem: str, vote_answer: Optional[str]) -> dict:
    """{'symbolic': bool, 'kind', 'sympy_answer', 'confirmed': bool, 'reason'}."""
    task = symbolic_task(problem)
    if task is None:
        return {"symbolic": False, "kind": None, "sympy_answer": None, "confirmed": False, "reason": "no_symbolic_form"}
    ok = confirm(task, vote_answer)
    return {"symbolic": True, "kind": task["kind"], "sympy_answer": task["answer_tex"], "confirmed": ok,
            "reason": "sympy_confirms_vote" if ok else ("no_vote_answer" if not vote_answer else "sympy_disagrees")}
