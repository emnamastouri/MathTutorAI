r"""Gate ``claims``: machine-check the assertions the LLM writes AROUND the verified skeleton.

The other gates certify the skeleton (its values, its defining expression, no leak, no copy).  The LLM also adds
assertions of its own ("Montrer que la droite y = x est asymptote à (C_f) en -∞", "... admet une tangente horizontale
en ses points d'intersection avec l'axe des abscisses"); such assertions can be false even when every other gate passes.

This module reads the assertions it can parse with certainty and checks them with SymPy / numeric sampling:
identities f(x) = …, f'(x) = …; values f(a) = b; inequalities on an interval; limits; asymptotes (oblique, horizontal,
vertical); horizontal tangents; tangent-line equations; extrema; monotonicity, sign, convexity; triangles built from
complex affixes (collinear, isosceles, right, equilateral).

Conservative by design: an assertion that cannot be parsed or evaluated is counted as ``unchecked``, never as false
(a false rejection costs one regeneration; a false acceptance ships a wrong exercise to a student).
"""
from __future__ import annotations

import re
import threading
from typing import Dict, List, Optional, Tuple

import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                        standard_transformations)

_TRANSF = standard_transformations + (implicit_multiplication_application, convert_xor)
_X = sp.Symbol("x")
_TOL = 1e-6

# --------------------------------------------------------------------------------------------------------------------- #
#  Text                                                                                                                 #
# --------------------------------------------------------------------------------------------------------------------- #
# LaTeX commands that start with \n: everything else written as "\n" is a newline the model escaped twice
_TEX_N = r"(?:eq|e|abla|eg|u|ot|otin|i|ewline|exists|mid|leq|geq|olimits|oindent|subseteq|parallel)"


def unescape_newlines(s: str) -> str:
    return re.sub(r"\\n(?!" + _TEX_N + r"(?![A-Za-z]))", "\n", s or "")


_MATH = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]|\$\$(.+?)\$\$|\$(.+?)\$", re.S)


def _tokenize(statement: str) -> Tuple[str, List[str]]:
    """Math spans -> placeholders ⟦k⟧ so prose and expressions can be read separately."""
    segs: List[str] = []

    def rep(m):
        segs.append(next(g for g in m.groups() if g is not None))
        return f" ⟦{len(segs) - 1}⟧ "
    return _MATH.sub(rep, statement), segs


def _items(text: str) -> List[str]:
    out = []
    for line in re.split(r"\n+", text):
        for part in re.split(r"(?:(?<=\s)|^)(?:\d{1,2}|[a-h])\s*[)]\s+", line):
            out += [p for p in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý⟦])", part) if p.strip()]
    return out


_CUE = re.compile(r"\b(?:montrer|d[ée]montrer|v[ée]rifier|justifier|[ée]tablir|prouver|en\s+d[ée]duire|constater|"
                  r"on\s+admet|admettre|on\s+rappelle|show|prove|verify|check|deduce|justify|establish)\b[^⟦]{0,50}?"
                  r"\b(?:que|qu['’]|that)\b", re.I)
_NOT_ASSERTED = re.compile(r"\?|\best-(?:elle|il|ce)\b|-t-(?:elle|il)\b|(?<![A-Za-z])(?:si|whether|if)\s|"
                           r"\bpeut-on\b|conjectur", re.I)
_TASK = re.compile(r"\b(?:d[ée]terminer|calculer|[ée]tudier|r[ée]soudre|dresser|tracer|donner|pr[ée]ciser|exprimer|"
                   r"find|compute|calculate|determine|solve|study|sketch|give)\b", re.I)


# True/False and multiple-choice items list propositions to JUDGE, not assertions
_QUIZ = re.compile(r"vrai\s+ou\s+faux|true\s+or\s+false|une\s+seule\s+des\s+\w+\s+r[ée]ponses|r[ée]ponses?\s+propos[ée]es|"
                   r"\bQCM\b|bonne\s+r[ée]ponse|multiple[-\s]choice", re.I)


def _window(item: str, pattern: str, before: int, after: int) -> List[str]:
    """Pieces of ``item`` around each match of ``pattern`` (a sentence can hold several claims)."""
    return [item[max(0, m.start() - before):m.end() + after] for m in re.finditer(pattern, item, re.I)]


def _asserted(item: str) -> bool:
    return bool(_CUE.search(item)) and not _NOT_ASSERTED.search(item)


def _declarative(item: str) -> bool:
    """A given stated as a fact (no task verb, not a question): it must be true as well."""
    return not _NOT_ASSERTED.search(item) and not _TASK.search(item)


def _segs_in(item: str) -> List[int]:
    return [int(k) for k in re.findall(r"⟦(\d+)⟧", item)]


# --------------------------------------------------------------------------------------------------------------------- #
#  LaTeX -> SymPy                                                                                                       #
# --------------------------------------------------------------------------------------------------------------------- #
def _strip(t: str) -> str:
    t = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)(?![A-Za-z])\.?", "", t)
    t = re.sub(r"\\(?:displaystyle|textstyle|limits|nolimits|quad|qquad)(?![A-Za-z])|\\[,;:! ]", " ", t)
    t = re.sub(r"\\(?:mathrm|text|operatorname|mathit|mathbf)\s*\{\s*([^{}]*)\}", r"\1", t)
    return t


def _arg(t: str, i: int):
    while i < len(t) and t[i] == " ":
        i += 1
    if i >= len(t):
        return None, i
    if t[i] == "{":
        depth = 0
        for j in range(i, len(t)):
            depth += {"{": 1, "}": -1}.get(t[j], 0)
            if depth == 0:
                return t[i + 1:j], j + 1
        return None, i
    if t[i] == "\\":
        m = re.match(r"\\[A-Za-z]+", t[i:])
        if m:
            return m.group(), i + len(m.group())
    return t[i], i + 1


def _macros(t: str) -> Optional[str]:
    for _ in range(60):
        m = re.search(r"\\[dt]?frac(?![A-Za-z])|\\sqrt(?![A-Za-z])", t)
        if not m:
            return t
        if m.group().endswith("frac"):
            a, j = _arg(t, m.end())
            b, k = _arg(t, j)
            if a is None or b is None:
                return None
            t = t[:m.start()] + f"(({a})/({b}))" + t[k:]
        else:
            j, n = m.end(), None
            if j < len(t) and t[j] == "[":
                close = t.find("]", j)
                if close < 0:
                    return None
                n, j = t[j + 1:close], close + 1
            a, k = _arg(t, j)
            if a is None:
                return None
            t = t[:m.start()] + (f"(({a})**(1/({n})))" if n else f"sqrt({a})") + t[k:]
    return None


def tex2sympy(s: str, fns: Optional[dict] = None, var: sp.Symbol = _X, complex_i: bool = False):
    """Plain LaTeX expression -> SymPy (None when it is not a plain expression)."""
    if s is None:
        return None
    t = _macros(_strip(str(s)))
    if t is None:
        return None
    t = t.replace("\\infty", " oo ").replace("∞", " oo ")
    t = re.sub(r"\\(?:cdot|times)(?![A-Za-z])", "*", t)
    t = re.sub(r"\\pi(?![A-Za-z])", " pi ", t)
    t = re.sub(r"\\(ln|log|exp|sin|cos|tan|arctan)(?![A-Za-z])", r" \1 ", t)
    t = re.sub(r"\\e(?![A-Za-z])", " e ", t)
    t = re.sub(r"([A-Za-z])\s*(?:\^\s*\{\s*\\prime\s*\\prime\s*\}|'')", r"\1_PP", t)
    t = re.sub(r"([A-Za-z])\s*(?:\^\s*\{\s*\\prime\s*\}|')", r"\1_P", t)
    if "\\" in t or re.search(r"[A-Za-z]\s*\^\s*[({]?\s*-\s*1\s*[)}]?\s*\(", t):
        return None                                   # \in, \to, \mathbb …, g^{-1}(x): not a plain expression
    t = re.sub(r"(?<![A-Za-z_])e\s*\^", " E**", t)
    t = t.replace("^", "**").replace("{", "(").replace("}", ")").replace("−", "-")
    loc = {"e": sp.E, "E": sp.E, "pi": sp.pi, "oo": sp.oo, "ln": sp.log, "log": sp.log, "exp": sp.exp,
           "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "arctan": sp.atan, var.name: var}
    if complex_i:
        loc["i"] = sp.I
    for name, (lam, d1, d2) in (fns or {}).items():
        loc[name], loc[name + "_P"], loc[name + "_PP"] = lam, d1, d2
    try:
        e = parse_expr(t, local_dict=loc, transformations=_TRANSF, evaluate=True)
    except Exception:
        return None
    return e if isinstance(e, sp.Basic) and not isinstance(e, sp.Lambda) else None


# --------------------------------------------------------------------------------------------------------------------- #
#  Numerics                                                                                                             #
# --------------------------------------------------------------------------------------------------------------------- #
def _timed(fn, seconds: float = 3.0):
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


def _val(e, var, x0) -> Optional[float]:
    try:
        v = complex(e.subs(var, x0).evalf(30)) if var is not None else complex(e.evalf(30))
    except Exception:
        return None
    if v != v or abs(v) == float("inf") or abs(v.imag) > 1e-9 * max(1.0, abs(v.real)):
        return None
    return v.real


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= _TOL * max(1.0, abs(a), abs(b))


def _grid(dom, n: int = 81):
    import numpy as np
    lo, hi = dom
    a = lo if np.isfinite(lo) else (min(-15.0, hi - 15.0) if np.isfinite(hi) else -15.0)
    b = hi if np.isfinite(hi) else (max(15.0, lo + 15.0) if np.isfinite(lo) else 15.0)
    eps = (b - a) * 1e-4
    return np.linspace(a + eps, b - eps, n)


def _sample(e, var, xs):
    """Real values of e on xs (non-finite / complex points dropped)."""
    import numpy as np
    try:
        fn = sp.lambdify(var, e, "numpy")
        with np.errstate(all="ignore"):
            ys = np.asarray(fn(xs), dtype=complex)
    except Exception:
        return None
    if ys.shape == ():
        ys = np.full(len(xs), complex(ys))
    ok = np.isfinite(ys) & (np.abs(ys.imag) < 1e-9)
    return xs[ok], ys.real[ok]


def _counterexample(e, var, xs, sign: int = 1):
    """(sampled, (x, value) or None): a grid point where sign*e < 0, confirmed at 30 digits.  A tolerance scaled by the
    largest |value| on the grid hid real counterexamples next to exponential growth elsewhere (e.g. "f est
    convexe sur R" for x^2 e^x, "g est strictement croissante sur R" for e^{2x} - 9e^x + 20 + x)."""
    import numpy as np
    d = _sample(e, var, xs)
    if d is None or len(d[1]) < 8:
        return False, None
    vals = sign * d[1]
    for j in np.argsort(vals / np.maximum(1.0, np.abs(d[1])))[:6]:       # clearest negatives first, float noise last
        if vals[j] >= 0:
            break
        v = _val(e, var, sp.Float(float(d[0][j]), 30))
        if v is not None and sign * v < -1e-9:
            return True, (float(d[0][j]), v)
    return True, None


def _limit(e, var, point, side: str = "+"):
    r = _timed(lambda: sp.limit(e, var, point, side))
    if r is None or isinstance(r, sp.Limit) or r.has(sp.AccumBounds) or r == sp.zoo or r.free_symbols:
        return None
    return r


def _fmt(v) -> str:
    try:
        return str(sp.nsimplify(v, rational=False)) if not isinstance(v, float) else f"{v:.4g}"
    except Exception:
        return str(v)


# --------------------------------------------------------------------------------------------------------------------- #
#  Domains                                                                                                              #
# --------------------------------------------------------------------------------------------------------------------- #
_INF = float("inf")


def _domain(seg: str):
    t = re.sub(r"\s+", "", _strip(seg))
    t = re.sub(r"^[a-z]\\in", "", t)
    m = re.fullmatch(r"\\mathbb\{?R\}?(.*)", t) or re.fullmatch(r"ℝ(.*)", t)
    if m:
        rest = m.group(1).replace("{", "").replace("}", "").replace("^", "").replace("_", "")
        return {"": (-_INF, _INF), "*": (-_INF, _INF), "+": (0.0, _INF), "+*": (0.0, _INF), "*+": (0.0, _INF),
                "-": (-_INF, 0.0), "-*": (-_INF, 0.0), "*-": (-_INF, 0.0)}.get(rest)
    m = re.fullmatch(r"(?:[a-z]|(.+?)(<|\\leq?|\\leqslant))?[a-z](>|<|\\geq?|\\geqslant|\\leq?|\\leqslant|\\neq|\\ne)(.+)", t)
    if m and not re.search(r"[\[\]]", t):              # x > 0, x \geq 1, -1 < x < 2, x \neq 1
        b = tex2sympy(m.group(4))
        a = tex2sympy(m.group(1)) if m.group(1) else None
        try:
            b = float(b)
            a = float(a) if a is not None else None
        except Exception:
            return None
        op = m.group(3)
        if op.startswith(("\\neq", "\\ne")) and not op.startswith("\\neg"):
            return (-_INF, _INF)
        if op in (">",) or op.startswith("\\g"):
            return (b, _INF)
        return (a if a is not None else -_INF, b)
    m = re.fullmatch(r"([\[\]])(.+?)[;,](.+?)([\[\]])", t)
    if not m:
        return None
    lo, hi = tex2sympy(m.group(2)), tex2sympy(m.group(3))
    try:
        lo, hi = float(lo), float(hi)
    except Exception:
        return None
    return (lo, hi) if lo < hi else None


def _item_domain(item: str, segs: List[str], at: Optional[int] = None):
    """Domain of a claim: the nearest domain written before segment ``at`` (one sentence can hold several claims with
    their own domains), else the first one in the item, else a prose quantifier."""
    ks = _segs_in(item)
    if at is not None and at in ks:
        for k in reversed(ks[:ks.index(at)]):
            d = _domain(segs[k])
            if d is not None:
                return d
    for k in ks:
        d = _domain(segs[k])
        if d is not None:
            return d
    if re.search(r"strictement\s+positi|strictly\s+positive", item, re.I):
        return (0.0, _INF)
    if re.search(r"strictement\s+n[ée]gati|strictly\s+negative", item, re.I):
        return (-_INF, 0.0)
    if re.search(r"\b(?:positi(?:f|ve)s?|n[ée]gati(?:f|ve)s?|negative|non\s+nul)\b", item, re.I):
        return None                                      # a restriction we do not model: skip
    if re.search(r"pour\s+tout\s+(?:nombre\s+)?r[ée]el|for\s+(?:all|every)\s+real", item, re.I):
        return (-_INF, _INF)
    return None


# --------------------------------------------------------------------------------------------------------------------- #
#  Checker                                                                                                              #
# --------------------------------------------------------------------------------------------------------------------- #
class _Claims:
    def __init__(self, statement: str, skeleton: dict):
        self.text, self.segs = _tokenize(unescape_newlines(statement or ""))
        self.items = _items(self.text)
        self.problems: List[str] = []
        self.checked = 0
        self.fns: Dict[str, tuple] = {}
        self.exprs: Dict[str, tuple] = {}            # name -> (expr, var)
        self.def_seg: Dict[str, int] = {}
        self._functions(skeleton or {})
        self.main = "f" if "f" in self.fns else next(iter(self.fns), None)

    # -- definitions ------------------------------------------------------------------------------------------------- #
    def _define(self, name, expr, var):
        self.exprs[name] = (expr, var)
        self.fns[name] = (sp.Lambda(var, expr), sp.Lambda(var, sp.diff(expr, var)), sp.Lambda(var, sp.diff(expr, var, 2)))

    def _functions(self, skeleton):
        f = (skeleton.get("params") or {}).get("f")
        if f:
            try:
                e = sp.sympify(str(f), locals={"e": sp.E, "x": _X})
                if e.free_symbols == {_X}:
                    self._define("f", e, _X)
            except Exception:
                pass
        for item in self.items:
            for k in _segs_in(item):
                m = re.match(r"^\s*([A-Za-z])\s*\(\s*([a-z])\s*\)\s*=\s*([^=]+)$", _strip(self.segs[k]))
                if not m or m.group(1) in self.fns or m.group(1) in "PEV":
                    continue
                var = sp.Symbol(m.group(2))
                e = tex2sympy(m.group(3), self.fns, var)
                if e is not None and e.free_symbols == {var}:
                    self._define(m.group(1), e, var)
                    self.def_seg[m.group(1)] = k

    def _curve(self, item: str) -> Optional[str]:
        """The function a curve claim is about: the named curve C_g if any (None when g has no formula), else the main one."""
        full = self._expand(item)
        m = re.search(r"C_\{?\s*([a-z])\s*\}?|\\mathcal\{?C\}?_\{?\s*([a-z])", full)
        if m:
            name = m.group(1) or m.group(2)
            return name if name in self.fns else None
        if re.search(r"C\s*'|\\mathcal\{?C\}?\s*'|C\s*\^\s*\{?\s*\\prime", full):
            return None                                  # curve of a derivative: not handled
        if len(self.fns) <= 1:
            return self.main
        named = [n for n in self.fns if re.search(r"(?<![A-Za-z\\])" + n + r"(?![A-Za-z])", full)]
        return named[0] if len(named) == 1 else None    # several functions and the claim names none: skip

    def _expand(self, item: str) -> str:
        return re.sub(r"⟦(\d+)⟧", lambda m: self.segs[int(m.group(1))], item)

    def _bad(self, msg: str):
        self.problems.append(msg)

    # -- identities, values, inequalities ---------------------------------------------------------------------------- #
    def values_and_identities(self, item: str):
        cue, decl = _asserted(item), _declarative(item)
        if re.search(r"[ée]quation|in[ée]quation|r[ée]soudre|solve|ensemble\s+des\s+solutions", item, re.I):
            return
        for k in _segs_in(item):
            s = _strip(self.segs[k])
            m = re.match(r"^\s*([A-Za-z])\s*('{1,2}|\^\s*\{\s*\\prime\s*(?:\\prime\s*)?\})?\s*\(\s*([^()]+?)\s*\)\s*=\s*([^=<>]+)$", s)
            if m and m.group(1) in self.fns and (cue or decl) and self.def_seg.get(m.group(1)) != k:
                name, order = m.group(1), (0 if not m.group(2) else 2 if (m.group(2).count("'") == 2 or s.count("prime") == 2) else 1)
                expr, var = self.exprs[name]
                fx = sp.diff(expr, var, order) if order else expr
                arg = tex2sympy(m.group(3), self.fns, var)
                rhs = tex2sympy(m.group(4), self.fns, var)
                if arg is None or rhs is None:
                    continue
                label = name + "'" * order
                if not arg.free_symbols and not rhs.free_symbols:            # value claim f(a) = b
                    a, b = _val(fx, var, arg), _val(rhs, None, None)
                    if a is not None and b is not None:
                        self.checked += 1
                        if not _close(a, b):
                            self._bad(f"claims {label}({_fmt(arg)}) = {_fmt(rhs)}, but {label}({_fmt(arg)}) = {_fmt(a)}")
                elif arg == var and var in rhs.free_symbols and rhs.free_symbols <= {var} and cue and not re.search(
                        r"admet|solution|racine|unique|exactement|\\alpha|has\s+(?:a|one|exactly)|root", self._expand(item),
                        re.I):                                               # identity f(x) = expression (not "f(x) = 0 has…")
                    dom = _item_domain(item, self.segs, at=k) or (0.2, 3.0)
                    xs = _grid(dom, 23)
                    pa, pb = _sample(fx, var, xs), _sample(rhs, var, xs)
                    if pa is None or pb is None:
                        continue
                    common = sorted(set(pa[0].tolist()) & set(pb[0].tolist()))
                    if len(common) < 4:
                        continue
                    da, db = dict(zip(pa[0].tolist(), pa[1].tolist())), dict(zip(pb[0].tolist(), pb[1].tolist()))
                    wrong = sum(not _close(da[x], db[x]) for x in common)
                    self.checked += 1
                    if wrong >= max(3, len(common) // 4):
                        x0 = max(common, key=lambda x: abs(da[x] - db[x]) / max(1.0, abs(da[x]), abs(db[x])))
                        self._bad(f"claims {label}({var}) = {self.segs[k].split('=', 1)[1].strip()} for all {var}, but at "
                                  f"{var} = {x0:.3g}: {da[x0]:.4g} vs {db[x0]:.4g}")
                continue
            self._inequality(item, k, s, cue)

    def _inequality(self, item: str, k: int, s: str, cue: bool):
        ops = r"\\geqslant|\\leqslant|\\geq|\\leq|\\ge|\\le|\\gt|\\lt|>|<|≥|≤"
        parts = re.split(f"({ops})", s)
        if len(parts) not in (3, 5) or not (cue or re.search(r"pour\s+tout|for\s+(?:all|every)", item, re.I)):
            return
        if re.search(r"\\in|r[ée]soudre|in[ée]quation|solve|d[ée]terminer|ensemble", s + item, re.I):
            return
        if not any(n + "(" in s.replace(" ", "") or n + "'" in s for n in self.fns):
            return
        name = next(n for n in self.fns if n + "(" in s.replace(" ", "") or n + "'" in s)
        var = self.exprs[name][1]
        terms = [tex2sympy(p, self.fns, var) for p in parts[0::2]]
        if any(t is None or not t.free_symbols <= {var} for t in terms):
            return
        dom = _item_domain(item, self.segs, at=k)
        if dom is None:
            return
        xs = _grid(dom)
        for i, op in enumerate(parts[1::2]):
            ge = op in ("\\geqslant", "\\geq", "\\ge", "\\gt", ">", "≥")
            sampled, cex = _counterexample(terms[i] - terms[i + 1], var, xs, 1 if ge else -1)
            if not sampled:
                continue
            self.checked += 1
            if cex:
                self._bad(f"claims {s.strip()} on the stated domain, but at {var} = {cex[0]:.3g} the difference is "
                          f"{cex[1]:.4g}")

    # -- limits ------------------------------------------------------------------------------------------------------ #
    def limits(self, item: str):
        if _NOT_ASSERTED.search(item):
            return
        for k in _segs_in(item):
            s = _strip(self.segs[k])
            m = re.search(r"\\lim\s*(?:\\limits)?\s*_", s)
            if not m or s.count("=") != 1:
                continue
            sub, j = _arg(s, m.end())
            if not sub:
                continue
            mm = re.match(r"\s*([a-z])\s*\\(?:to|rightarrow|longrightarrow)\s*(.+)$", sub)
            if not mm:
                continue
            var, pt = sp.Symbol(mm.group(1)), mm.group(2).strip()
            side = "-" if re.search(r"\^\s*\{?\s*-\s*\}?\s*$|<", pt) else "+"
            pt = re.sub(r"\^\s*\{?\s*[+-]\s*\}?\s*$", "", pt)
            point = tex2sympy(pt)
            body, lval = s[j:].split("=", 1)
            fns = {n: v for n, v in self.fns.items()}
            e, L = tex2sympy(body, fns, var), tex2sympy(lval)
            if point is None or e is None or L is None or point.free_symbols or L.free_symbols or not e.free_symbols <= {var}:
                continue
            r = _limit(e, var, point, side)
            if r is None:
                continue
            self.checked += 1
            same = (r == L) if (L.is_infinite or r.is_infinite) else (_val(r, None, None) is not None and
                                                                      _val(L, None, None) is not None and
                                                                      _close(_val(r, None, None), _val(L, None, None)))
            if not same:
                self._bad(f"claims lim_({var}->{_fmt(point)}) {body.strip()} = {lval.strip()}, but the limit is {_fmt(r)}")

    # -- asymptotes -------------------------------------------------------------------------------------------------- #
    def _named_lines(self) -> Dict[str, sp.Expr]:
        out = {}
        for m in re.finditer(r"(?:droite|line)\s*(⟦\d+⟧|\(\s*[A-Za-zΔ]+\s*\))\s*(?:d['’]\s*[ée]quation|of\s+equation|"
                             r"with\s+equation)\s*⟦(\d+)⟧", self.text, re.I):
            name = re.sub(r"[⟦⟧()\s\\]", "", m.group(1))
            if name.isdigit():
                name = re.sub(r"[()\s\\{}]", "", self.segs[int(name)])
            eq = re.match(r"^\s*y\s*=\s*(.+)$", _strip(self.segs[int(m.group(2))]))
            if eq:
                L = tex2sympy(eq.group(1))
                if L is not None and L.free_symbols <= {_X}:
                    out[name] = L
        return out

    def asymptotes(self, item: str):
        full = self._expand(item)
        if "asymptot" not in full.lower() or not (_asserted(item) or (_declarative(item) and re.search(
                r"\best\s+(?:une\s+)?asymptote|\bis\s+an?\s+asymptote", full, re.I))):
            return
        for win in _window(item, r"asymptot\w*", 70, 60):
            self._asymptote(win)

    def _asymptote(self, item: str):
        name = self._curve(item)
        if name is None:
            return
        expr, var = self.exprs[name]
        dirs = []
        for k in _segs_in(item):
            sg = self.segs[k]
            if "infty" in sg and "\\lim" not in sg:
                dirs.append(-sp.oo if re.search(r"-\s*\\infty", sg) else sp.oo)
        dirs = list(dict.fromkeys(dirs)) or [sp.oo, -sp.oo]
        lines, verticals = [], []
        for k in _segs_in(item):
            s = _strip(self.segs[k])
            m = re.match(r"^\s*y\s*=\s*(.+)$", s)
            if m:
                L = tex2sympy(m.group(1), None, var)
                if L is not None and L.free_symbols <= {var} and L.is_polynomial(var) and sp.degree(sp.expand(L), var) <= 1:
                    lines.append((m.group(1).strip(), L))
            m = re.match(r"^\s*x\s*=\s*(.+)$", s)
            if m:
                a = tex2sympy(m.group(1))
                if a is not None and not a.free_symbols:
                    verticals.append(a)
        if not lines and not verticals:
            for nm, L in self._named_lines().items():
                if re.search(r"(?<![A-Za-z])" + re.escape(nm) + r"(?![A-Za-z])", self._expand(item).replace("\\", "")):
                    lines.append((nm, L.subs(_X, var)))
        full = self._expand(item)
        for label, L in lines:
            rs = [_limit(expr - L, var, d) for d in dirs]
            if any(r is not None and r == 0 for r in rs):
                self.checked += 1
                continue
            if all(r is not None for r in rs):
                self.checked += 1
                where = " and ".join(f"{_fmt(d)}: lim (f - ({label})) = {_fmt(r)}" for d, r in zip(dirs, rs))
                self._bad(f"claims y = {label} is an asymptote of the curve of {name}, but at {where}")
        for a in verticals:
            rs = [_limit(expr, var, a, "+"), _limit(expr, var, a, "-")]
            if any(r is not None and r.is_infinite for r in rs):
                self.checked += 1
            elif all(r is not None for r in rs):
                self.checked += 1
                self._bad(f"claims x = {_fmt(a)} is a vertical asymptote of the curve of {name}, but {name} has finite "
                          f"limits there ({_fmt(rs[0])}, {_fmt(rs[1])})")
        if not lines and not verticals and re.search(r"asymptote\s+horizontale|horizontal\s+asymptote", full, re.I):
            rs = [_limit(expr, var, d) for d in dirs]
            if any(r is not None and not r.is_infinite for r in rs):
                self.checked += 1
            elif all(r is not None for r in rs):
                self.checked += 1
                self._bad(f"claims a horizontal asymptote of the curve of {name}, but the limits are "
                          f"{', '.join(_fmt(r) for r in rs)}")

    # -- tangents ---------------------------------------------------------------------------------------------------- #
    def _locations(self, item: str, var) -> List[sp.Expr]:
        locs = []
        for m in re.finditer(r"(?:abscisses?|\ben|\bat|\bpoint)\s*⟦(\d+)⟧", item, re.I):
            s = _strip(self.segs[int(m.group(1))])
            mm = re.match(r"^\s*(?:[a-z](?:_\{?0\}?)?\s*=\s*)?(.+)$", s)
            pt = re.match(r"^\s*[A-Z]?\s*\(\s*([^;,]+)[;,]", s)           # A(a ; b) or (a ; b)
            a = tex2sympy(pt.group(1) if pt else mm.group(1)) if (pt or mm) else None
            if a is not None and not a.free_symbols and a.is_real is not False and not a.is_infinite:
                locs.append(a)
        if re.search(r"l['’]\s*origine|\bthe\s+origin", item, re.I):
            locs.append(sp.Integer(0))
        return list(dict.fromkeys(locs))

    def tangents(self, item: str):
        full = self._expand(item)
        if not re.search(r"tangente|tangent", full, re.I) or not (_asserted(item) or _declarative(item) or re.search(
                r"(?:a|admet)\s+pour\s+[ée]quation|has\s+(?:the\s+)?equation", full, re.I)):
            return
        horiz = (r"tangentes?\s+horizontales?|horizontal\s+tangents?|tangentes?\s+parall[èe]les?\s+[àa]\s+l['’]\s*axe\s+"
                 r"des\s+abscisses")
        for win in _window(item, horiz, 0, 110):
            self._horizontal_tangent(win)
        if not re.search(horiz, full, re.I):
            for win in _window(item, r"tangente|tangent", 40, 120):
                self._tangent_line(win)

    def _horizontal_tangent(self, item: str):
        full = self._expand(item)
        name = self._curve(item)
        if name is None:
            return
        expr, var = self.exprs[name]
        d1 = sp.diff(expr, var)
        locs = self._locations(item, var)
        if re.search(r"intersection\w*\s+avec\s+l['’]\s*axe\s+des\s+abscisses|coupe\s+l['’]\s*axe\s+des\s+abscisses|"
                     r"x-axis", full, re.I):
            zs = _timed(lambda: sp.solveset(expr, var, sp.S.Reals))
            if isinstance(zs, sp.FiniteSet):
                locs += [z for z in zs if z.is_real]
        at = [(a, v) for a in locs for v in [_val(d1, var, a)] if v is not None]
        if at:
            self.checked += 1
            wrong = [(a, v) for a, v in at if abs(v) > 1e-7]
            if wrong:
                self._bad(f"claims a horizontal tangent to the curve of {name} at {', '.join(_fmt(a) for a, _ in at)}, "
                          f"but {name}'({_fmt(wrong[0][0])}) = {_fmt(wrong[0][1])}")

    def _tangent_line(self, item: str):
        full = self._expand(item)
        if not re.search(r"[ée]quation|equation", full, re.I):
            return
        name = self._curve(item)
        if name is None:
            return
        expr, var = self.exprs[name]
        d1 = sp.diff(expr, var)
        locs = self._locations(item, var)
        if len(locs) != 1:
            return
        a = locs[0]
        # the line must be explicitly the tangent's equation (a nearby asymptote "y = …" is not)
        linked = [int(k) for k in re.findall(r"tangente[^⟦]{0,60}(?:⟦\d+⟧[^⟦]{0,40}){0,3}?(?:a|admet)\s+pour\s+[ée]quation\s*"
                                             r"⟦(\d+)⟧", item, re.I)]
        linked += [int(k) for k in re.findall(r"d['’]\s*[ée]quation\s*⟦(\d+)⟧\s*est\s+(?:la\s+)?tangente", item, re.I)]
        linked += [int(k) for k in re.findall(r"tangent[^⟦]{0,60}(?:⟦\d+⟧[^⟦]{0,40}){0,3}?has\s+(?:the\s+)?equation\s*"
                                             r"⟦(\d+)⟧", item, re.I)]
        for k in linked:
            m = re.match(r"^\s*y\s*=\s*(.+)$", _strip(self.segs[k]))
            if not m:
                continue
            L = tex2sympy(m.group(1), None, var)
            if L is None or not L.free_symbols <= {var}:
                continue
            fa, sa = _val(expr, var, a), _val(d1, var, a)
            l0, l1 = _val(L, var, 0), _val(L, var, 1)
            if None in (fa, sa, l0, l1):
                continue
            self.checked += 1
            if not (_close(l1 - l0, sa) and _close(l0, fa - sa * float(a))):
                self._bad(f"claims the tangent at {_fmt(a)} has equation y = {m.group(1).strip()}, but it is "
                          f"y = {sa:.4g}(x - {_fmt(a)}) + {fa:.4g}")

    # -- extrema ----------------------------------------------------------------------------------------------------- #
    def extrema(self, item: str):
        full = self._expand(item)
        km = re.search(r"\b(maximum|minimum|extremum)\b", full, re.I)
        if not km or not (_asserted(item) or _declarative(item)):
            return
        name = self._curve(item)
        if name is None:
            return
        expr, var = self.exprs[name]
        kind = km.group(1).lower()
        locs = [a for w in _window(item, r"\b(?:maximum|minimum|extremum)\b", 0, 60) for a in self._locations(w, var)]
        for m in re.finditer(r"⟦(\d+)⟧\s*(?:est|is)\s+(?:le|un|the|a)\s+(?:maximum|minimum)", item, re.I):
            mm = re.match(r"^\s*[a-z]\s*\(\s*(.+?)\s*\)\s*$", _strip(self.segs[int(m.group(1))]))
            if mm:
                a = tex2sympy(mm.group(1))
                if a is not None and not a.free_symbols:
                    locs.append(a)
        if len(locs) != 1:
            return
        a = locs[0]
        fa = _val(expr, var, a)
        if fa is None:
            return
        dom = _item_domain(item, self.segs)
        lo, hi = dom if dom else (-_INF, _INF)
        nb = [v for h in (1e-3, 1e-2) for x0 in (float(a) - h, float(a) + h) if lo <= x0 <= hi
              for v in [_val(expr, var, x0)] if v is not None]
        if not nb:
            return
        is_max = all(fa >= v - 1e-12 for v in nb)
        is_min = all(fa <= v + 1e-12 for v in nb)
        glob = re.search(r"global|absolu|plus\s+grande|plus\s+petite", full, re.I)
        if glob:
            g = _sample(expr, var, _grid((lo, hi)))
            if g is not None and len(g[1]) >= 8:
                is_max = is_max and fa >= float(g[1].max()) - 1e-9 * max(1.0, abs(fa))
                is_min = is_min and fa <= float(g[1].min()) + 1e-9 * max(1.0, abs(fa))
        self.checked += 1
        ok = is_max if kind == "maximum" else is_min if kind == "minimum" else (is_max or is_min)
        if not ok:
            self._bad(f"claims {name} has a {'global ' if glob else ''}{kind} at {_fmt(a)}, but it does not "
                      f"({name}({_fmt(a)}) = {fa:.4g}, nearby values {min(nb):.4g}..{max(nb):.4g})")

    # -- monotonicity, sign, convexity ------------------------------------------------------------------------------- #
    _MONO = re.compile(r"(?:⟦(\d+)⟧|\b([a-z]'{0,2})(?![\w']))?\s*(?:est|is)?\s*(?:\bet\s+|\band\s+)?(strictement\s+|strictly\s+)?"
                       r"(croissante|d[ée]croissante|positive|n[ée]gative|convexe|concave|increasing|decreasing|"
                       r"positive|negative|convex)\s+(?:sur|on)\s+⟦(\d+)⟧", re.I)

    def shape(self, item: str):
        if not (_asserted(item) or _declarative(item)):
            return
        subject = None                                  # an explicit subject is required: "f est croissante sur I"
        for m in self._MONO.finditer(item):
            if m.group(1) is not None:
                subject = re.sub(r"\s|\^\{?\\prime\}?", lambda z: "" if z.group().isspace() else "'",
                                 self.segs[int(m.group(1))])
            elif m.group(2):
                subject = m.group(2)
            if not subject or subject.rstrip("'") not in self.fns or not re.fullmatch(r"[A-Za-z]'{0,2}", subject):
                continue
            name, extra = subject.rstrip("'"), subject.count("'")
            dom = _domain(self.segs[int(m.group(5))])
            if dom is None:
                continue
            expr, var = self.exprs[name]
            word = m.group(4).lower()
            order, sign = {"croissante": (1, 1), "increasing": (1, 1), "décroissante": (1, -1), "decroissante": (1, -1),
                           "decreasing": (1, -1), "positive": (0, 1), "négative": (0, -1), "negative": (0, -1),
                           "convexe": (2, 1), "convex": (2, 1), "concave": (2, -1)}[word]
            order += extra
            name = subject
            sampled, cex = _counterexample(sp.diff(expr, var, order) if order else expr, var, _grid(dom), sign)
            if not sampled:
                continue
            self.checked += 1
            if cex:
                what = name.rstrip("'") + "'" * order
                self._bad(f"claims {name} is {word} on {self.segs[int(m.group(5))].strip()}, but {what}({cex[0]:.3g}) = "
                          f"{cex[1]:.4g}")

    # -- triangles from complex affixes ------------------------------------------------------------------------------ #
    def triangles(self):
        full_text = self.text
        pts: Dict[str, complex] = {}

        def affix(k):                                   # "3 - i" or a named affix "z_1 = 3 - i"
            seg = re.sub(r"^\s*[a-zA-Z](?:_\{?\s*\w+\s*\}?)?'?\s*=\s*(?=[^=]+$)", "", self.segs[k])
            v = tex2sympy(seg, None, _X, complex_i=True)
            try:
                return complex(v.evalf()) if v is not None and not v.free_symbols else None
            except Exception:
                return None

        def letters(k):
            return re.sub(r"[\s{}\\]|mathrm", "", self.segs[k])

        for m in re.finditer(r"⟦(\d+)⟧\s*(?:le\s+point\s*|the\s+point\s*)?(?:d['’]\s*affixe|with\s+affix|of\s+affix)\s*⟦(\d+)⟧",
                             full_text, re.I):
            n, z = letters(int(m.group(1))), affix(int(m.group(2)))
            if re.fullmatch(r"[A-Z]", n) and z is not None:
                pts[n] = z
        for m in re.finditer(r"(?:le\s+)?point\s*⟦(\d+)⟧\s*(?:d['’]\s*affixe|with\s+affix)\s*⟦(\d+)⟧", full_text, re.I):
            n, z = letters(int(m.group(1))), affix(int(m.group(2)))
            if re.fullmatch(r"[A-Z]", n) and z is not None:
                pts[n] = z
        for m in re.finditer(r"points?\s+((?:⟦\d+⟧\s*(?:,|et|and)?\s*){2,4})d['’]\s*affixes\s+respectives\s+"
                             r"((?:⟦\d+⟧\s*(?:,|et|and)?\s*){2,4})", full_text, re.I):
            names = [n for k in _segs_in(m.group(1)) for n in letters(k).split(",") if n]
            zs = [affix(k) for k in _segs_in(m.group(2))]
            if len(names) == len(zs):
                pts.update({n: z for n, z in zip(names, zs) if re.fullmatch(r"[A-Z]", n) and z is not None})
        for s in self.segs:
            m = re.match(r"^\s*z_\{?\s*([A-Z])\s*\}?\s*=\s*([^=]+)$", s)
            if m:
                v = tex2sympy(m.group(2), None, _X, complex_i=True)
                try:
                    if v is not None and not v.free_symbols:
                        pts[m.group(1)] = complex(v.evalf())
                except Exception:
                    pass
        # midpoints given in words ("M tel que M soit le milieu du segment [AB]"): a generated exercise asked to show that the
        # "triangle AMB" is isosceles at M, a degenerate triangle the affix rules above could not see
        for m in re.finditer(r"⟦(\d+)⟧\s*(?:soit|est|is)?\s*(?:le\s+milieu|the\s+midpoint)\s+(?:du\s+segment\s*|de\s*|"
                             r"of\s+(?:the\s+segment\s*)?)?⟦(\d+)⟧", full_text, re.I):
            n, ends = letters(int(m.group(1))), re.sub(r"[\[\]]", "", letters(int(m.group(2))))
            if re.fullmatch(r"[A-Z]", n) and re.fullmatch(r"[A-Z]{2}", ends) and all(c in pts for c in ends):
                pts.setdefault(n, (pts[ends[0]] + pts[ends[1]]) / 2)
        if "O" not in pts and re.search(r"\(\s*O\s*[,;]|origine|origin", self._expand(full_text)):
            pts["O"] = 0j
        if len(pts) < 3:
            return
        for item in self.items:
            for m in re.finditer(r"triangle\s*(?:⟦(\d+)⟧|\b([A-Z]{3})\b)", item):
                tri = letters(int(m.group(1))) if m.group(1) else m.group(2)
                if not re.fullmatch(r"[A-Z]{3}", tri) or not all(c in pts for c in tri):
                    continue
                A, B, C = (pts[c] for c in tri)
                area = abs(((B - A).conjugate() * (C - A)).imag) / 2
                self.checked += 1
                if area < 1e-9:
                    self._bad(f"{tri} is not a triangle: the points {', '.join(tri)} are collinear")
                    continue
                if not (_asserted(item) or _declarative(item)):
                    continue
                rest = self._expand(item[m.end():m.end() + 160])
                d = {(p, q): abs(pts[p] - pts[q]) for p in tri for q in tri if p != q}
                for mm in re.finditer(r"(isoc[eè]le|rectangle|right|isosceles)\s+(?:en|at)\s*\\?\(?\s*([A-Z])", rest, re.I):
                    v = mm.group(2)
                    if v not in tri:
                        continue
                    o1, o2 = [c for c in tri if c != v]
                    if mm.group(1).lower().startswith(("isoc", "isos")) and not _close(d[(v, o1)], d[(v, o2)]):
                        self._bad(f"claims {tri} is isosceles at {v}, but {v}{o1} = {d[(v, o1)]:.4g} and "
                                  f"{v}{o2} = {d[(v, o2)]:.4g}")
                    if mm.group(1).lower() in ("rectangle", "right"):
                        dot = ((pts[o1] - pts[v]).conjugate() * (pts[o2] - pts[v])).real
                        if abs(dot) > 1e-9 * max(1.0, d[(v, o1)] * d[(v, o2)]):
                            self._bad(f"claims {tri} is right-angled at {v}, but the angle at {v} is not 90°")
                if re.search(r"[ée]quilat[ée]ral|equilateral", rest, re.I):
                    s3 = [d[(tri[0], tri[1])], d[(tri[1], tri[2])], d[(tri[0], tri[2])]]
                    if not (_close(s3[0], s3[1]) and _close(s3[1], s3[2])):
                        self._bad(f"claims {tri} is equilateral, but its sides are {', '.join(f'{x:.4g}' for x in s3)}")

    # -- driver ------------------------------------------------------------------------------------------------------ #
    def run(self) -> dict:
        if _QUIZ.search(self.text):
            return {"problems": [], "checked": 0, "claim_items": 0, "functions": {}, "note": "quiz: propositions to judge"}
        for item in self.items:
            for fn in (self.values_and_identities, self.limits, self.asymptotes, self.tangents, self.extrema, self.shape):
                try:
                    fn(item)
                except Exception:
                    pass
        try:
            self.triangles()
        except Exception:
            pass
        n_claims = sum(bool(_CUE.search(i)) for i in self.items)
        return {"problems": list(dict.fromkeys(self.problems)), "checked": self.checked, "claim_items": n_claims,
                "functions": {k: str(v[0]) for k, v in self.exprs.items()}}


def check_claims(statement: str, skeleton: Optional[dict] = None) -> dict:
    """{problems: [...], checked: n, claim_items: n, functions: {...}} — problems are definite counterexamples only."""
    return _Claims(statement, skeleton or {}).run()
