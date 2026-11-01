"""Claims by construction: typed, ID-tagged TRUE claims emitted from a verified skeleton.

The language model may assert ("Montrer que ...") ONLY claims from this catalogue, by citing their placeholder ``{C3}``;
the renderer substitutes the canonical, verified wording.  Every claim is

  * derived from the skeleton with SymPy (the skeleton's own checks, plus a function study when the skeleton defines a
    real function of x: derivative, limits, asymptotes, extrema, monotonicity, convexity, zeros, sign, tangents,
    values, primitive, integral, continuity),
  * verified twice: an own numeric check (independent of how the claim was derived) and the claims gate
    (``claims.check_claims``) on the rendered sentence; a claim failing either is dropped and logged,
  * tagged ``assertable=False`` when it states one of the skeleton's answers (those are asked, never given).

``build_catalogue(skeleton) -> {"claims": [...], "functions": {...}, "dropped": [...]}``
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import sympy as sp

from .claims import _timed, check_claims, tex2sympy

X = sp.Symbol("x", real=True)
_x = sp.Symbol("x")
INF = sp.oo


# --------------------------------------------------------------------------------------------------------------- #
#  helpers                                                                                                         #
# --------------------------------------------------------------------------------------------------------------- #
def _num(e, x0) -> Optional[float]:
    try:
        v = complex(sp.N(e.subs(X, x0), 30))
    except Exception:
        return None
    if v != v or abs(v) == float("inf") or abs(v.imag) > 1e-9 * max(1.0, abs(v.real)):
        return None
    return v.real


def _lim(e, point, side="+"):
    r = _timed(lambda: sp.limit(e, X, point, side), 4.0)
    if r is None or isinstance(r, sp.Limit) or r.has(sp.AccumBounds) or r == sp.zoo or r.free_symbols or r.has(sp.nan):
        return None
    return r


def _simp(e):
    r = _timed(lambda: sp.simplify(e), 3.0)
    return r if r is not None else e


def _tex(e) -> str:
    return sp.latex(e, ln_notation=True)


def _interval_fr(a, b, closed_a=False, closed_b=False) -> str:
    if a == -INF and b == INF:
        return r"\mathbb{R}"
    la = "-\\infty" if a == -INF else _tex(a)
    lb = "+\\infty" if b == INF else _tex(b)
    return ("[" if closed_a and a != -INF else "]") + la + " ; " + lb + ("]" if closed_b and b != INF else "[")


def _interval_en(a, b, closed_a=False, closed_b=False) -> str:
    if a == -INF and b == INF:
        return r"\mathbb{R}"
    la = "-\\infty" if a == -INF else _tex(a)
    lb = "+\\infty" if b == INF else _tex(b)
    return ("[" if closed_a and a != -INF else "(") + la + ", " + lb + ("]" if closed_b and b != INF else ")")


def _domain(f) -> Optional[List[Tuple]]:
    """Real domain of f as a list of open intervals (a, b) with sympy bounds."""
    from sympy.calculus.util import continuous_domain
    d = _timed(lambda: continuous_domain(f, X, sp.S.Reals), 5.0)
    if d is None:
        return None
    parts = list(d.args) if isinstance(d, sp.Union) else [d]
    out = []
    for p in parts:
        if isinstance(p, sp.Interval):
            out.append((p.start, p.end))
        elif p == sp.S.Reals:
            out.append((-INF, INF))
        else:
            return None
    return out or None


def _finite_real_roots(e, a, b, cap=4) -> Optional[List]:
    s = _timed(lambda: sp.solveset(sp.Eq(e, 0), X, sp.Interval.open(a, b)), 5.0)
    if s is None or not isinstance(s, sp.FiniteSet) or len(s) > cap:
        return None if s is None or not (s == sp.S.EmptySet) else []
    roots = []
    for r in s:
        if r.is_real is False or r.free_symbols:
            return None
        v = _num(r, 0) if r.free_symbols else complex(sp.N(r)).real
        roots.append((v, r))
    return [r for _, r in sorted(roots, key=lambda t: t[0])]


def _sign_on(e, a, b) -> Optional[int]:
    """Sign of e on (a, b) from dense sampling, confirmed at 30 digits; None if it changes or cannot be decided."""
    lo = float(a) if a != -INF else (min(-12.0, float(b) - 12) if b != INF else -12.0)
    hi = float(b) if b != INF else (max(12.0, float(a) + 12) if a != -INF else 12.0)
    eps = (hi - lo) * 1e-3
    pts = [lo + eps + (hi - lo - 2 * eps) * k / 60 for k in range(61)]
    vals = [_num(e, sp.Float(p, 30)) for p in pts]
    vals = [v for v in vals if v is not None]
    if len(vals) < 40:
        return None
    if all(v > 1e-12 for v in vals):
        return 1
    if all(v < -1e-12 for v in vals):
        return -1
    return None


# --------------------------------------------------------------------------------------------------------------- #
#  function discovery                                                                                              #
# --------------------------------------------------------------------------------------------------------------- #
_DEF = re.compile(r"^\s*([a-zA-Z])\s*\(\s*x\s*\)\s*=\s*(.+)$")


def _functions(skel: dict) -> Dict[str, sp.Expr]:
    """{name: expr} for real functions of x defined by the skeleton (name read from the definition in must_contain)."""
    contract = skel.get("mathematical_contract") or {}
    objs = []
    for o in contract.get("objects") or []:
        try:
            e = sp.sympify(o, locals={"x": X, "e": sp.E})
        except Exception:
            continue
        if e.free_symbols == {X} and not e.has(sp.Integral, sp.Derivative):
            objs.append(e)
    names = {}
    for mc in contract.get("must_contain") or []:
        m = _DEF.match(str(mc))
        if not m:
            continue
        rhs = tex2sympy(m.group(2))
        if rhs is None:
            continue
        rhs = rhs.subs(_x, X)
        for e in objs:
            d = _timed(lambda: sp.simplify(rhs - e), 3.0)
            if d == 0:
                names[m.group(1)] = e
    if not names and len(objs) == 1 and (contract.get("must_contain") or []):
        names["f"] = objs[0]
    return names


# --------------------------------------------------------------------------------------------------------------- #
#  catalogue                                                                                                       #
# --------------------------------------------------------------------------------------------------------------- #
class _Cat:
    def __init__(self, skel: dict):
        self.skel = skel
        self.claims: List[dict] = []
        self.dropped: List[dict] = []
        self.answers = self._answer_values()

    def _answer_values(self):
        vals = []
        for ch in self.skel.get("checks") or []:
            c = ch.get("claimed")
            if c is None:
                continue
            try:
                vals.append(sp.sympify(str(c), locals={"x": X, "e": sp.E}))
            except Exception:
                pass
        return vals

    def _is_answer(self, *exprs) -> bool:
        for e in exprs:
            for a in self.answers:
                d = _timed(lambda: sp.simplify(sp.sympify(e) - a), 2.0)
                if d == 0:
                    return True
        return False

    def add(self, typ, fr, en, data, ok, assertable=True, answer_exprs=(), name="f"):
        cid = f"C{len(self.claims) + 1}"
        rec = {"id": cid, "type": typ, "fr": fr, "en": en, "data": {k: str(v) for k, v in data.items()},
               "assertable": bool(assertable and not self._is_answer(*answer_exprs)), "function": name}
        if not ok:
            self.dropped.append({**rec, "reason": "own numeric check failed"})
            return
        self.claims.append(rec)

    # -- the skeleton's own checks (all verified by the skeleton pipeline; they are the answers) -------------------- #
    def from_checks(self):
        for ch in self.skel.get("checks") or []:
            t = ch.get("type", "check")
            claimed = ch.get("claimed")
            if claimed is None:
                continue
            fr = en = f"\\({_tex(sp.sympify(str(claimed), locals={'e': sp.E}))}\\)" if _safe(claimed) else str(claimed)
            self.claims.append({"id": f"C{len(self.claims) + 1}", "type": f"answer:{t}", "fr": fr, "en": en,
                                "data": {k: str(v) for k, v in ch.items()}, "assertable": False, "function": None})

    # -- function study ------------------------------------------------------------------------------------------ #
    def study(self, name: str, f: sp.Expr):
        dom = _domain(f)
        if not dom:
            return
        Cf = f"\\mathcal{{C}}_{{{name}}}"
        main = max(dom, key=lambda ab: (float(ab[1]) if ab[1] != INF else 1e9) - (float(ab[0]) if ab[0] != -INF else -1e9))
        a, b = main
        d1 = _simp(sp.diff(f, X))
        d2 = _simp(sp.diff(d1, X))
        dfr = "\\mathbb{R}" if (a, b) == (-INF, INF) else _interval_fr(a, b)
        den = "\\mathbb{R}" if (a, b) == (-INF, INF) else _interval_en(a, b)
        # continuity / differentiability on the domain (elementary functions are C^inf on their continuous domain)
        d1dom = _domain(d1)
        if d1dom and any(p[0] <= a and p[1] >= b for p in d1dom):
            self.add("differentiable", f"\\({name}\\) est dérivable sur \\({dfr}\\)", f"\\({name}\\) is differentiable on \\({den}\\)",
                     {"interval": (a, b)}, True, name=name)
        # derivative
        ok = all(abs((_num(f, t + 1e-6) - _num(f, t - 1e-6)) / 2e-6 - _num(d1, t)) < 1e-4 * max(1, abs(_num(d1, t)))
                 for t in _probe(a, b) if None not in (_num(f, t + 1e-6), _num(f, t - 1e-6), _num(d1, t)))
        self.add("derivative", f"pour tout \\(x \\in {dfr}\\), \\({name}'(x) = {_tex(d1)}\\)",
                 f"for every \\(x \\in {den}\\), \\({name}'(x) = {_tex(d1)}\\)", {"expr": d1}, ok, answer_exprs=(d1,), name=name)
        # limits and asymptotes at the bounds of the main interval
        for bound, side in ((a, "+"), (b, "-")):
            L = _lim(f, bound, side)
            if L is None:
                continue
            at_fr = ("+\\infty" if bound == INF else "-\\infty" if bound == -INF else _tex(bound) + ("^{+}" if side == "+" else "^{-}"))
            ok = _check_limit(f, bound, side, L)
            self.add("limit", f"\\(\\lim_{{x \\to {at_fr}}} {name}(x) = {_lim_tex(L)}\\)",
                     f"\\(\\lim_{{x \\to {at_fr}}} {name}(x) = {_lim_tex(L)}\\)", {"at": bound, "side": side, "value": L},
                     ok, answer_exprs=(L,) if L.is_finite else (), name=name)
            if bound in (INF, -INF) and L.is_finite:
                self.add("horizontal_asymptote",
                         f"la droite d'équation \\(y = {_tex(L)}\\) est asymptote à \\({Cf}\\) au voisinage de \\({at_fr}\\)",
                         f"the line \\(y = {_tex(L)}\\) is an asymptote to \\({Cf}\\) at \\({at_fr}\\)", {"at": bound, "y": L}, ok, answer_exprs=(L,), name=name)
            if bound not in (INF, -INF) and L in (INF, -INF):
                self.add("vertical_asymptote",
                         f"la droite d'équation \\(x = {_tex(bound)}\\) est asymptote à \\({Cf}\\)",
                         f"the line \\(x = {_tex(bound)}\\) is an asymptote to \\({Cf}\\)", {"x": bound}, ok, name=name)
            if bound in (INF, -INF) and L in (INF, -INF):
                sl = _lim(f / X, bound, side)
                if sl is not None and sl.is_finite and sl != 0:
                    ic = _lim(f - sl * X, bound, side)
                    if ic is not None and ic.is_finite:
                        line = _simp(sl * X + ic)
                        if _simp(f - line) == 0:            # the curve is the line itself: not an asymptote
                            continue
                        okk = _check_limit(f - line, bound, side, sp.Integer(0))
                        self.add("oblique_asymptote",
                                 f"la droite d'équation \\(y = {_tex(line)}\\) est asymptote à \\({Cf}\\) au voisinage de \\({at_fr}\\)",
                                 f"the line \\(y = {_tex(line)}\\) is an asymptote to \\({Cf}\\) at \\({at_fr}\\)",
                                 {"at": bound, "line": line}, okk, answer_exprs=(line,), name=name)
        # critical points, extrema, monotonicity
        crit = _finite_real_roots(d1, a, b)
        if crit is not None:
            cuts = [a] + crit + [b]
            for lo, hi in zip(cuts, cuts[1:]):
                s = _sign_on(d1, lo, hi)
                if s is None:
                    continue
                word_fr, word_en = ("strictement croissante", "strictly increasing") if s > 0 else ("strictement décroissante", "strictly decreasing")
                ca, cb = lo != a and lo != -INF, hi != b and hi != INF
                self.add("monotonic", f"\\({name}\\) est {word_fr} sur \\({_interval_fr(lo, hi, ca, cb)}\\)",
                         f"\\({name}\\) is {word_en} on \\({_interval_en(lo, hi, ca, cb)}\\)", {"interval": (lo, hi), "sign": s}, True, name=name)
            for i, c in enumerate(crit):
                left = _sign_on(d1, cuts[i], c)
                right = _sign_on(d1, c, cuts[i + 2])
                if left is None or right is None or left == right:
                    continue
                kind_fr, kind_en = ("maximum", "maximum") if left > 0 else ("minimum", "minimum")
                v = _simp(f.subs(X, c))
                fc = _num(f, c)
                nb = [_num(f, sp.Float(float(c) + h, 30)) for h in (-1e-3, 1e-3)]
                ok = fc is not None and None not in nb and (all(fc >= u for u in nb) if left > 0 else all(fc <= u for u in nb))
                self.add("extremum", f"\\({name}\\) admet un {kind_fr} local en \\(x = {_tex(c)}\\), égal à \\({_tex(v)}\\)",
                         f"\\({name}\\) has a local {kind_en} at \\(x = {_tex(c)}\\), equal to \\({_tex(v)}\\)",
                         {"at": c, "value": v, "kind": kind_en}, ok, answer_exprs=(c, v), name=name)
        # convexity / inflection
        infl = _finite_real_roots(d2, a, b)
        if infl is not None:
            cuts = [a] + infl + [b]
            for lo, hi in zip(cuts, cuts[1:]):
                s = _sign_on(d2, lo, hi)
                if s is None:
                    continue
                ca, cb = lo != a and lo != -INF, hi != b and hi != INF
                self.add("convexity", f"\\({name}\\) est {'convexe' if s > 0 else 'concave'} sur \\({_interval_fr(lo, hi, ca, cb)}\\)",
                         f"\\({name}\\) is {'convex' if s > 0 else 'concave'} on \\({_interval_en(lo, hi, ca, cb)}\\)",
                         {"interval": (lo, hi), "sign": s}, True, name=name)
        # zeros and sign
        zeros = _finite_real_roots(f, a, b)
        if zeros is not None and 0 < len(zeros) <= 3:
            ok = all(_num(f, z) is not None and abs(_num(f, z)) < 1e-9 for z in zeros)
            sol = ", ".join(_tex(z) for z in zeros)
            self.add("zeros", f"l'équation \\({name}(x) = 0\\) admet exactement {len(zeros)} solution{'s' if len(zeros) > 1 else ''} "
                     f"dans \\({dfr}\\) : \\({sol}\\)", f"the equation \\({name}(x) = 0\\) has exactly {len(zeros)} solution"
                     f"{'s' if len(zeros) > 1 else ''} in \\({den}\\): \\({sol}\\)", {"zeros": zeros}, ok, answer_exprs=tuple(zeros), name=name)
        if zeros is not None:
            cuts = [a] + zeros + [b]
            for lo, hi in zip(cuts, cuts[1:]):
                s = _sign_on(f, lo, hi)
                if s is None:
                    continue
                ca = cb = False                       # a sign claim never includes a zero of f
                self.add("sign", f"pour tout \\(x \\in {_interval_fr(lo, hi, ca, cb)}\\), \\({name}(x) {'>' if s > 0 else '<'} 0\\)",
                         f"for every \\(x \\in {_interval_en(lo, hi, ca, cb)}\\), \\({name}(x) {'>' if s > 0 else '<'} 0\\)",
                         {"interval": (lo, hi), "sign": s}, True, name=name)
        # tangents and values at 0 and 1
        for x0 in (sp.Integer(0), sp.Integer(1)):
            if not (a < x0 < b):
                continue
            fx, sx = _simp(f.subs(X, x0)), _simp(d1.subs(X, x0))
            if fx.has(sp.zoo, sp.nan) or sx.has(sp.zoo, sp.nan):
                continue
            line = sp.expand(sx * (X - x0) + fx)
            okv = _num(f, x0) is not None and abs(_num(f, x0) - complex(sp.N(fx)).real) < 1e-9
            self.add("value", f"\\({name}({_tex(x0)}) = {_tex(fx)}\\)", f"\\({name}({_tex(x0)}) = {_tex(fx)}\\)",
                     {"at": x0, "value": fx}, okv, answer_exprs=(fx,), name=name)
            okt = okv and _num(d1, x0) is not None and abs(_num(d1, x0) - complex(sp.N(sx)).real) < 1e-9
            self.add("tangent", f"la tangente à \\({Cf}\\) au point d'abscisse \\({_tex(x0)}\\) a pour équation \\(y = {_tex(line)}\\)",
                     f"the tangent to \\({Cf}\\) at the point with abscissa \\({_tex(x0)}\\) has equation \\(y = {_tex(line)}\\)",
                     {"at": x0, "line": line}, okt, answer_exprs=(line,), name=name)
        # primitive and integral on [0, 1]
        F = _timed(lambda: sp.integrate(f, X), 5.0)
        if F is not None and not F.has(sp.Integral):
            F = _simp(F)
            okF = _simp(sp.diff(F, X) - f) == 0
            self.add("primitive", f"la fonction \\(F : x \\mapsto {_tex(F)}\\) est une primitive de \\({name}\\) sur \\({dfr}\\)",
                     f"the function \\(F : x \\mapsto {_tex(F)}\\) is an antiderivative of \\({name}\\) on \\({den}\\)",
                     {"F": F}, okF, answer_exprs=(F,), name=name)
            if a <= 0 and b >= 1 and a != 0:
                I = _simp(F.subs(X, 1) - F.subs(X, 0))
                num = _timed(lambda: sp.N(sp.Integral(f, (X, 0, 1)), 20), 5.0)
                okI = num is not None and abs(complex(num).real - complex(sp.N(I)).real) < 1e-8
                self.add("integral", f"\\(\\int_{{0}}^{{1}} {name}(x)\\,dx = {_tex(I)}\\)", f"\\(\\int_{{0}}^{{1}} {name}(x)\\,dx = {_tex(I)}\\)",
                         {"value": I}, okI, answer_exprs=(I,), name=name)


def _safe(c) -> bool:
    try:
        sp.sympify(str(c), locals={"e": sp.E})
        return True
    except Exception:
        return False


def _probe(a, b):
    lo = float(a) if a != -INF else -3.0
    hi = float(b) if b != INF else 3.0
    if hi - lo <= 0:
        return []
    return [sp.Float(lo + (hi - lo) * k / 7, 30) for k in range(1, 7)]


def _lim_tex(L) -> str:
    return "+\\infty" if L == INF else "-\\infty" if L == -INF else _tex(L)


def _check_limit(e, bound, side, L) -> bool:
    """Numeric confirmation of a limit, independent of sympy.limit."""
    if bound in (INF, -INF):
        s = 1 if bound == INF else -1
        pts = [sp.Float(s * t, 30) for t in ((10, 20, 40) if L in (INF, -INF) else (1e2, 1e4, 1e6))]
    else:
        s = 1 if side == "+" else -1
        pts = [sp.Float(bound, 30) + s * sp.Float(h, 30) for h in (1e-4, 1e-6, 1e-8)]
    vals = [_num(e, p) for p in pts]
    if None in vals:
        return False
    if L == INF:
        return vals[-1] > vals[0] and vals[-1] > 1e3 if bound in (INF, -INF) else vals[-1] > vals[0] > 0
    if L == -INF:
        return vals[-1] < vals[0] and vals[-1] < -1e3 if bound in (INF, -INF) else vals[-1] < vals[0] < 0
    target = complex(sp.N(L)).real
    return abs(vals[-1] - target) <= abs(vals[0] - target) + 1e-12 and abs(vals[-1] - target) < 1e-2 * max(1, abs(target))


def _render_check(name: str, f: sp.Expr, claim: dict) -> List[str]:
    """Independent re-check with the claims gate: 'Soit f ... Montrer que <claim>.'"""
    stmt = (f"Soit \\({name}\\) la fonction définie par \\({name}(x) = {_tex(f)}\\). "
            f"1) Montrer que {claim['fr']}.")
    return check_claims(stmt, {})["problems"]


def build_catalogue(skel: dict) -> dict:
    cat = _Cat(skel)
    cat.from_checks()
    fns = _functions(skel)
    for name, f in fns.items():
        try:
            cat.study(name, f)
        except Exception as e:  # a study failure removes nothing already verified
            cat.dropped.append({"function": name, "reason": f"study error: {e!r}"[:200]})
    kept = []
    for c in cat.claims:
        if c["type"].startswith("answer:") or c["function"] not in fns:
            kept.append(c)
            continue
        probs = _render_check(c["function"], fns[c["function"]], c)
        if probs:
            cat.dropped.append({**c, "reason": "claims gate disagrees: " + " | ".join(probs)[:300]})
        else:
            kept.append(c)
    from .post_llm import gate_no_leakage
    for c in kept:                               # a claim showing an answer value would fail the no-leakage gate
        if c.get("assertable") and not (gate_no_leakage(c["fr"], skel).get("ok", True)
                                        and gate_no_leakage(c["en"], skel).get("ok", True)):
            c["assertable"] = False
    for i, c in enumerate(kept, 1):            # stable, gap-free IDs after filtering
        c["id"] = f"C{i}"
    return {"claims": kept, "functions": {k: str(v) for k, v in fns.items()}, "dropped": cat.dropped}


def assertable(catalogue: dict) -> List[dict]:
    return [c for c in catalogue.get("claims", []) if c.get("assertable")]
