"""Deterministic figures for function exercises: plot, variation table, sign table and graph-reading questions.

Everything is computed from the skeleton's function with SymPy; nothing is written by the model.
``function_artifacts(skel, lang, seed)`` returns
  {"name", "expr", "window": (xmin, xmax), "plot": <core/figures plot spec>, "variation_table": latex, "sign_table": latex,
   "graph_questions": [{"text", "answer", "kind", "verified_sympy", "verified_numeric"}], "caption": text}
or None when the skeleton defines no real function of x (or its study is not tractable).
"""
from __future__ import annotations

import random
from typing import List, Optional

import mpmath as mp
import sympy as sp

from .catalogue import INF, X, _domain, _finite_real_roots, _functions, _lim, _sign_on, _simp, _tex

mp.mp.dps = 30


def _num(e) -> float:
    return float(sp.N(e, 20))


def _window(a, b, pts: List) -> tuple:
    xs = [_num(p) for p in pts if p not in (INF, -INF)]
    lo = min(xs) - 2 if xs else -4.0
    hi = max(xs) + 2 if xs else 4.0
    if a != -INF:
        lo = max(lo, _num(a) + 0.05)
    if b != INF:
        hi = min(hi, _num(b) - 0.05)
    if hi - lo < 2:
        hi = lo + 4 if b == INF else hi
    return round(lo, 2), round(hi, 2)


def _bound_tex(v) -> str:
    return "+\\infty" if v == INF else "-\\infty" if v == -INF else _tex(v)


def _value_tex(v) -> str:
    if v is None:
        return ""
    return "+\\infty" if v == INF else "-\\infty" if v == -INF else _tex(v)


def variation_table(f, name: str, a, b, crit: List, lang: str) -> Optional[str]:
    d1 = _simp(sp.diff(f, X))
    cuts = [a] + crit + [b]
    signs = [_sign_on(d1, lo, hi) for lo, hi in zip(cuts, cuts[1:])]
    if None in signs:
        return None
    vals = [_lim(f, a, "+")] + [_simp(f.subs(X, c)) for c in crit] + [_lim(f, b, "-")]
    xrow, drow, frow = ["x"], [f"{name}'(x)"], [f"{name}(x)"]
    for i, c in enumerate(cuts):
        xrow.append(_bound_tex(c))
        drow.append("0" if 0 < i < len(cuts) - 1 else "")
        frow.append(_value_tex(vals[i]))
        if i < len(signs):
            xrow.append("")
            drow.append("+" if signs[i] > 0 else "-")
            frow.append("\\nearrow" if signs[i] > 0 else "\\searrow")
    spec = "|c|" + "c" * (len(xrow) - 1) + "|"
    rows = " \\\\ \\hline ".join(" & ".join(r) for r in (xrow, drow, frow))
    return f"\\[\\begin{{array}}{{{spec}}}\\hline {rows} \\\\ \\hline\\end{{array}}\\]"


def sign_table(f, name: str, a, b, zeros: List) -> Optional[str]:
    cuts = [a] + zeros + [b]
    signs = [_sign_on(f, lo, hi) for lo, hi in zip(cuts, cuts[1:])]
    if None in signs:
        return None
    xrow, srow = ["x"], [f"{name}(x)"]
    for i, c in enumerate(cuts):
        xrow.append(_bound_tex(c))
        srow.append("0" if 0 < i < len(cuts) - 1 else "")
        if i < len(signs):
            xrow.append("")
            srow.append("+" if signs[i] > 0 else "-")
    spec = "|c|" + "c" * (len(xrow) - 1) + "|"
    rows = " \\\\ \\hline ".join(" & ".join(r) for r in (xrow, srow))
    return f"\\[\\begin{{array}}{{{spec}}}\\hline {rows} \\\\ \\hline\\end{{array}}\\]"


def count_solutions_sympy(f, k, lo, hi) -> Optional[int]:
    from .claims import _timed
    s = _timed(lambda: sp.solveset(sp.Eq(f, k), X, sp.Interval(lo, hi)), 5.0)
    if s is None or not isinstance(s, sp.FiniteSet):
        return None if not (s == sp.S.EmptySet) else 0
    return len([r for r in s if r.is_real is not False])


def count_solutions_numeric(f, k, lo, hi, n=4000) -> int:
    fn = sp.lambdify(X, f - k, "mpmath")
    xs = [mp.mpf(lo) + (mp.mpf(hi) - mp.mpf(lo)) * i / n for i in range(n + 1)]
    ys = []
    for x in xs:
        try:
            ys.append(mp.re(fn(x)))
        except Exception:
            ys.append(None)
    cnt = 0
    for y1, y2 in zip(ys, ys[1:]):
        if y1 is None or y2 is None:
            continue
        if y1 == 0 or y1 * y2 < 0:
            cnt += 1
    return cnt


def graph_questions(f, name, lo, hi, extrema_values: List, rng: random.Random, lang: str, avoid=()) -> List[dict]:
    out = []
    avoid = {str(a) for a in avoid}
    vmin, vmax = _num(min(f.subs(X, lo), f.subs(X, hi), *extrema_values, key=lambda v: _num(v))), \
        _num(max(f.subs(X, lo), f.subs(X, hi), *extrema_values, key=lambda v: _num(v)))
    cands = [k for k in range(int(mp.floor(vmin)) + 1, int(mp.ceil(vmax)))
             if all(abs(_num(e) - k) > 0.3 for e in extrema_values) and str(k) not in avoid]
    if cands:
        k = rng.choice(cands)
        ns, nn = count_solutions_sympy(f, k, lo, hi), count_solutions_numeric(f, k, lo, hi)
        if ns is not None:
            text = (f"Par lecture graphique, donner le nombre de solutions de l'équation \\({name}(x) = {k}\\) sur "
                    f"\\([{lo} ; {hi}]\\)." if lang != "en" else
                    f"Reading the graph, give the number of solutions of the equation \\({name}(x) = {k}\\) on \\([{lo}, {hi}]\\).")
            out.append({"kind": "count_solutions", "text": text, "answer": str(ns), "k": k,
                        "verified_sympy": True, "verified_numeric": nn == ns})
    ints = [x0 for x0 in range(int(mp.ceil(lo)), int(mp.floor(hi)) + 1)
            if (lambda v: v.is_integer and abs(_num(v)) < 50)(_simp(f.subs(X, x0)))]
    if ints:
        x0 = rng.choice(ints)
        y0 = _simp(f.subs(X, x0))
        text = (f"Lire graphiquement l'image de \\({x0}\\) par \\({name}\\)." if lang != "en" else
                f"Read from the graph the image of \\({x0}\\) under \\({name}\\).")
        out.append({"kind": "read_value", "text": text, "answer": _tex(y0), "x0": x0,
                    "verified_sympy": True, "verified_numeric": abs(float(sp.N(f.subs(X, x0), 20)) - _num(y0)) < 1e-12})
    return out


def caption(name: str, lo, hi, lang: str) -> str:
    return (f"La courbe représentative de \\({name}\\) sur \\([{lo} ; {hi}]\\) est donnée ci-dessous (figure générée "
            f"automatiquement)." if lang != "en" else
            f"The graph of \\({name}\\) on \\([{lo}, {hi}]\\) is given below (automatically generated figure).")


def function_artifacts(skel: dict, lang: str = "fr", seed: int = 0) -> Optional[dict]:
    fns = _functions(skel)
    if not fns:
        return None
    name, f = next(iter(fns.items()))
    dom = _domain(f)
    if not dom:
        return None
    a, b = max(dom, key=lambda ab: (_num(ab[1]) if ab[1] != INF else 1e9) - (_num(ab[0]) if ab[0] != -INF else -1e9))
    d1 = _simp(sp.diff(f, X))
    crit = _finite_real_roots(d1, a, b)          # None: critical points not in closed form (no variation table)
    zeros = _finite_real_roots(f, a, b)
    lo, hi = _window(a, b, list(crit or []) + list(zeros or []))
    import figures as F                                   # core/figures.py
    plot = F.plot_fig(str(f).replace("**", "^") if False else str(f), lo, hi, label=f"{name}(x)",
                      caption="Courbe de " + name if lang != "en" else "Graph of " + name)
    ext_vals = [_simp(f.subs(X, c)) for c in (crit or [])]
    from .post_llm import _numbers
    avoid = _numbers(skel.get("final_answer", ""))
    return {"name": name, "expr": str(f), "window": (lo, hi), "plot": plot,
            "variation_table": variation_table(f, name, a, b, list(crit), lang) if crit is not None else None,
            "sign_table": sign_table(f, name, a, b, list(zeros)) if zeros is not None else None,
            "graph_questions": graph_questions(f, name, lo, hi, ext_vals, random.Random(seed), lang, avoid),
            "caption": caption(name, lo, hi, lang)}


def add_graph_part(statement: str, questions: List[str], art: Optional[dict], lang: str = "fr"):
    """Append the deterministic graph-reading part (caption + questions); the plot itself is attached to the record."""
    if not art or not art.get("graph_questions"):
        return statement, questions
    title = "\\textbf{Lecture graphique}" if lang != "en" else "\\textbf{Reading the graph}"
    n0 = len(questions)
    lines = [statement, "", title, art["caption"]]
    qs = list(questions)
    for i, q in enumerate(art["graph_questions"], 1):
        lines.append(f"{n0 + i}) {q['text']}")
        qs.append(q["text"])
    return "\n".join(lines), qs
