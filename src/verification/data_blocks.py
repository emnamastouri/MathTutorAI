"""Deterministic data blocks: tables and trees generated from skeleton parameters, never written by the model.

``data_block(skel, lang)`` returns LaTeX (MathJax-compatible ``array``) for the families whose statement refers to a table or a
tree ("le tableau ci-dessous", "l'arbre ci-dessous"), or None.  ``figure_spec(skel)`` returns the matching structured figure
(``core/figures.py`` format) for raster or PDF rendering.  The closed-world gate accepts a deictic reference only when the
statement contains exactly the block regenerated from the skeleton.
"""
from __future__ import annotations

import re
from collections import Counter
from fractions import Fraction
from typing import Optional

import sympy as sp


def _q(v) -> str:
    """LaTeX of a number given as int/str ('1/4')."""
    try:
        e = sp.nsimplify(sp.sympify(str(v)))
    except Exception:
        return str(v)
    return sp.latex(e)


def _complement(v) -> str:
    return _q(1 - Fraction(str(v)))


def _array(rows, header_first_col=True) -> str:
    ncol = max(len(r) for r in rows)
    spec = "|" + "|".join("c" for _ in range(ncol)) + "|"
    body = " \\\\ \\hline ".join(" & ".join(r) for r in rows)
    return f"\\[\\begin{{array}}{{{spec}}}\\hline {body} \\\\ \\hline\\end{{array}}\\]"


def data_block(skel: dict, lang: str = "fr") -> Optional[str]:
    fam = skel.get("family")
    p = skel.get("params") or {}
    try:
        if fam == "stats_single" and p.get("data"):
            c = sorted(Counter(p["data"]).items())
            return _array([["x_i"] + [_q(v) for v, _ in c], ["n_i"] + [str(n) for _, n in c]])
        if fam == "stats_regression" and p.get("xs") and p.get("ys"):
            return _array([["x_i"] + [_q(v) for v in p["xs"]], ["y_i"] + [_q(v) for v in p["ys"]]])
        if fam == "random_variable" and p.get("values") and p.get("probs"):
            return _array([["x_i"] + [_q(v) for v in p["values"]], ["P(X = x_i)"] + [_q(v) for v in p["probs"]]])
        if fam == "bayes" and {"pa", "pd_a", "pd_b"} <= set(p):
            pa, pda, pdb = p["pa"], p["pd_a"], p["pd_b"]
            head = "\\text{Branche}" if lang != "en" else "\\text{Branch}"
            return _array([[head, "\\text{Probabilit\\'e}" if lang != "en" else "\\text{Probability}"],
                           ["A", _q(pa)], ["B", _complement(pa)],
                           ["D \\text{ sachant } A" if lang != "en" else "D \\text{ given } A", _q(pda)],
                           ["\\overline{D} \\text{ sachant } A" if lang != "en" else "\\overline{D} \\text{ given } A", _complement(pda)],
                           ["D \\text{ sachant } B" if lang != "en" else "D \\text{ given } B", _q(pdb)],
                           ["\\overline{D} \\text{ sachant } B" if lang != "en" else "\\overline{D} \\text{ given } B", _complement(pdb)]])
    except Exception:
        return None
    return None


def figure_spec(skel: dict):
    """Structured figure for raster/PDF rendering (core/figures.py), or None."""
    fam, p = skel.get("family"), skel.get("params") or {}
    try:
        import figures as F                       # core/figures.py
    except Exception:
        return None
    try:
        if fam == "stats_single" and p.get("data"):
            c = sorted(Counter(p["data"]).items())
            return F.table_fig(["x_i"] + [str(v) for v, _ in c], [["n_i"] + [str(n) for _, n in c]], caption="Série statistique")
        if fam == "stats_regression" and p.get("xs"):
            return F.table_fig(["x_i"] + [str(v) for v in p["xs"]], [["y_i"] + [str(v) for v in p["ys"]]], caption="Série double")
        if fam == "random_variable" and p.get("values"):
            return F.table_fig(["x_i"] + [str(v) for v in p["values"]], [["P(X=x_i)"] + [str(v) for v in p["probs"]]],
                               caption="Loi de X")
        if fam == "bayes" and {"pa", "pd_a", "pd_b"} <= set(p):
            pa, pda, pdb = (Fraction(str(p[k])) for k in ("pa", "pd_a", "pd_b"))
            return F.tree_fig([
                {"label": "A", "p": float(pa), "children": [{"label": "D", "p": float(pda)}, {"label": r"$\overline{D}$", "p": float(1 - pda)}]},
                {"label": "B", "p": float(1 - pa), "children": [{"label": "D", "p": float(pdb)}, {"label": r"$\overline{D}$", "p": float(1 - pdb)}]}])
    except Exception:
        return None
    return None


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def block_present(statement: str, skel: dict) -> bool:
    b = data_block(skel, "fr")
    b_en = data_block(skel, "en")
    s = _norm(statement)
    return bool(b) and (_norm(b) in s or (b_en is not None and _norm(b_en) in s))


def insert_block(statement: str, skel: dict, lang: str = "fr") -> str:
    """Insert the data block after the paragraph that refers to it (or after the first paragraph)."""
    b = data_block(skel, lang)
    if not b or block_present(statement, skel):
        return statement
    paras = statement.split("\n\n")
    idx = next((i for i, para in enumerate(paras) if re.search(r"ci[-\s]?dessous|below|tableau|table|arbre|tree", para, re.I)), 0)
    paras.insert(idx + 1, b)
    return "\n\n".join(paras)


def strip_block(statement: str, skel: dict) -> str:
    """The model-written prose: the statement without the deterministic block."""
    for lang in ("fr", "en"):
        b = data_block(skel, lang)
        if b and b in statement:
            return statement.replace(b, " ")
    return statement
