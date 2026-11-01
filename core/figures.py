# -*- coding: utf-8 -*-
r"""
figures.py: one schema for figures and tables (plot, table, tree, chart), with a validator, a text serialiser and a PNG renderer.
A statement must carry every artefact it refers to.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

FIGURE_KINDS = ("table", "bars", "plot", "points", "tree", "graph")


# ============================================================================= #
#  BUILDERS                                                                     #
# ============================================================================= #
def table_fig(columns, rows, caption="Tableau") -> Dict[str, Any]:
    return {"kind": "table", "caption": str(caption),
            "columns": [str(c) for c in columns],
            "rows": [[_scalar(v) for v in r] for r in rows]}


def bars_fig(labels, values, caption="Diagramme", xlabel="", ylabel="") -> Dict[str, Any]:
    return {"kind": "bars", "caption": str(caption),
            "xlabel": str(xlabel), "ylabel": str(ylabel),
            "labels": [str(l) for l in labels],
            "values": [float(v) for v in values]}


def plot_fig(expr, xmin, xmax, label="f(x)", caption="Représentation graphique",
             shade=None, var="x") -> Dict[str, Any]:
    fig = {"kind": "plot", "caption": str(caption), "var": str(var),
           "xmin": float(xmin), "xmax": float(xmax),
           "funcs": [{"expr": str(expr), "label": str(label)}]}
    if shade is not None:
        fig["shade"] = [float(shade[0]), float(shade[1])]
    return fig


def points_fig(points, caption="Repère", equal=True) -> Dict[str, Any]:
    """points: iterable of (x, y, label)."""
    return {"kind": "points", "caption": str(caption), "equal": bool(equal),
            "points": [{"x": float(px), "y": float(py), "label": str(pl)}
                       for px, py, pl in points]}


def tree_fig(branches, caption="Arbre de probabilité") -> Dict[str, Any]:
    """A two-level probability tree.

    branches: [{"label": "M", "p": 0.6,
                "children": [{"label": "D", "p": 0.05}, {"label": "D̄", "p": 0.95}]}, ...]
    """
    out = []
    for b in branches:
        out.append({
            "label": str(b["label"]), "p": float(b["p"]),
            "children": [{"label": str(c["label"]), "p": float(c["p"])}
                         for c in b.get("children", [])],
        })
    return {"kind": "tree", "caption": str(caption), "branches": out}


def graph_fig(vertices, edges, caption="Graphe", directed=False,
              weighted=False) -> Dict[str, Any]:
    """vertices: ["A","B",...]; edges: [(u, v)] or [(u, v, w)] when weighted."""
    E = []
    for e in edges:
        if weighted and len(e) >= 3:
            E.append({"u": str(e[0]), "v": str(e[1]), "w": float(e[2])})
        else:
            E.append({"u": str(e[0]), "v": str(e[1])})
    return {"kind": "graph", "caption": str(caption),
            "directed": bool(directed), "weighted": bool(weighted),
            "vertices": [str(v) for v in vertices], "edges": E}


def _scalar(v):
    """Coerce a cell to a JSON-safe scalar, keeping ints as ints."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return round(v, 6) if v != int(v) else int(v)
    return str(v)


# ============================================================================= #
#  VALIDATION                                                                   #
# ============================================================================= #
def validate_figure(fig: Any) -> Tuple[bool, List[str]]:
    """Structural validation. Returns (ok, [errors])."""
    errs: List[str] = []
    if fig is None:
        return True, []                                # no figure is valid
    if not isinstance(fig, dict):
        return False, ["figure is not an object"]

    kind = fig.get("kind")
    if kind not in FIGURE_KINDS:
        return False, [f"unknown figure kind: {kind!r}"]

    if kind == "table":
        cols, rows = fig.get("columns"), fig.get("rows")
        if not cols or not isinstance(cols, list):
            errs.append("table: missing/!list columns")
        if not rows or not isinstance(rows, list):
            errs.append("table: missing/!list rows")
        elif cols:
            bad = [i for i, r in enumerate(rows)
                   if not isinstance(r, list) or len(r) != len(cols)]
            if bad:
                errs.append(f"table: rows {bad[:4]} do not match the column count")

    elif kind == "bars":
        L, V = fig.get("labels"), fig.get("values")
        if not L or not V:
            errs.append("bars: missing labels or values")
        elif len(L) != len(V):
            errs.append(f"bars: {len(L)} labels vs {len(V)} values")

    elif kind == "plot":
        if not fig.get("funcs"):
            errs.append("plot: no functions")
        else:
            import sympy as sp
            for fn in fig["funcs"]:
                try:
                    sp.sympify(fn.get("expr", ""))
                except Exception as e:
                    errs.append(f"plot: unparseable expression {fn.get('expr')!r} ({e})")
        if fig.get("xmin") is None or fig.get("xmax") is None:
            errs.append("plot: missing xmin/xmax")
        elif float(fig["xmin"]) >= float(fig["xmax"]):
            errs.append("plot: xmin >= xmax")

    elif kind == "points":
        pts = fig.get("points")
        if not pts:
            errs.append("points: empty")
        else:
            for p in pts:
                if "x" not in p or "y" not in p:
                    errs.append("points: a point is missing x or y")
                    break

    elif kind == "tree":
        br = fig.get("branches")
        if not br:
            errs.append("tree: no branches")
        else:
            tot = sum(float(b.get("p", 0)) for b in br)
            if abs(tot - 1.0) > 1e-6:
                errs.append(f"tree: root probabilities sum to {tot:.4f}, not 1")
            for b in br:
                ch = b.get("children") or []
                if ch:
                    s = sum(float(c.get("p", 0)) for c in ch)
                    if abs(s - 1.0) > 1e-6:
                        errs.append(f"tree: children of {b.get('label')} sum to {s:.4f}, not 1")

    elif kind == "graph":
        V = set(fig.get("vertices") or [])
        if not V:
            errs.append("graph: no vertices")
        for e in fig.get("edges") or []:
            if e.get("u") not in V or e.get("v") not in V:
                errs.append(f"graph: edge {e.get('u')}–{e.get('v')} references an unknown vertex")
                break

    return (len(errs) == 0), errs


# ============================================================================= #
#  TEXT SERIALISATION  —  the heart of this module                              #
#  Every figure MUST be expressible as text, or a language model cannot reason  #
#  about the exercise that carries it.                                          #
# ============================================================================= #
def figure_to_text(fig: Any) -> str:
    """Faithful plain-text / Markdown rendering of a figure."""
    if not fig or not isinstance(fig, dict):
        return ""
    kind = fig.get("kind")
    cap = fig.get("caption", "")
    head = f"**{cap}**\n\n" if cap else ""

    if kind == "table":
        cols = [str(c) for c in fig.get("columns", [])]
        rows = fig.get("rows", [])
        w = [max(len(cols[i]), *(len(str(r[i])) for r in rows)) if rows else len(cols[i])
             for i in range(len(cols))]
        line = "| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(cols)) + " |"
        sep = "|" + "|".join("-" * (w[i] + 2) for i in range(len(cols))) + "|"
        body = "\n".join(
            "| " + " | ".join(str(r[i]).ljust(w[i]) for i in range(len(cols))) + " |"
            for r in rows)
        return head + line + "\n" + sep + "\n" + body

    if kind == "bars":
        labels, values = fig.get("labels", []), fig.get("values", [])
        xl = fig.get("xlabel") or "catégorie"
        yl = fig.get("ylabel") or "valeur"
        w0 = max([len(xl)] + [len(str(l)) for l in labels] or [1])
        rows = "\n".join(f"| {str(l).ljust(w0)} | {_fmt(v)} |" for l, v in zip(labels, values))
        return (head + f"| {xl.ljust(w0)} | {yl} |\n"
                + "|" + "-" * (w0 + 2) + "|" + "-" * (len(yl) + 2) + "|\n" + rows)

    if kind == "plot":
        var = fig.get("var", "x")
        parts = []
        for f in fig.get("funcs", []):
            lab = str(f.get("label") or "f")
            # a label like "f(x)" already names its variable — don't append another
            lhs = lab if "(" in lab else f"{lab}({var})"
            parts.append(f"{lhs} = {f.get('expr')}")
        rng = f"pour {var} ∈ [{_fmt(fig.get('xmin'))} ; {_fmt(fig.get('xmax'))}]"
        txt = head + "Courbe de " + " ; ".join(parts) + f", {rng}."
        if fig.get("shade"):
            a, b = fig["shade"]
            txt += f" La zone hachurée est l'aire sous la courbe entre {_fmt(a)} et {_fmt(b)}."
        return txt

    if kind == "points":
        pts = fig.get("points", [])
        body = "\n".join(
            f"| {p.get('label', '') or '·'} | {_fmt(p['x'])} | {_fmt(p['y'])} |" for p in pts)
        return head + "| point | x | y |\n|-------|---|---|\n" + body

    if kind == "tree":
        out = [head.rstrip("\n") if head else "Arbre de probabilité :"]
        for b in fig.get("branches", []):
            out.append(f"- P({b['label']}) = {_fmt(b['p'])}")
            for c in b.get("children", []):
                out.append(f"    - P({c['label']} | {b['label']}) = {_fmt(c['p'])}")
        return "\n".join(out)

    if kind == "graph":
        V = fig.get("vertices", [])
        E = fig.get("edges", [])
        arrow = " → " if fig.get("directed") else " — "
        lines = [head.rstrip("\n") if head else "Graphe :",
                 "Sommets : " + ", ".join(V)]
        if fig.get("weighted"):
            lines.append("Arêtes (avec poids) :")
            lines += [f"  {e['u']}{arrow}{e['v']}  (poids {_fmt(e.get('w'))})" for e in E]
        else:
            lines.append("Arêtes :")
            lines += [f"  {e['u']}{arrow}{e['v']}" for e in E]
        # adjacency matrix — the form a Bac question actually asks for
        idx = {v: i for i, v in enumerate(V)}
        Mx = [[0] * len(V) for _ in V]
        for e in E:
            Mx[idx[e["u"]]][idx[e["v"]]] = 1
            if not fig.get("directed"):
                Mx[idx[e["v"]]][idx[e["u"]]] = 1
        lines.append("Matrice d'adjacence (ordre " + ", ".join(V) + ") :")
        for v, row in zip(V, Mx):
            lines.append(f"  {v} : [" + " ".join(str(c) for c in row) + "]")
        return "\n".join(lines)

    return ""


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        if v == int(v):
            return str(int(v))
        return f"{v:.6g}"
    return str(v)


def exercise_to_text(ex: Dict[str, Any]) -> str:
    """THE function. Instruction + its figure, inline, as one self-contained string.

    Every component that shows an exercise to a human OR to a language model
    must go through here. This is what stops a judge, a solver, a tutor or a
    simulated student from ever seeing "the table below" followed by nothing.
    """
    if not ex or not isinstance(ex, dict):
        return ""
    instr = (ex.get("instruction") or "").strip()
    fig = ex.get("figure")
    if not fig:
        return instr
    body = figure_to_text(fig)
    if not body:
        return instr
    return instr + "\n\n" + body


# ============================================================================= #
#  SELF-CONTAINMENT GATE                                                        #
# ============================================================================= #
# Phrases a French Bac statement uses when it points at something it must carry.
_FIGURE_REFS = re.compile(
    r"(?:"
    r"tableau\s+(?:ci-dessous|ci-contre|suivant)"
    r"|(?:le|du|au)\s+tableau\b"
    r"|figure\s+(?:ci-dessous|ci-contre|suivante)"
    r"|(?:la|de\s+la)\s+figure\b"
    r"|graphique\s+(?:ci-dessous|ci-contre|suivant)"
    r"|(?:le|du)\s+graphique\b"
    r"|courbe\s+(?:ci-dessous|ci-contre)"
    r"|(?:le|l')\s*arbre\s+(?:ci-dessous|ci-contre|de\s+probabilit)"
    r"|(?:le|du)\s+graphe\s+(?:ci-dessous|ci-contre)"
    r"|diagramme\s+(?:ci-dessous|ci-contre)"
    r"|ci-dessous"
    r"|ci-contre"
    r"|(?:représentation|representation)\s+graphique\s+ci-"
    r")",
    re.IGNORECASE,
)


def references_figure(instruction: str) -> bool:
    """Does this statement point at a figure/table it must supply?"""
    return bool(_FIGURE_REFS.search(instruction or ""))


def check_self_contained(ex: Dict[str, Any]) -> Tuple[bool, str]:
    """A statement must carry every artefact it refers to.

    Returns (ok, reason). reason is "" when ok.
    """
    if not ex or not isinstance(ex, dict):
        return False, "exercise is not an object"

    instr = ex.get("instruction") or ""
    fig = ex.get("figure")
    needs = references_figure(instr)

    if needs and not fig:
        m = _FIGURE_REFS.search(instr)
        frag = m.group(0) if m else "a figure"
        return False, (f"the statement refers to «{frag}» but carries no figure "
                       f"— the exercise is not solvable as written")

    if fig:
        ok, errs = validate_figure(fig)
        if not ok:
            return False, "invalid figure: " + "; ".join(errs)

    # requires_figure must agree with what the exercise carries
    declared = bool(ex.get("requires_figure"))
    actual = bool(fig)
    if declared != actual:
        return False, (f"requires_figure={declared} but figure={'present' if actual else 'absent'} "
                       f"— the flag and the payload disagree")

    return True, ""


def normalise_figure_flags(ex: Dict[str, Any]) -> Dict[str, Any]:
    """`requires_figure` is True iff a figure is carried."""
    if isinstance(ex, dict):
        ex["requires_figure"] = bool(ex.get("figure"))
    return ex


# ============================================================================= #
#  ANSWER-LEAKAGE GATE: a figure supplies the data the student reasons from, never the result to produce.
# ============================================================================= #
_NUM = re.compile(r"-?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")


def _sig(v: float, digits: int = 6) -> float:
    """Round to N SIGNIFICANT digits, so 5.70425e-08 stays 5.70425e-08 instead of
    collapsing to 0.0 the way round(v, 6) would. Probabilities are frequently
    tiny; a leak detector that rounds them away is a leak detector that misses."""
    if v == 0:
        return 0.0
    from math import floor, log10
    return round(v, -int(floor(log10(abs(v)))) + (digits - 1))


def _numbers_in(text: str) -> set:
    """Significant numbers in a string, matched on significant digits."""
    out = set()
    for m in _NUM.finditer(text or ""):
        try:
            v = float(m.group(0).replace(",", "."))
        except ValueError:
            continue
        if v in (0.0, 1.0, -1.0):
            continue                      # structural, not answers
        out.add(_sig(v))
    return out


def figure_leaks_answer(ex: Dict[str, Any]) -> Tuple[bool, str]:
    """True when the figure contains the numeric answer the exercise asks for.

    Example this catches: a binomial exercise asking for P(X = 3) that also ships
    the full probability-mass table — the student just reads row 3.
    """
    fig = (ex or {}).get("figure")
    if not fig:
        return False, ""
    if fig.get("role") == "illustration":
        # An illustration must still not print the answer; we check it anyway.
        pass

    ans = ex.get("final_answer") or ""
    fig_txt = figure_to_text(fig)

    ans_nums = _numbers_in(ans)
    fig_nums = _numbers_in(fig_txt)
    if not ans_nums:
        return False, ""

    # Numbers already present in the STATEMENT are givens, not answers.
    given = _numbers_in(ex.get("instruction") or "")
    revealing = (ans_nums & fig_nums) - given
    if revealing:
        sample = sorted(revealing)[:3]
        return True, (f"the figure prints {sample} — value(s) the student is asked "
                      f"to compute; the answer can be read straight off it")
    return False, ""


# ============================================================================= #
#  RASTER RENDERING (matplotlib) — used by the UI and by PDF export             #
# ============================================================================= #
def figure_to_png(fig: Any, dpi: int = 160) -> bytes | None:
    """Render a figure to PNG bytes. Returns None if it cannot be drawn."""
    if not fig or not isinstance(fig, dict):
        return None
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    kind = fig.get("kind")
    cap = fig.get("caption", "")
    try:
        if kind == "table":
            cols, rows = fig["columns"], fig["rows"]
            f, ax = plt.subplots(figsize=(min(2 + 1.3 * len(cols), 10),
                                          0.5 + 0.34 * (len(rows) + 1)))
            ax.axis("off")
            t = ax.table(cellText=[[str(c) for c in r] for r in rows],
                         colLabels=cols, loc="center", cellLoc="center")
            t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.35)
            for (r, _), cell in t.get_celld().items():
                cell.set_edgecolor("#d6dbe4")
                if r == 0:
                    cell.set_facecolor("#eef2fa")
                    cell.set_text_props(weight="bold")
            if cap:
                ax.set_title(cap, fontsize=10, pad=10)

        elif kind == "bars":
            f, ax = plt.subplots(figsize=(6.2, 2.9))
            ax.bar([str(l) for l in fig["labels"]], fig["values"], color="#2650d6")
            ax.set_xlabel(fig.get("xlabel", "")); ax.set_ylabel(fig.get("ylabel", ""))
            ax.set_title(cap, fontsize=10)
            _axes(ax)

        elif kind == "plot":
            import sympy as sp
            var = sp.Symbol(fig.get("var", "x"))
            xmin, xmax = float(fig["xmin"]), float(fig["xmax"])
            X = np.linspace(xmin, xmax, 400)
            f, ax = plt.subplots(figsize=(6.2, 3.3))
            for fn in fig["funcs"]:
                g = sp.lambdify(var, sp.sympify(fn["expr"]), "numpy")
                with np.errstate(all="ignore"):
                    Y = np.asarray(g(X), dtype=float) * np.ones_like(X)
                ax.plot(X, Y, lw=2, color="#2650d6", label=fn.get("label", ""))
            if fig.get("shade"):
                a, b = fig["shade"]
                Xs = np.linspace(a, b, 200)
                g = sp.lambdify(var, sp.sympify(fig["funcs"][0]["expr"]), "numpy")
                with np.errstate(all="ignore"):
                    Ys = np.asarray(g(Xs), dtype=float) * np.ones_like(Xs)
                ax.fill_between(Xs, 0, Ys, alpha=0.25, color="#2650d6")
            ax.axhline(0, color="#8a97ad", lw=0.8); ax.axvline(0, color="#8a97ad", lw=0.8)
            ax.set_title(cap, fontsize=10)
            if any(fn.get("label") for fn in fig["funcs"]):
                ax.legend(frameon=False, fontsize=8)
            _axes(ax)

        elif kind == "points":
            pts = fig["points"]
            f, ax = plt.subplots(figsize=(5.2, 3.6))
            ax.scatter([p["x"] for p in pts], [p["y"] for p in pts],
                       color="#2650d6", zorder=3)
            for p in pts:
                if p.get("label"):
                    ax.annotate(p["label"], (p["x"], p["y"]), textcoords="offset points",
                                xytext=(6, 4), fontsize=9)
            if fig.get("equal"):
                ax.set_aspect("equal", adjustable="datalim")
            ax.axhline(0, color="#8a97ad", lw=0.8); ax.axvline(0, color="#8a97ad", lw=0.8)
            ax.set_title(cap, fontsize=10)
            _axes(ax)

        elif kind == "tree":
            br = fig["branches"]
            nrow = sum(max(1, len(b.get("children", []))) for b in br)
            f, ax = plt.subplots(figsize=(6.4, max(2.4, 0.75 * nrow)))
            ax.axis("off")
            y, ys = 0.0, []
            for b in br:
                ch = b.get("children") or []
                span = max(1, len(ch))
                cy = []
                for _ in range(span):
                    cy.append(y); y += 1
                ys.append((b, ch, cy))
            H = max(y - 1, 1)
            for b, ch, cy in ys:
                by = sum(cy) / len(cy)
                ax.plot([0.05, 0.42], [H / 2, by], color="#2650d6", lw=1.4)
                ax.text(0.23, (H / 2 + by) / 2 + 0.06, f"{b['p']:.4g}", fontsize=8.5,
                        color="#2650d6", ha="center")
                ax.text(0.45, by, b["label"], fontsize=10, va="center", fontweight="bold")
                for c, yy in zip(ch, cy):
                    ax.plot([0.52, 0.86], [by, yy], color="#7a8699", lw=1.2)
                    ax.text(0.69, (by + yy) / 2 + 0.06, f"{c['p']:.4g}", fontsize=8.5,
                            color="#7a8699", ha="center")
                    ax.text(0.89, yy, c["label"], fontsize=10, va="center")
            ax.text(0.0, H / 2, "•", fontsize=14, ha="center", va="center")
            ax.set_xlim(-0.04, 1.05); ax.set_ylim(-0.6, H + 0.6)
            ax.set_title(cap, fontsize=10)

        elif kind == "graph":
            V, E = fig["vertices"], fig["edges"]
            k = len(V)
            ang = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, k, endpoint=False)
            pos = {v: (np.cos(a), np.sin(a)) for v, a in zip(V, ang)}
            f, ax = plt.subplots(figsize=(4.6, 4.2))
            ax.axis("off"); ax.set_aspect("equal")
            for e in E:
                (x1, y1), (x2, y2) = pos[e["u"]], pos[e["v"]]
                if fig.get("directed"):
                    ax.annotate("", xy=(x2 * .84, y2 * .84), xytext=(x1 * .84, y1 * .84),
                                arrowprops=dict(arrowstyle="-|>", color="#7a8699", lw=1.4))
                else:
                    ax.plot([x1, x2], [y1, y2], color="#7a8699", lw=1.4, zorder=1)
                if fig.get("weighted") and e.get("w") is not None:
                    ax.text((x1 + x2) / 2, (y1 + y2) / 2, _fmt(e["w"]), fontsize=8.5,
                            color="#111c34",
                            bbox=dict(fc="white", ec="none", pad=1.2), zorder=3)
            for v, (px, py) in pos.items():
                ax.scatter([px], [py], s=520, color="#2650d6", zorder=2)
                ax.text(px, py, v, color="white", fontsize=10, fontweight="bold",
                        ha="center", va="center", zorder=3)
            ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35)
            ax.set_title(cap, fontsize=10)
        else:
            return None

        buf = io.BytesIO()
        f.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                  facecolor="white", pad_inches=0.12)
        plt.close(f)
        return buf.getvalue()
    except Exception:
        try:
            plt.close("all")
        except Exception:
            pass
        return None


def _axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d6dbe4")
    ax.grid(color="#eceff4", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, length=0)
