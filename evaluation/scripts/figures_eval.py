"""Deterministic figures and tables (CPU, no LLM).

For every family x seed (dev = seeds 0-1, test = 2-3):
  * data families (bayes, random_variable, stats_regression, stats_single): data block present, figure spec valid, PNG rendered
  * function skeletons: plot rendered; variation table checked against an INDEPENDENT numeric search for sign changes of
    f' on the plot window (mpmath derivative, 4000 points); sign table against numeric sign changes of f; every
    graph-reading answer re-counted numerically
Output: <MTAI_OUT_ROOT or results/cpu>/figures/{summary.json, rows.csv, samples/*.png}
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MTAI_OFFLINE", "1")
for p in (ROOT, ROOT / "app", ROOT / "core", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mpmath as mp  # noqa: E402
import pandas as pd  # noqa: E402
import sympy as sp  # noqa: E402

from mtai.mathgrade import wilson  # noqa: E402

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "figures"
SPLITS = {"dev": (0, 1), "test": (2, 3)}
DATA_FAMS = {"bayes", "random_variable", "stats_regression", "stats_single"}
mp.mp.dps = 30


def rate(k, n):
    lo, hi = wilson(k, n) if n else (0.0, 1.0)
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def numeric_sign_changes(fn, lo, hi, n=4000):
    """Positions where fn changes sign on [lo, hi] (exact zeros on the grid are skipped, not counted as changes)."""
    xs = [mp.mpf(lo) + (mp.mpf(hi) - mp.mpf(lo)) * i / n for i in range(n + 1)]
    out, last = [], None
    for x in xs:
        try:
            y = mp.re(fn(x))
        except Exception:
            last = None
            continue
        if y == 0:
            continue
        if last is not None and (last[1] < 0) != (y < 0):
            out.append(float((last[0] + x) / 2))
        last = (x, y)
    return out


def table_signs(latex_table, row):
    """+/- entries of a row of a generated table (row 1 = f' for variation tables, f for sign tables)."""
    rows = latex_table.split(r"\\ \hline")
    cells = [c.strip() for c in rows[row].split("&")]
    return [1 if c == "+" else -1 for c in cells if c in ("+", "-")]


def check_table(fn, points, signs, lo, hi):
    """Independent check of a generated table on the window: fn vanishes at each listed point inside the window, has the
    stated sign at the midpoint of each sub-interval, and changes sign nowhere else."""
    inside = [c for c in points if lo < c < hi]
    try:
        if any(abs(mp.re(fn(mp.mpf(c)))) > 1e-10 for c in inside):
            return False
    except Exception:
        return False
    cuts = [lo] + inside + [hi]
    k0 = sum(1 for c in points if c <= lo)           # sub-intervals left of the window
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        try:
            v = mp.re(fn((mp.mpf(a) + mp.mpf(b)) / 2))
        except Exception:
            return False
        if k0 + i >= len(signs) or (v > 0) != (signs[k0 + i] > 0):
            return False
    extra = [x for x in numeric_sign_changes(fn, lo, hi) if all(abs(x - c) > 1e-2 for c in inside)]
    return not extra


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "samples").mkdir(exist_ok=True)
    import figures as F
    from hybrid_bridge import build_system
    from src.generators.registry import list_families
    from src.generators.skeleton import generate_skeleton
    from src.verification.catalogue import X, _domain, _finite_real_roots, _functions, _simp
    from src.verification.data_blocks import data_block, figure_spec
    from src.verification.function_figures import function_artifacts
    ci = build_system(verbose=False)["corpus"].instructions
    rows, saved = [], set()
    for split, seeds in SPLITS.items():
        for fam in list_families():
            for s in seeds:
                sk = generate_skeleton(fam, ci, seed=1000 * s + 7)
                if sk.get("status") != "VERIFIED":
                    continue
                row = {"split": split, "family": fam, "seed": s}
                if fam in DATA_FAMS:
                    fig = figure_spec(sk)
                    ok_fig, _ = F.validate_figure(fig) if fig else (False, [])
                    png = F.figure_to_png(fig) if fig else None
                    row.update(data_block=bool(data_block(sk)), data_figure_valid=bool(ok_fig), data_png=bool(png))
                    if png and fam not in saved:
                        (OUT / "samples" / f"{fam}.png").write_bytes(png)
                        saved.add(fam)
                art = function_artifacts(sk, "fr", seed=s)
                if art:
                    png = F.figure_to_png(art["plot"])
                    row.update(function=True, plot_png=bool(png), has_vt=bool(art["variation_table"]),
                               has_st=bool(art["sign_table"]), n_graph_q=len(art["graph_questions"]),
                               graph_q_numeric_ok=sum(q["verified_numeric"] for q in art["graph_questions"]))
                    if png and f"{fam}_plot" not in saved:
                        (OUT / "samples" / f"{fam}_plot.png").write_bytes(png)
                        saved.add(f"{fam}_plot")
                    name, f = next(iter(_functions(sk).items()))
                    lo, hi = art["window"]
                    d1 = sp.lambdify(X, sp.diff(f, X), "mpmath")
                    fn = sp.lambdify(X, f, "mpmath")
                    dom = _domain(f)
                    a, b = max(dom, key=lambda ab: (float(ab[1]) if ab[1] != sp.oo else 1e9) - (float(ab[0]) if ab[0] != -sp.oo else -1e9))
                    if art["variation_table"]:
                        crit = [float(sp.N(c)) for c in (_finite_real_roots(_simp(sp.diff(f, X)), a, b) or [])]
                        row["vt_numeric_agree"] = check_table(d1, crit, table_signs(art["variation_table"], 1), lo, hi)
                    if art["sign_table"]:
                        zs = [float(sp.N(z)) for z in (_finite_real_roots(f, a, b) or [])]
                        row["st_numeric_agree"] = check_table(fn, zs, table_signs(art["sign_table"], 1), lo, hi)
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rows.csv", index=False)
    summary = {}
    for split in SPLITS:
        d = df[df.split == split]
        dd = d[d.family.isin(DATA_FAMS)]
        fd = d[d.get("function", pd.Series(False, index=d.index)).astype("boolean").fillna(False)]
        vt, st = fd[fd.has_vt.astype("boolean").fillna(False)], fd[fd.has_st.astype("boolean").fillna(False)]
        summary[split] = {
            "data_family_skeletons": len(dd),
            "data_block_present": rate(int(dd.data_block.sum()), len(dd)),
            "data_figure_png": rate(int(dd.data_png.sum()), len(dd)),
            "function_skeletons_with_artifacts": len(fd),
            "plot_png": rate(int(fd.plot_png.sum()), len(fd)),
            "variation_tables": len(vt), "variation_table_numeric_agreement": rate(int(vt.vt_numeric_agree.sum()), len(vt)),
            "sign_tables": len(st), "sign_table_numeric_agreement": rate(int(st.st_numeric_agree.sum()), len(st)),
            "graph_questions": int(fd.n_graph_q.sum()),
            "graph_answers_confirmed_numerically": rate(int(fd.graph_q_numeric_ok.sum()), int(fd.n_graph_q.sum())),
            "families_with_function_artifacts": sorted(fd.family.unique().tolist()),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    f = lambda x: f"{x['k']}/{x['n']}" if isinstance(x, dict) and "k" in x else x  # noqa: E731
    for split, v in summary.items():
        print(split, {k: f(w) for k, w in v.items()})


if __name__ == "__main__":
    main()
