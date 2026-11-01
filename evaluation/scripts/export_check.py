"""Teacher export check (CPU, offline provider): the deterministic figures and tables reach the LaTeX/PDF export.

Walks the couples in curriculum order and generates claims-mode exercises with the offline provider (seed 0) until it holds two
accepted exercises per data family (bayes, random_variable, stats_regression, stats_single) and four with a function plot;
exports them with ``mtai.teacher.export_latex`` / ``export_pdf`` (with solutions) and records, per item, whether every figure of
the record became an image in the .tex and every deterministic table reached the solution, and whether pdflatex compiled the
document (a data table already typeset in the statement as a LaTeX array is not repeated as an image).  The text comes from
the offline stand-in, so this checks the export path, not the wording.
Output: <MTAI_OUT_ROOT or results/cpu>/export_check/{summary.json, exercises.pdf, exercises_latex.zip}
"""
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MTAI_OFFLINE", "1")
os.environ.pop("MTAI_BASELINE", None)
for p in (ROOT, ROOT / "app", ROOT / "core"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "export_check"
DATA_FAMS = {"bayes", "random_variable", "stats_regression", "stats_single"}
QUOTA = {**{f: 2 for f in DATA_FAMS}, "function_plot": 4}
MAX_GENERATIONS = 60


def main():
    from hybrid_bridge import build_system
    from mtai import teacher
    OUT.mkdir(parents=True, exist_ok=True)
    SYS = build_system(verbose=False)
    gen, resolver = SYS["generator"], SYS["resolver"]
    items, rows, have, tried = [], [], {k: 0 for k in QUOTA}, 0
    for sec, top in resolver.all_couples():
        if all(have[k] >= q for k, q in QUOTA.items()) or tried >= MAX_GENERATIONS:
            break
        fam = resolver.family_for_couple(sec, top)
        if fam in DATA_FAMS and have[fam] >= QUOTA[fam]:
            continue
        if fam not in DATA_FAMS and have["function_plot"] >= QUOTA["function_plot"]:
            continue
        tried += 1
        rec = gen.generate_one(fam, f"export-{tried}", seed=0, sibling_statements=[], avoid_texts=[], section=sec, topic=top,
                               scope=resolver.scope(sec, top))
        kinds = [f.get("kind") for f in rec.get("figures") or []]
        slot = fam if fam in DATA_FAMS else ("function_plot" if "plot" in kinds else None)
        if rec.get("status") != "ACCEPTED" or slot is None:
            continue
        have[slot] += 1
        items.append(dict(rec, section=sec, topic=top))
        rows.append({"section": sec, "topic": top, "family": fam, "tier": rec.get("tier"), "figure_kinds": kinds,
                     "variation_table": bool(rec.get("variation_table")), "sign_table": bool(rec.get("sign_table"))})
    z = teacher.export_latex(items, title="Contrôle de l'export", with_solutions=True)
    with zipfile.ZipFile(z) as zf:
        tex = zf.read("exercises.tex").decode("utf-8")
        pngs = sorted(n for n in zf.namelist() if n.endswith(".png"))
    parts = re.split(r"\\subsection\*\{Exercice \d+\}", tex)[1:]
    for row, rec, part in zip(rows, items, parts):
        row["figures_in_tex"] = len(re.findall(r"\\includegraphics", part))
        row["tables_in_tex"] = sum(bool(t) and t in part for t in (rec.get("variation_table"), rec.get("sign_table")))
        row["figures_expected"] = len(teacher.figures_to_embed(rec))   # data tables typeset in the statement are not repeated
        row["export_ok"] = (row["figures_in_tex"] == row["figures_expected"]
                            and row["tables_in_tex"] == row["variation_table"] + row["sign_table"])
    pdf = teacher.export_pdf(items, title="Contrôle de l'export", with_solutions=True)
    shutil.copy(z, OUT / "exercises_latex.zip")
    if pdf["pdf"]:
        shutil.copy(pdf["pdf"], OUT / "exercises.pdf")
    summary = {"provider": "offline stand-in (checks the export path, not the wording)", "generations": tried,
               "kept": len(items), "quota": QUOTA, "have": have, "figures_total": sum(len(r["figure_kinds"]) for r in rows),
               "figures_expected_in_export": sum(r["figures_expected"] for r in rows),
               "png_in_zip": len(pngs), "export_ok": sum(r.get("export_ok", False) for r in rows),
               "pdflatex": bool(shutil.which("pdflatex")), "pdf_compiled": bool(pdf["pdf"]),
               "pdflatex_note": (pdf["note"] or "")[-400:], "rows": rows}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
