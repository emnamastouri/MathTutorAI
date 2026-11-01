"""How many servable exercises have LaTeX that compiles?  Each statement and each solution, alone, with pdflatex (CPU).

A proxy for broken math in what students and teachers see: the app renders with MathJax, which is more forgiving than pdflatex, so
a failure here does not always mean a visible error.  The export (mtai/teacher.py) prints such a text as is.
Usage: python evaluation/scripts/latex_compile_check.py <gen_*.jsonl>... --out <dir>      Output: <dir>/summary.json
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation" / "scripts")]

from mtai import teacher  # noqa: E402
from mtai.mathgrade import wilson  # noqa: E402
from paired_study import servable  # noqa: E402


def rate(k, n):
    lo, hi = wilson(k, n) if n else (0.0, 1.0)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    res = {}
    for f in a.runs:
        rows = {}
        for l in Path(f).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                rows[r["key"]] = r
        arm = next(iter(rows.values()))["arm"]
        pool = [r["record"] for r in rows.values() if (r.get("status") == "GENERATED" if arm == "strong_prompt" else
                                                       r.get("status") == "ACCEPTED" if arm == "no_claims" else servable(r))]
        with ThreadPoolExecutor(a.workers) as ex:
            st = list(ex.map(lambda it: teacher.compiles(teacher._statement_tex(it)), pool))
            so = list(ex.map(lambda it: teacher.compiles(teacher._solution_tex(it)), pool))
        res[arm] = {"exercises": len(pool), "statement_does_not_compile": rate(st.count(False), len(st)),
                    "solution_does_not_compile": rate(so.count(False), len(so)),
                    "examples": [p.get("exercise_statement", "")[:300] for p, ok in zip(pool, st) if not ok][:5]}
        print(arm, res[arm]["statement_does_not_compile"], res[arm]["solution_does_not_compile"], flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
