"""Validation of the ``claims`` gate (CPU, no LLM).

  A. the 15 exercises accepted in the paired GPU generation run, against the manual audit
     (results/gpu/recorded/generation_fr/MANUAL_AUDIT.md)
  B. false alarms on the 620 real Baccalaureate exercises of the corpus (their claims are true; any flag is a false
     positive unless the corpus itself is wrong; every flag is listed for inspection)
  C. injected false claims on correct statements: each injection must be flagged
  D. 558 LLM-generated statements from the model-selection study (held out: never used to design the gate); every flag
     was reviewed against the computed counterexample (results/cpu/claims_gate/heldout_adaptation_flags_reviewed.csv)
Output: results/cpu/claims_gate/{summary.json, corpus_flags.csv, heldout_flags.csv}
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MTAI_OFFLINE", "1")
for p in (ROOT, ROOT / "app", ROOT / "core", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

from mtai.mathgrade import wilson  # noqa: E402
from src.verification.claims import check_claims  # noqa: E402

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "claims_gate"
OUT.mkdir(parents=True, exist_ok=True)
GPU_RECORDS = ROOT / "results" / "gpu" / "recorded" / "generation_fr" / "gen_compare_fr_records.json"
AUDIT_FLAWED = {(4, "baseline"), (11, "baseline"), (1, "full"), (4, "full"), (9, "full"), (11, "full")}   # MANUAL_AUDIT.md
HELDOUT = ROOT / "evaluation" / "data" / "heldout_generated_statements.json"


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def part_a():
    rows = []
    for r in json.loads(GPU_RECORDS.read_text(encoding="utf-8")):
        if not r["verified"]:
            continue
        res = check_claims(r["statement"], {})
        rows.append({"couple": r["couple"], "arm": r["arm"], "audit_flawed": (r["couple"], r["arm"]) in AUDIT_FLAWED,
                     "gate_flagged": bool(res["problems"]), "checked": res["checked"], "problems": res["problems"]})
    flawed = [x for x in rows if x["audit_flawed"]]
    sound = [x for x in rows if not x["audit_flawed"]]
    return {"flawed_flagged": rate(sum(x["gate_flagged"] for x in flawed), len(flawed)),
            "sound_flagged": rate(sum(x["gate_flagged"] for x in sound), len(sound)), "rows": rows}


def part_b():
    from src.rag.corpus import clean_corpus, load_corpus
    recs = clean_corpus(load_corpus(str(ROOT / "data" / "MASTOURI-TUN-BAC-MATH.json")))
    rows, t0 = [], time.time()
    for i, r in enumerate(recs):
        res = check_claims(r["instruction"], {})
        rows.append({"idx": i, "checked": res["checked"], "flagged": bool(res["problems"]),
                     "problems": " | ".join(res["problems"]), "instruction": r["instruction"][:600]})
    df = pd.DataFrame(rows)
    df[df.flagged].to_csv(OUT / "corpus_flags.csv", index=False)
    return {"n": len(df), "with_checked_claims": int((df.checked > 0).sum()), "claims_checked": int(df.checked.sum()),
            "flagged": rate(int(df.flagged.sum()), len(df)), "seconds": round(time.time() - t0, 1)}


INJECT = [  # (correct statement, injected false claim) — the correct one must pass, the injected one must be flagged
    (r"Soit \(f\) définie sur \(\mathbb{R}\) par \(f(x) = x e^{-x}\). 1) Montrer que \(\lim_{x \to +\infty} f(x) = 0\).",
     r"Soit \(f\) définie sur \(\mathbb{R}\) par \(f(x) = x e^{-x}\). 1) Montrer que \(\lim_{x \to +\infty} f(x) = 1\)."),
    (r"Soit \(f(x) = e^{2x} - 6e^x + 8\). 1) Montrer que \(f(x) = (e^x - 3)^2 - 1\).",
     r"Soit \(f(x) = e^{2x} - 6e^x + 8\). 1) Montrer que \(f(x) = (e^x - 3)^2 + 1\)."),
    (r"Soit \(f(x) = x + \frac{1}{x}\) sur \(]0;+\infty[\). 1) Montrer que la droite d'équation \(y = x\) est asymptote à \((C_f)\) en \(+\infty\).",
     r"Soit \(f(x) = x + \frac{1}{x}\) sur \(]0;+\infty[\). 1) Montrer que la droite d'équation \(y = 2x\) est asymptote à \((C_f)\) en \(+\infty\)."),
    (r"Soit \(f(x) = x^2 - 2x\). 1) Montrer que \((C_f)\) admet une tangente horizontale au point d'abscisse \(1\).",
     r"Soit \(f(x) = x^2 - 2x\). 1) Montrer que \((C_f)\) admet une tangente horizontale au point d'abscisse \(2\)."),
    (r"Soit \(f(x) = x^2\). 1) Montrer que la tangente au point d'abscisse \(1\) a pour équation \(y = 2x - 1\).",
     r"Soit \(f(x) = x^2\). 1) Montrer que la tangente au point d'abscisse \(1\) a pour équation \(y = 2x + 1\)."),
    (r"Soit \(f(x) = x e^{-x}\). 1) Montrer que \(f\) admet un maximum en \(x = 1\).",
     r"Soit \(f(x) = x e^{-x}\). 1) Montrer que \(f\) admet un minimum en \(x = 1\)."),
    (r"Soit \(f(x) = \ln(x) - x\) sur \(]0;+\infty[\). 1) Montrer que \(f\) est décroissante sur \([1;+\infty[\).",
     r"Soit \(f(x) = \ln(x) - x\) sur \(]0;+\infty[\). 1) Montrer que \(f\) est croissante sur \([1;+\infty[\)."),
    (r"Soit \(f(x) = e^{x}\). 1) Montrer que \(f\) est convexe sur \(\mathbb{R}\).",
     r"Soit \(f(x) = e^{x}\). 1) Montrer que \(f\) est concave sur \(\mathbb{R}\)."),
    (r"Soit \(f(x) = x^2 + 1\). 1) Montrer que pour tout réel \(x\), \(f(x) \geq 1\).",
     r"Soit \(f(x) = x^2 + 1\). 1) Montrer que pour tout réel \(x\), \(f(x) \geq 2\)."),
    (r"Soit \(f(x) = \frac{1}{x - 2}\). 1) Montrer que la droite d'équation \(x = 2\) est asymptote à \((C_f)\).",
     r"Soit \(f(x) = \frac{1}{x - 2}\). 1) Montrer que la droite d'équation \(x = 3\) est asymptote à \((C_f)\)."),
    (r"Soit \(f(x) = x^3 - 3x\). 1) Vérifier que \(f(2) = 2\).",
     r"Soit \(f(x) = x^3 - 3x\). 1) Vérifier que \(f(2) = 3\)."),
    (r"Dans le repère \((O, \vec{u}, \vec{v})\), soit \(A\) le point d'affixe \(3i\) et \(B\) le point d'affixe \(3\). 1) Montrer que le triangle \(OAB\) est rectangle en \(O\).",
     r"Dans le repère \((O, \vec{u}, \vec{v})\), soit \(A\) le point d'affixe \(3i\) et \(B\) le point d'affixe \(-3i\). 1) Montrer que le triangle \(OAB\) est isocèle en \(O\)."),
    (r"Let \(f(x) = x^2 - 4\). 1) Show that \(f(2) = 0\).", r"Let \(f(x) = x^2 - 4\). 1) Show that \(f(2) = 1\)."),
]


def part_c():
    rows = []
    for ok_txt, bad_txt in INJECT:
        a, b = check_claims(ok_txt, {}), check_claims(bad_txt, {})
        rows.append({"correct_flagged": bool(a["problems"]), "injected_flagged": bool(b["problems"]),
                     "problem": (b["problems"] or [""])[0], "false_alarm": (a["problems"] or [""])[0]})
    return {"injected_flagged": rate(sum(r["injected_flagged"] for r in rows), len(rows)),
            "correct_flagged": rate(sum(r["correct_flagged"] for r in rows), len(rows)), "rows": rows}


def part_d():
    rows = []
    for i, r in enumerate(json.loads(HELDOUT.read_text(encoding="utf-8")), 1):
        res = check_claims(r["statement"], {})
        rows.append({"i": i, "checked": res["checked"], "flagged": bool(res["problems"]),
                     "functions": json.dumps(res["functions"], ensure_ascii=False), "problems": " || ".join(res["problems"]),
                     "statement": r["statement"]})
    df = pd.DataFrame(rows)
    df[df.flagged].drop(columns=["flagged"]).to_csv(OUT / "heldout_flags.csv", index=False)
    return {"n": len(df), "with_checked_claims": int((df.checked > 0).sum()), "flagged": rate(int(df.flagged.sum()), len(df))}


def main():
    s = {"A_gpu_audit": part_a(), "C_injection": part_c(), "B_corpus_false_alarms": part_b(), "D_heldout": part_d()}
    (OUT / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in s.items()}, indent=1, ensure_ascii=False))
    for r in s["A_gpu_audit"]["rows"]:
        print("A", r["couple"], r["arm"], "audit_flawed" if r["audit_flawed"] else "sound", "-> flagged" if r["gate_flagged"]
              else "-> pass", f"(checked {r['checked']})", r["problems"][:2])
    for r in s["C_injection"]["rows"]:
        if not r["injected_flagged"] or r["correct_flagged"]:
            print("C MISS/FA:", r)


if __name__ == "__main__":
    main()
