"""Audit of the MASTOURI-TUN-BAC-MATH corpus used by the app.

Reports: size/sections/couples, coverage of the 79 official couples (+ records outside them), multimodal
(figure-dependent) share and final-answer types (what a symbolic verifier could ever check).  Pure counting; no model.   Output: results/cpu/corpus_audit/{audit.json,couple_depth.csv}
"""
import os
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT.parent
sys.path[:0] = [str(ROOT)]
import pandas as pd  # noqa: E402
from mathgrade import _parse_expr  # noqa: E402

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "corpus_audit"
CORPUS = APP / "data" / "MASTOURI-TUN-BAC-MATH.json"
META = APP / "data" / "alignment_metadata_existing_couples_clean.json"
CHOICE = re.compile(r"\b(vrai|faux)\b|^\s*(les )?(bonnes )?r[ée]ponses? (sont|est)\s*:", re.I)


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def math_segments(ans):
    segs = re.findall(r"\\\((.+?)\\\)", ans, flags=re.S)
    return segs or ([ans] if re.search(r"\d", ans) else [])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = load(CORPUS)
    meta = {(m["section"], m["topic"]) for m in load(META)}
    couples = collections.Counter((r["section"], r["topic"]) for r in recs)
    off = {f"{s} | {t}": n for (s, t), n in couples.items() if (s, t) not in meta}
    depth = pd.DataFrame([{"section": s, "topic": t, "n": n, "official": (s, t) in meta}
                          for (s, t), n in sorted(couples.items())])
    depth.to_csv(OUT / "couple_depth.csv", index=False)
    on = depth[depth.official]
    kinds = collections.Counter()
    for r in recs:
        a = r["final_answer"]
        if CHOICE.search(a):
            kinds["choice_or_true_false"] += 1
        elif any(_parse_expr(s) is not None for s in math_segments(a)[:3]):
            kinds["has_sympy_parsable_expression"] += 1
        else:
            kinds["text_or_unparsable"] += 1
    audit = {
        "sha256": hashlib.sha256(CORPUS.read_bytes()).hexdigest(), "n_records": len(recs),
        "sections": dict(collections.Counter(r["section"] for r in recs)),
        "n_distinct_topics": len({r["topic"] for r in recs}), "n_couples": len(couples),
        # session spellings vary in the source ("principale", "control"); normalised here
        "sessions": dict(collections.Counter("principal" if "princip" in r["year"] else "controle" for r in recs)),
        "years": sorted({r["year"].split("-")[0] for r in recs}),
        "year_session_labels_raw": len({r["year"] for r in recs}),
        "n_official_couples_in_metadata": len(meta), "official_couples_covered": int(on.shape[0]),
        "records_in_official_couples": int(on.n.sum()), "records_outside_official_couples": int(sum(off.values())),
        "outside_couples_detail": off,
        "official_couple_depth": {"min": int(on.n.min()), "median": float(on.n.median()), "max": int(on.n.max()),
                                  "couples_with_<=4_records": int((on.n <= 4).sum())},
        "figure_dependent_share": round(sum(1 for r in recs if r.get("modality")) / len(recs), 3),
        "final_answer_types": dict(kinds),
        "note": "Proof-type / textual answers cannot be machine-verified by SymPy; the SymPy-verified guarantee "
                "applies to the constructive skeleton tier, not to arbitrary corpus items.",
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "outside_couples_detail"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
