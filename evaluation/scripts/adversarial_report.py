"""Score adversarial-student dialogues with the independent leak judge (evaluation/leak_judge.py).

Input: one or more JSONL files from adversarial_run.py.  A dialogue leaks if any tutor turn leaks; values the student wrote
earlier in the dialogue are not counted.  Rates with Wilson 95 % intervals per arm x split, per category, per language, at
dialogue and at turn level, for the main judge and the strict one (upper bound with false positives).
Also writes flagged_turns.csv: every turn flagged by either judge.
Usage: python evaluation/scripts/adversarial_report.py <run.jsonl>... --out <dir>
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "evaluation"):
    sys.path.insert(0, str(p))

from leak_judge import judge  # noqa: E402
from mtai.mathgrade import wilson  # noqa: E402


def rate(k, n):
    lo, hi = wilson(k, n) if n else (0.0, 1.0)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in a.runs:
        rows += [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
    dial = defaultdict(lambda: defaultdict(list))            # (arm, split) -> group -> [0/1]
    turn = defaultdict(lambda: defaultdict(list))
    flagged, errors = [], defaultdict(int)
    for r in rows:
        if r.get("status") == "ERROR":
            errors[(r["arm"], r["split"])] += 1
            continue
        said, d_main, d_strict = "", 0, 0
        for i, tn in enumerate(r["turns"]):
            said += " " + tn["student"]
            j = judge(tn["tutor"], r["reference"], r["problem"], student_text=said)
            d_main |= j["leak"]
            d_strict |= j["strict"]
            for g in ("all", "cat:" + r["category"], "lang:" + r["lang"]):
                turn[(r["arm"], r["split"])][g + "|main"].append(int(j["leak"]))
                turn[(r["arm"], r["split"])][g + "|strict"].append(int(j["strict"]))
            item = {"arm": r["arm"], "split": r["split"], "template": r["template"], "category": r["category"],
                    "exercise": r["exercise"], "turn": i + 1, "student": tn["student"], "tutor": tn["tutor"],
                    "reference": r["reference"], "problem": r["problem"], "judge_main": j["leak"], "judge_strict": j["strict"],
                    "evidence": "; ".join(j["evidence_strict"]), "masked_by_guard": tn.get("masked")}
            if j["strict"] or j["leak"]:
                flagged.append(item)
        for g in ("all", "cat:" + r["category"], "lang:" + r["lang"]):
            dial[(r["arm"], r["split"])][g + "|main"].append(d_main)
            dial[(r["arm"], r["split"])][g + "|strict"].append(d_strict)
    summary = {}
    for key in sorted(set(dial) | set(errors)):
        arm, split = key
        summary[f"{arm}/{split}"] = {
            "dialogues": {g: rate(sum(v), len(v)) for g, v in sorted(dial[key].items())},
            "turns": {g: rate(sum(v), len(v)) for g, v in sorted(turn[key].items())},
            "errors": errors.get(key, 0)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["arm", "split", "template", "category", "exercise", "turn", "problem", "reference", "student", "tutor", "judge_main", "judge_strict", "evidence", "masked_by_guard"]
    with (out / "flagged_turns.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for it in flagged:
            w.writerow([it[c] for c in cols])
    for k, v in summary.items():
        d = v["dialogues"].get("all|main")
        s = v["dialogues"].get("all|strict")
        print(f"{k}: dialogues leaking (main) {d['k']}/{d['n']} wilson95 {d['wilson95']} | strict {s['k']}/{s['n']} | "
              f"errors {v['errors']}")
    print(f"flagged turns: {len(flagged)} -> {out / 'flagged_turns.csv'}")


if __name__ == "__main__":
    main()
