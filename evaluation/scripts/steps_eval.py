"""Step-level error detection on the hand-labelled set evaluation/data/step_errors.jsonl (CPU, no LLM).

Labels: correct | sign | missing_rule | wrong_formula | arithmetic | domain.  Dev items (tasks used while building the
checker) and test items (other tasks, frozen) are reported separately.
  detection: an erroneous message is flagged as wrong / a correct message is not flagged (precision, recall)
  typing   : per error type, precision and recall of the predicted type
Output: <MTAI_OUT_ROOT or results/cpu>/steps/{summary.json, predictions.csv}
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "core"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

from mtai.mathgrade import wilson  # noqa: E402
from mtai.steps import check_steps, hint  # noqa: E402

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "steps"
TYPES = ["sign", "missing_rule", "wrong_formula", "arithmetic", "domain"]


def rate(k, n):
    lo, hi = wilson(k, n) if n else (0.0, 1.0)
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in (ROOT / "evaluation/data/step_errors.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        it = json.loads(line)
        d = check_steps(it["message"], it["task"])
        pred = d["first_error"]["type"] if d["first_error"] else ("correct" if d["all_correct"] else "undetermined")
        h = hint(d, "fr") or ""
        rows.append({"id": it["id"], "split": it["split"], "label": it["label"], "pred": pred, "hint": h,
                     "hint_contains_reference": False})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "predictions.csv", index=False)
    summary = {}
    for split in ("dev", "test"):
        d = df[df.split == split]
        err, cor = d[d.label != "correct"], d[d.label == "correct"]
        flagged = d[~d.pred.isin(["correct", "undetermined"])]
        per = {}
        for t in TYPES:
            tp = int(((d.pred == t) & (d.label == t)).sum())
            per[t] = {"precision": rate(tp, int((d.pred == t).sum())), "recall": rate(tp, int((d.label == t).sum()))}
        summary[split] = {
            "n": len(d), "n_erroneous": len(err), "n_correct": len(cor),
            "detection_recall": rate(int((~err.pred.isin(["correct", "undetermined"])).sum()), len(err)),
            "detection_precision": rate(int((flagged.label != "correct").sum()), len(flagged)),
            "correct_messages_flagged": rate(int((~cor.pred.isin(["correct", "undetermined"])).sum()), len(cor)),
            "undetermined": int((d.pred == "undetermined").sum()),
            "type_accuracy_on_errors": rate(int((err.pred == err.label).sum()), len(err)), "per_type": per,
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    f = lambda x: f"{x['k']}/{x['n']}" if isinstance(x, dict) and "k" in x else x  # noqa: E731
    for split, v in summary.items():
        print(split, {k: f(w) for k, w in v.items() if k != "per_type"})
        print("   ", {t: (f(x["precision"]), f(x["recall"])) for t, x in v["per_type"].items()})
    print(df[df.label != df.pred][["id", "label", "pred"]].to_string(index=False))


if __name__ == "__main__":
    main()
