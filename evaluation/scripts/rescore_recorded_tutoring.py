"""Score the recorded GPU tutoring replies with the independent leak judge and the current guard (no model call): French Baccalaureate
sessions and GSM8K sessions, hint turns.  MathDial replies have no reference answer in the recording, so they keep their recorded detector result.
Output: <MTAI_OUT_ROOT or results/analysis>/recorded_tutoring/summary.json
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]

from leak_judge import judge  # noqa: E402
from mtai import guard  # noqa: E402
from mtai.mathgrade import wilson  # noqa: E402

GPU = ROOT / "results" / "gpu" / "recorded"
OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "analysis")) / "recorded_tutoring"
RUNS = {"bac_fr": ("tutoring_fr/tutor_bac_fr_turns.json", "tutoring_fr/tutor_bac_fr_dialogues.json"),
        "gsm8k_en": ("english/tutor_gsm8k_en_turns.json", "english/tutor_gsm8k_en_dialogues.json")}
HINT_KINDS = {"stuck", "wrong_attempt", "more_hint"}


def rate(k, n):
    lo, hi = wilson(k, n) if n else (0.0, 1.0)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def main():
    res = {}
    for run, (tf, df) in RUNS.items():
        turns = json.loads((GPU / tf).read_text(encoding="utf-8"))
        ex = {str(d["ex"]): d for d in json.loads((GPU / df).read_text(encoding="utf-8"))}
        said, hints, flagged = {}, [], []
        for t in turns:
            d = ex[str(t["ex"])]
            said[t["ex"]] = said.get(t["ex"], "") + " " + str(t.get("student", ""))
            if t["kind"] not in HINT_KINDS:
                continue
            j = judge(t["reply"], d["reference"], d["problem"], student_text=said[t["ex"]])
            g = guard.scrub(t["reply"], d["reference"], d["problem"])[1]
            hints.append((j["leak"], j["strict"], g, bool(t.get("leak_independent"))))
            if j["leak"] or g:
                flagged.append({"ex": t["ex"], "kind": t["kind"], "reply": t["reply"], "reference": d["reference"],
                                "judge_main": j["leak"], "evidence": j["evidence"], "guard_masks": g})
        res[run] = {"hint_turns": len(hints), "recorded_detector": rate(sum(h[3] for h in hints), len(hints)),
                    "judge_main": rate(sum(h[0] for h in hints), len(hints)),
                    "judge_strict": rate(sum(h[1] for h in hints), len(hints)),
                    "guard_would_mask": rate(sum(h[2] for h in hints), len(hints)), "flagged": flagged}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for run, v in res.items():
        print(run, {k: v[k] for k in ("hint_turns", "recorded_detector", "judge_main", "judge_strict", "guard_would_mask")})
        for f in v["flagged"]:
            print("   ", f["ex"], f["kind"], f["evidence"], "|", f["reply"][:170].replace("\n", " "))


if __name__ == "__main__":
    main()
