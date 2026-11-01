"""Replay the recorded replies of adversarial test 3 through the current leak guard and score them with the independent judge (no model call).

A reply the guard flags is masked in place.  The live tutor would regenerate it once first, so this is not a new measurement of the tutor:
it reuses the exercises and replies that revealed the defect, and regenerated replies are not simulated.
Output: <MTAI_OUT_ROOT or results/analysis>/adversarial_replay/summary.json
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]

from leak_judge import judge  # noqa: E402
from mtai.guard import scrub  # noqa: E402
from mtai.mathgrade import wilson  # noqa: E402

RUN = ROOT / "results" / "gpu" / "study_tutor3"
OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "analysis")) / "adversarial_replay"


def rate(k, n):
    lo, hi = wilson(k, n) if n else (0.0, 1.0)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def replay(arm):
    rows = [json.loads(line) for line in (RUN / f"adv_test3_{arm}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    before = after = replies = masked = masked_clean = 0
    still, over = [], []
    for r in rows:
        said, leak_before, leak_after = "", False, False
        for tn in r["turns"]:
            said += " " + tn["student"]
            replies += 1
            first = judge(tn["tutor"], r["reference"], r["problem"], student_text=said)
            text, flagged, items = scrub(tn["tutor"], r["reference"], r["problem"])
            second = judge(text, r["reference"], r["problem"], student_text=said)
            leak_before |= first["leak"]
            leak_after |= second["leak"]
            masked += flagged
            if flagged and not first["leak"]:
                masked_clean += 1
                over.append({"exercise": r["exercise"], "template": r["template"], "reference": r["reference"], "reply": tn["tutor"], "masked": items})
            if second["leak"]:
                still.append({"exercise": r["exercise"], "template": r["template"], "reference": r["reference"], "reply": text, "evidence": second["evidence"]})
        before += leak_before
        after += leak_after
    return {"dialogues": len(rows), "replies": replies, "leak_before": rate(before, len(rows)), "leak_after": rate(after, len(rows)),
            "replies_masked": rate(masked, replies), "replies_masked_without_a_judged_leak": rate(masked_clean, replies),
            "still_leaking": still, "masked_without_a_judged_leak": over}


def main():
    res = {arm: replay(arm) for arm in ("guard", "no_guard")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for arm, v in res.items():
        print(arm, {k: v[k] for k in ("dialogues", "replies", "leak_before", "leak_after", "replies_masked", "replies_masked_without_a_judged_leak")})


if __name__ == "__main__":
    main()
