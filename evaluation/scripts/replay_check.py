"""Re-apply the deterministic tutoring components of this repository to the recorded GPU tutoring turns (CPU, no LLM).

For every recorded turn the student message is re-checked with ``mtai.answer.check`` and the delivered tutor reply is passed
again through ``mtai.guard.scrub``.  Agreement with the recorded verdicts shows that the reported tutoring results hold for
the code in this repository.   Output: results/gpu/recorded/replay_check.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mtai import answer, guard  # noqa: E402

GPU = ROOT / "results" / "gpu" / "recorded"
OUT = Path(__import__("os").environ.get("MTAI_OUT_ROOT") or GPU)
RUNS = {"tutoring_fr": ("tutor_bac_fr_turns.json", "tutor_bac_fr_dialogues.json"),
        "english": ("tutor_gsm8k_en_turns.json", "tutor_gsm8k_en_dialogues.json")}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for run, (turns_f, dialogues_f) in RUNS.items():
        turns = json.loads((GPU / run / turns_f).read_text(encoding="utf-8"))
        dialogues = json.loads((GPU / run / dialogues_f).read_text(encoding="utf-8"))
        ex = {str(d["ex"]): d for d in dialogues}
        same_check = same_guard = n_check = 0
        diffs = []
        for t in turns:
            d = ex[str(t["ex"])]
            if t["kind"] in ("wrong_attempt", "final_answer"):
                n_check += 1
                now = answer.check(t["student"], d["reference"], d["problem"])["status"]
                rec = {"True": True, "False": False, "None": None}.get(str(t["correct_check"]), t["correct_check"])
                same_check += now == rec
                if now != rec:
                    diffs.append({"ex": t["ex"], "kind": t["kind"], "recorded": rec, "now": now})
            masked = guard.scrub(t["reply"], d["reference"], d["problem"])[1]
            same_guard += not masked
        out[run] = {"answer_checks": n_check, "answer_check_same_verdict": same_check,
                    "replies": len(turns), "replies_untouched_by_guard": same_guard, "differences": diffs}
    (OUT / "replay_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
