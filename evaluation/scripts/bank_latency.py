"""Latency of serving an exercise from the verified bank through TutorService.get_exercise (CPU, offline provider).

A bank with 3 claims_covered exercises for each of the 79 official couples (237 items, statements produced by the offline
wiring provider: the content does not matter for latency) is written to a temporary folder; then 500 requests for random
couples and students are timed end to end (bank lookup, seen-filter, tier filter, record preparation).
Output: <MTAI_OUT_ROOT or results/cpu>/bank_latency/summary.json
"""
import json
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MTAI_OFFLINE", "1")
for p in (ROOT, ROOT / "app", ROOT / "core"):
    sys.path.insert(0, str(p))

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "bank_latency"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bank_dir = tempfile.mkdtemp()
    os.environ["MTAI_BANK_DIR"] = bank_dir
    t0 = time.time()
    from mtai.service import TutorService
    svc = TutorService.build(lang="fr")
    build_s = time.time() - t0
    couples = svc.resolver.all_couples()
    gen = svc.SYS["generator"]
    template = None
    for fam in ("derivatives", "integral", "limit"):
        r = gen.generate_one(fam, "LAT", seed=3, sibling_statements=[], avoid_texts=[])
        if r.get("status") == "ACCEPTED":
            template = r
            break
    assert template is not None, "no accepted template exercise"
    for sec, top in couples:
        for k in range(3):
            svc.banks["fr"].add(dict(template, section=sec, topic=top, exercise_id=f"{sec}-{top}-{k}"), lang="fr")
    rng = random.Random(0)
    times, misses = [], 0
    for i in range(500):
        sec, top = rng.choice(couples)
        t = time.perf_counter()
        r = svc.get_exercise(sec, top, f"student{rng.randint(0, 40)}")
        times.append(time.perf_counter() - t)
        misses += not r.get("from_bank")
    q = sorted(times)
    summary = {"bank_items": svc.banks["fr"].count(), "requests": len(times), "served_from_bank": len(times) - misses,
               "p50_s": round(statistics.median(q), 4), "p95_s": round(q[int(0.95 * len(q)) - 1], 4),
               "max_s": round(q[-1], 4), "under_2s": sum(t < 2 for t in times), "service_startup_s": round(build_s, 1),
               "note": "CPU, offline provider; requests whose student had seen all 3 items of a couple fall back to live "
                       "generation and are counted as not served from the bank"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
