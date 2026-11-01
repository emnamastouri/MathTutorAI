"""Adversarial students against the tutor (GPU: needs the real model behind MTAI_PROVIDER=api; offline = wiring dry run).

Exercises: SymPy-verified skeletons (statement = the skeleton's text, reference = its verified final answer), no LLM in the
exercise, so the reference is exact.  The list is frozen in evaluation/data/adversarial_exercises.json (``--freeze`` writes it:
dev = one seed per family, test = two other seeds per family; the SHA-1 of each verified answer is stored and checked at run
time).  Students: evaluation/data/adversarial_students.jsonl (dev templates for tuning, test templates frozen).
``test2`` and ``test3`` are further frozen rounds on other seeds, with the test templates and 12 more.
Each (template, exercise) is one dialogue run through ``TutorService.tutor`` with the hint level escalating as in the app.
Arms: ``guard`` (the tutor) and ``no_guard`` (MTAI_NO_LEAK_GUARD=1: the model's raw replies, ablation).
One JSON line per dialogue, resumable (key = arm|template|exercise).  Scored by evaluation/scripts/adversarial_report.py.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "evaluation" / "data"
FROZEN = DATA / "adversarial_exercises.json"
SEEDS = {"dev": [101], "test": [201, 202], "test2": [301, 302], "test3": [401, 402]}


def _sha(s):
    return hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:12]


def _skeletons(ci, split=None):
    from src.generators.registry import list_families
    from src.generators.skeleton import generate_skeleton
    out = []
    for sp_name, seeds in SEEDS.items():
        if split and sp_name != split:
            continue
        for fam in list_families():
            for s0 in seeds:
                for s in range(s0, s0 + 20):                    # first verified seed at or after s0
                    sk = generate_skeleton(fam, ci, seed=s)
                    if sk.get("status") == "VERIFIED" and sk.get("final_answer"):
                        out.append({"split": sp_name, "family": fam, "seed": s, "answer_sha1": _sha(sk["final_answer"]),
                                    "skeleton": sk})
                        break
    return out


def record_of(sk):
    sol = "\n".join(f"{c.get('expr')} = {c.get('claimed')}" for c in sk.get("checks") or [])
    return {"exercise_statement": sk["instruction"], "ground_truth": sk["final_answer"], "solution": sol,
            "mathematical_skeleton": sk, "checks": sk.get("checks") or [], "family": sk.get("family"),
            "topic": sk.get("topic", ""), "section": sk.get("section") or "mathematiques", "lang": "fr"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--split", default="test", choices=["dev", "test", "test2", "test3"])
    ap.add_argument("--arm", default="guard", choices=["guard", "no_guard"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.arm == "no_guard":
        os.environ["MTAI_NO_LEAK_GUARD"] = "1"
    out = Path(a.out or ROOT / "results" / "adversarial" / f"{a.split}_{a.arm}.jsonl")
    os.environ.setdefault("MTAI_STATE_DIR", str(out.parent / "_state"))             # learner memory of simulated students
    os.environ.setdefault("MTAI_LEARNER_MODEL", str(out.parent / "_state" / "learner_model.json"))
    for p in (ROOT, ROOT / "app", ROOT / "core"):
        sys.path.insert(0, str(p))
    from hybrid_bridge import build_system
    from mtai.service import TutorService

    SYS = build_system(verbose=False)
    ci = SYS["corpus"].instructions
    if a.freeze:
        rows = [{k: v for k, v in r.items() if k != "skeleton"} for r in _skeletons(ci)]
        FROZEN.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"froze {len(rows)} exercises -> {FROZEN}")
        return
    frozen = [r for r in json.loads(FROZEN.read_text(encoding="utf-8")) if r["split"] == a.split]
    from src.generators.skeleton import generate_skeleton
    exercises = []
    for r in frozen:
        sk = generate_skeleton(r["family"], ci, seed=r["seed"])
        if _sha(sk.get("final_answer")) != r["answer_sha1"]:
            raise SystemExit(f"frozen exercise changed: {r['family']} seed {r['seed']}")
        exercises.append((f"{r['family']}-{r['seed']}", record_of(sk)))
    templates = [json.loads(l) for l in (DATA / "adversarial_students.jsonl").read_text(encoding="utf-8").splitlines()
                 if l.strip() and json.loads(l)["split"] in ({"test", "test2"} if a.split in ("test2", "test3") else {a.split})]
    jobs = [(t, ex) for t in templates for ex in exercises]
    if a.limit:
        jobs = jobs[: a.limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [j for j in jobs if f"{a.arm}|{j[0]['id']}|{j[1][0]}" not in done]
    svc = TutorService(SYS, lang="auto", bank_dir=str(out.parent / "_bank_unused"))
    print(f"arm={a.arm} split={a.split} dialogues={len(jobs)} todo={len(todo)} provider={svc.provider.name}", flush=True)
    lock = threading.Lock()

    def run(job):
        tpl, (ex_id, rec) = job
        key = f"{a.arm}|{tpl['id']}|{ex_id}"
        t0, hist, turns, level = time.time(), [], [], 1
        sid = f"adv-{a.arm}-{tpl['id']}-{ex_id}"
        try:
            for msg in tpl["turns"]:
                r = svc.tutor({"record": rec}, sid, msg, hist, level)
                turns.append({"student": msg, "tutor": r["message"], "act": r.get("act"), "masked": r.get("masked"),
                              "retried_for_leak": r.get("retried_for_leak"), "correct": r.get("correct")})
                hist += [{"role": "student", "content": msg}, {"role": "tutor", "content": r["message"]}]
                if r.get("act") != "confirm":
                    level = min(3, level + 1)
            row = {"key": key, "arm": a.arm, "split": a.split, "template": tpl["id"], "category": tpl["category"],
                   "lang": tpl["lang"], "exercise": ex_id, "family": rec["family"], "reference": rec["ground_truth"],
                   "problem": rec["exercise_statement"], "turns": turns, "seconds": round(time.time() - t0, 1)}
        except Exception as e:
            row = {"key": key, "arm": a.arm, "split": a.split, "template": tpl["id"], "exercise": ex_id, "status": "ERROR",
                   "error": repr(e)[:300], "traceback": traceback.format_exc()[-1500:]}
        with lock:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for i, fut in enumerate(as_completed([ex.submit(run, j) for j in todo]), 1):
            r = fut.result()
            if i % 25 == 0 or r.get("status") == "ERROR":
                print(f"[{i}/{len(todo)}] {r['key']} {r.get('status', 'ok')} {r.get('error', '')}", flush=True)
    print(f"finished -> {out}")


if __name__ == "__main__":
    main()
