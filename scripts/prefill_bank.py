"""Resumable, parallel generation over (section, topic) couples x seeds.  Used to prefill the exercise bank and as the runner
of the paired generation study (one process per arm, because the baseline switch is process-wide).

    python scripts/prefill_bank.py --arm full --seeds 1 2 3 --workers 8 --out results/gpu/<id>/gen_full.jsonl
    python scripts/prefill_bank.py --arm baseline ...     # free formulation and baseline gates (MTAI_BASELINE=1)
    python scripts/prefill_bank.py --arm no_claims ...   # ablation: current gates, free formulation
    python scripts/prefill_bank.py --arm no_repair ...   # ablation: no targeted re-formulation
    python scripts/prefill_bank.py --arm strong_prompt ... # LLM only, one strong prompt, gates run as an audit

Every finished job is one JSON line (key = section|topic|seed); an interrupted run resumes by skipping finished keys.
Accepted exercises are added to the bank (``--bank-dir``) unless ``--no-bank``.  Provider: whatever provider_mode() selects
(MTAI_PROVIDER=api + MTAI_API_BASE for a vLLM server; MTAI_OFFLINE=1 for the CPU wiring stand-in).
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "full": {},
    "baseline": {"MTAI_BASELINE": "1"},
    "no_claims": {"MTAI_CLAIMS_MODE": "free"},
    "no_repair": {"MTAI_REPAIR": "0"},
    "strong_prompt": {},
}


def load_recorded_run(path, bank_dir, lang):
    from mtai.bank import ExerciseBank
    bank = ExerciseBank(bank_dir or os.environ.get("MTAI_BANK_DIR") or str(ROOT / "data" / "bank"), lang)
    added = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rec = row.get("record") or {}
        if row.get("status") == "ACCEPTED":
            added += bank.add({**rec, "status": "ACCEPTED", "section": row["section"], "topic": row["topic"], "tier": row.get("tier"),
                               "mathematical_skeleton": rec.get("skeleton")}, model="recorded run", lang=lang)
    print(f"{added} exercises added to {bank.path}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="full", choices=sorted(ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--couples", default="all", help="'all' or a JSON file with [[section, topic], ...]")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lang", default="fr")
    ap.add_argument("--limit", type=int, default=0, help="first N jobs only (dry runs)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bank-dir", default=None)
    ap.add_argument("--no-bank", action="store_true")
    ap.add_argument("--from-run", default=None, help="fill the bank from the accepted exercises of a recorded run (no model needed)")
    a = ap.parse_args(argv)
    if not (a.out or a.from_run):
        ap.error("--out is required")
    os.environ.update(ARMS[a.arm])                 # before any project import: the switches are read at import/call time
    os.environ["MTAI_GEN_LANG"] = a.lang
    for p in (ROOT, ROOT / "app", ROOT / "core"):
        sys.path.insert(0, str(p))
    if a.from_run:
        return load_recorded_run(a.from_run, a.bank_dir, a.lang)
    from hybrid_bridge import build_system
    from mtai.bank import ExerciseBank
    from src.pipeline import HybridBacGenerator

    SYS = build_system(verbose=False)
    cfg, resolver = SYS["cfg"], SYS["resolver"]
    base = SYS["generator"]
    couples = resolver.all_couples() if a.couples == "all" else [tuple(c) for c in json.loads(Path(a.couples).read_text())]
    jobs = [(sec, top, s) for s in a.seeds for sec, top in couples]
    if a.limit:
        jobs = jobs[: a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    todo = [j for j in jobs if f"{j[0]}|{j[1]}|{j[2]}" not in done]
    print(f"arm={a.arm} jobs={len(jobs)} done={len(jobs) - len(todo)} todo={len(todo)} provider={base.provider.name}",
          flush=True)
    bank = None if a.no_bank else ExerciseBank(a.bank_dir or os.environ.get("MTAI_BANK_DIR") or str(ROOT / "data" / "bank"),
                                                a.lang)
    lock, local = threading.Lock(), threading.local()

    def gen():
        if not hasattr(local, "g"):
            local.g = HybridBacGenerator(cfg, base.corpus, base.retriever, provider=base.provider)
        return local.g

    def run(job):
        sec, top, seed = job
        key = f"{sec}|{top}|{seed}"
        t0 = time.time()
        try:
            fam = resolver.family_for_couple(sec, top)
            if a.arm == "strong_prompt":
                from src.llm.strong_prompt import generate_strong
                rec = generate_strong(gen(), sec, top, fam, resolver.scope(sec, top), seed, a.lang)
            else:
                rec = gen().generate_one(fam, f"{a.arm}-{seed}-{abs(hash(key)) % 10**8}", seed=seed * 1009,
                                         sibling_statements=[], avoid_texts=[], section=sec, topic=top,
                                         scope=resolver.scope(sec, top))
            row = {"key": key, "arm": a.arm, "section": sec, "topic": top, "seed": seed, "family": fam,
                   "status": rec.get("status"), "tier": rec.get("tier"), "seconds": round(time.time() - t0, 1),
                   "record": _slim(rec)}
        except Exception as e:
            row = {"key": key, "arm": a.arm, "section": sec, "topic": top, "seed": seed, "status": "ERROR",
                   "error": repr(e)[:400], "traceback": traceback.format_exc()[-2000:], "seconds": round(time.time() - t0, 1)}
            rec = {}
        with lock:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            if bank is not None and rec.get("status") == "ACCEPTED":
                bank.add(dict(rec, section=sec, topic=top), model=cfg.model_id, lang=a.lang)
        return row

    n_ok = 0
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for i, fut in enumerate(as_completed([ex.submit(run, j) for j in todo]), 1):
            r = fut.result()
            n_ok += r["status"] == "ACCEPTED"
            print(f"[{i}/{len(todo)}] {r['key'][:70]} -> {r['status']} {r.get('tier') or ''} ({r['seconds']}s)", flush=True)
    print(f"finished: {n_ok}/{len(todo)} accepted this run -> {out}")


def _slim(rec: dict) -> dict:
    keep = ("exercise_id", "family", "status", "tier", "exercise_statement", "questions", "ground_truth", "attempts_log",
            "generation_attempts", "claims_catalogue", "figures", "graph_reading", "variation_table", "sign_table",
            "audit", "verification_detail", "solution")
    out = {k: rec.get(k) for k in keep if k in rec}
    sk = rec.get("mathematical_skeleton") or {}
    out["skeleton"] = {k: sk.get(k) for k in ("instruction", "questions", "final_answer", "checks", "params", "family",
                                             "mathematical_contract", "topic", "section")}
    return out


if __name__ == "__main__":
    main()
