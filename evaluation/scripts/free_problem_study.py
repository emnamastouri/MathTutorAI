"""Free-problem certification study (GPU: needs the real model behind MTAI_PROVIDER=api; offline = wiring dry run).

For each problem: the self-consistency vote (mtai.solver, k=3), then both certification rules on the same vote:
  vote_rule   AGREED when agreement >= 2/3,
  sympy_rule  CERTIFIED only when SymPy confirms the majority answer (mtai.free_certify).
Problem sets: evaluation/data/free_problems.jsonl (``--split``; gold from construction) and the first ``--gsm8k`` items of the
GSM8K test split (word problems; loaded from the Hugging Face hub, skipped with a note if unavailable).
One JSON line per problem, resumable.  ``--report <jsonl>...`` writes the summary: per set and rule, how many references were
certified and how many of those were wrong (Wilson 95 %), and for the SymPy rule the votes SymPy rejected (wrong vote caught vs correct
vote not confirmed).  Certified-but-graded-wrong rows are listed in full for manual inspection.
"""
import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "app", ROOT / "core"):
    sys.path.insert(0, str(p))


_NUMTOK = r"-?\s*(?:\\frac\{-?\d+\}\{\d+\}|\d+(?:[.,]\d+)?|\\infty|∞)"


def _interval(s):
    """(lo, hi, lo_open, hi_open) from ']-6; 6[', '(-6, 6)', '[a, b)', '-6 < x < 6' (None if not an interval)."""
    from mtai.free_certify import _bound
    t = re.sub(r"\\left|\\right|\\\(|\\\)|\$|x\s*\\in|\\in", " ", str(s or "")).strip()
    m = re.fullmatch(rf"([\]\[(])\s*({_NUMTOK})\s*[;,]\s*({_NUMTOK})\s*([\]\[)])", t)
    if m:
        lo, hi = _bound(m.group(2).replace(" ", "")), _bound(m.group(3).replace(" ", ""))
        return lo, hi, m.group(1) in "](", m.group(4) in "[)"
    m = re.fullmatch(rf"({_NUMTOK})\s*(<|\\leq?|≤|<=)\s*x\s*(<|\\leq?|≤|<=)\s*({_NUMTOK})", t)
    if m:
        return _bound(m.group(1).replace(" ", "")), _bound(m.group(4).replace(" ", "")), m.group(2) == "<", m.group(3) == "<"
    return None


def _correct(pred, gold, kind):
    """Vote answer vs constructed gold: mathgrade, then by kind (sets, SymPy equivalence, intervals, tuples)."""
    from mtai.free_certify import _answer_values, _num_equal, _parse
    from mtai.mathgrade import grade
    from mtai.steps import same
    if pred is None:
        return False
    if grade(pred, gold)[0]:
        return True
    rhs = re.sub(r"\\(?:text|mathrm)\{[^{}]*\}", " ", str(pred)).split("=")[-1].strip()
    if kind == "derivative":
        a, b = _parse(rhs), _parse(gold)
        return a is not None and b is not None and bool(same(a, b))
    if kind in ("integral", "limit", "value"):
        a, b = _parse(rhs.replace("\\infty", "oo")), _parse(gold.replace("\\infty", "oo"))
        return a is not None and b is not None and not a.free_symbols and _num_equal(a, b)
    if kind == "inequality":
        a, b = _interval(pred), _interval(gold)
        return a is not None and b is not None and a[2:] == b[2:] and _num_equal(a[0], b[0]) and _num_equal(a[1], b[1])
    if kind == "system":
        a = [v for v in re.findall(r"-?\d+(?:[.,]\d+)?", str(pred))]
        b = [v for v in re.findall(r"-?\d+(?:[.,]\d+)?", str(gold))]
        return len(a) == 2 and [float(x.replace(",", ".")) for x in a] == [float(x) for x in b]
    if kind and kind.startswith("equation"):                      # set answers written as "x = a ou x = b"
        p, g = _answer_values(pred), _answer_values(gold)
        if p is not None and g is not None and len(p) == len(g):
            left = list(g)
            for v in p:
                hit = next((i for i, w in enumerate(left) if _num_equal(v, w)), None)
                if hit is None:
                    return False
                left.pop(hit)
            return True
    return False


def load_problems(split, n_gsm):
    rows = [json.loads(l) for l in (ROOT / "evaluation" / "data" / "free_problems.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l)["split"] == split]
    probs = [dict(r, set="symbolic") for r in rows]
    note = ""
    if n_gsm:
        try:
            try:
                from datasets import load_dataset
                ds = load_dataset("openai/gsm8k", "main", split="test")
                items = [(ds[i]["question"], ds[i]["answer"]) for i in range(n_gsm)]
            except ImportError:                                      # no `datasets`: read the parquet file directly
                import pandas as pd
                from huggingface_hub import hf_hub_download
                df = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
                items = list(zip(df["question"][:n_gsm], df["answer"][:n_gsm]))
            for i, (q, ans) in enumerate(items):
                probs.append({"id": f"gsm8k-{i}", "set": "gsm8k", "kind": "word_problem", "lang": "en", "problem": q,
                              "gold": ans.split("####")[-1].strip().replace(",", "")})
        except Exception as e:
            note = f"GSM8K not loaded: {e!r}"[:300]
    return probs, note


def run(a):
    from hybrid_bridge import build_system
    from mtai.free_certify import certify
    from mtai.solver import solve_reference
    provider = build_system(verbose=False)["provider"]
    probs, note = load_problems(a.split, a.gsm8k)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()} if out.exists() else set()
    todo = [p for p in probs if p["id"] not in done]
    print(f"problems={len(probs)} todo={len(todo)} provider={provider.name} {note}", flush=True)
    lock = threading.Lock()

    def one(p):
        t0 = time.time()
        try:
            sol = solve_reference(provider, p["problem"], lang=p.get("lang", "en"), k=a.k)
            cert = certify(p["problem"], sol["answer"])
            row = {**p, "answer": sol["answer"], "agreement": sol["agreement"],
                   "samples": [s["answer"] for s in sol["samples"]], "correct": _correct(sol["answer"], p["gold"], p["kind"]),
                   "vote_rule": "AGREED" if (sol["agreement"] or 0) >= 2 / 3 else "UNCERTIFIED",
                   "sympy_rule": "CERTIFIED" if cert["confirmed"] else "UNCERTIFIED", "certification": cert,
                   "seconds": round(time.time() - t0, 1)}
        except Exception as e:
            row = {**p, "status": "ERROR", "error": repr(e)[:300]}
        with lock:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return row

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for i, fut in enumerate(as_completed([ex.submit(one, p) for p in todo]), 1):
            r = fut.result()
            if i % 20 == 0 or r.get("status") == "ERROR":
                print(f"[{i}/{len(todo)}] {r['id']} {r.get('status', '')} {r.get('error', '')}", flush=True)
    if note:
        (out.parent / "free_problem_note.txt").write_text(note, encoding="utf-8")


def report(files, out_dir):
    from mtai.mathgrade import wilson

    def rate(k, n):
        lo, hi = wilson(k, n) if n else (0.0, 1.0)
        return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}

    rows = [json.loads(l) for f in files for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in rows if r.get("status") != "ERROR"]
    summ = {"errors": len(rows) - len(ok)}
    for st in sorted({r["set"] for r in ok}):
        rs = [r for r in ok if r["set"] == st]
        vote_c = [r for r in rs if r["vote_rule"] == "AGREED"]
        sympy_c = [r for r in rs if r["sympy_rule"] == "CERTIFIED"]
        rejected = [r for r in rs if r["certification"]["reason"] == "sympy_disagrees"]
        summ[st] = {
            "problems": len(rs), "vote_correct": rate(sum(r["correct"] for r in rs), len(rs)),
            "vote_rule": {"certified": rate(len(vote_c), len(rs)),
                       "wrong_among_certified": rate(sum(not r["correct"] for r in vote_c), len(vote_c))},
            "sympy_rule": {"certified": rate(len(sympy_c), len(rs)),
                   "wrong_among_certified": rate(sum(not r["correct"] for r in sympy_c), len(sympy_c)),
                   "no_symbolic_form": sum(r["certification"]["reason"] == "no_symbolic_form" for r in rs),
                   "sympy_rejected_vote": {"vote_wrong (caught)": sum(not r["correct"] for r in rejected),
                                           "vote_correct (not confirmed)": sum(r["correct"] for r in rejected)}},
            "by_kind": {k: {"n": sum(r["kind"] == k for r in rs),
                            "sympy_rule_certified": sum(r["kind"] == k and r["sympy_rule"] == "CERTIFIED" for r in rs),
                            "vote_correct": sum(r["kind"] == k and r["correct"] for r in rs)}
                        for k in sorted({r["kind"] for r in rs})},
            "inspect_certified_but_graded_wrong": [{k: r[k] for k in ("id", "problem", "gold", "answer", "certification")}
                                                   for r in sympy_c if not r["correct"]]}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for st, v in summ.items():
        if isinstance(v, dict):
            print(st, "vote rule wrong-certified", v["vote_rule"]["wrong_among_certified"], "| SymPy rule wrong-certified",
                  v["sympy_rule"]["wrong_among_certified"], "| SymPy rule coverage", v["sympy_rule"]["certified"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--gsm8k", type=int, default=0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", nargs="*", default=None)
    ap.add_argument("--report-out", default=None)
    a = ap.parse_args(argv)
    if a.report:
        report(a.report, a.report_out or Path(a.report[0]).parent / "free_problem_report")
        return
    a.out = a.out or str(ROOT / "results" / "free_problem" / f"{a.split}.jsonl")
    run(a)


if __name__ == "__main__":
    main()
