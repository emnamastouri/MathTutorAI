"""Verifier injection with the baseline and the current gates, per split (dev = seeds 0-1, test = seeds 2-3) and, for the
no-leakage gate, per answer type.  Runs verifier_injection.py twice into <out>/baseline and <out>/system.
Output: <MTAI_OUT_ROOT or results/cpu>/gate_fix/{summary.json, by_answer_type.csv}
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MTAI_OFFLINE", "1")
for p in (ROOT, ROOT / "app", ROOT / "core", ROOT / "evaluation"):
    sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

from mtai.mathgrade import wilson  # noqa: E402

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "gate_fix"
SPLIT = {0: "dev", 1: "dev", 2: "test", 3: "test"}


def rate(k, n):
    lo, hi = wilson(k, n) if n else (0.0, 1.0)
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def answer_type(final: str) -> str:
    from src.verification.post_llm import _answer_parts, _flat, _tok_value, _VAL_TOKEN
    kinds = set()
    for part in _answer_parts(final):
        r = _flat(part.split("=")[-1]).strip("()")
        v = _tok_value(r) if _VAL_TOKEN.fullmatch(r or "x") else None
        kinds.add("symbolic" if v is None else ("small_integer" if v.denominator == 1 and abs(v) <= 9 else "numeric"))
    return "mixed" if len(kinds) > 1 else (kinds.pop() if kinds else "none")


def run(mode):
    out = OUT / mode
    env = {**os.environ, "MTAI_OUT_ROOT": str(out)}
    env.pop("MTAI_BASELINE", None)
    cmd = [sys.executable, "-X", "utf8", str(ROOT / "evaluation/scripts/verifier_injection.py"), "--seeds", "4"]
    if mode == "baseline":
        cmd.append("--baseline")
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    (OUT / f"{mode}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise SystemExit(f"{mode} failed, see {OUT / (mode + '.log')}")
    return pd.read_csv(out / "verifier" / "injection.csv")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dfs = {m: run(m) for m in ("baseline", "system")}
    from hybrid_bridge import build_system
    from src.generators.skeleton import generate_skeleton
    ci = build_system(verbose=False)["corpus"].instructions
    types = {}
    for fam in dfs["system"].family.unique():
        for s in range(4):
            sk = generate_skeleton(fam, ci, seed=1000 * s + 7)
            types[(fam, s)] = answer_type(sk.get("final_answer", ""))
    summary, rows = {}, []
    from src.verification.post_llm import HARD_GATES
    hard = [g for g in sorted(HARD_GATES - {"length", "bac_structure"})]   # as verifier_injection: style gates excluded
    for mode, df in dfs.items():
        df = df.assign(split=df.seed.map(SPLIT), atype=[types.get((f, s), "?") for f, s in zip(df.family, df.seed)])
        df["accepted"] = df.apply(lambda r: all(r[f"gate_{g}"] for g in hard if f"gate_{g}" in df.columns), axis=1)
        for split in ("dev", "test", "all"):
            d = df if split == "all" else df[df.split == split]
            summary.setdefault(split, {})[mode] = {c: rate((~x.accepted).sum(), len(x)) for c, x in d.groupby("condition")}
            lk = d[d.condition == "leaked_answer"]
            for at, x in lk.groupby("atype"):
                rows.append({"mode": mode, "split": split, "answer_type": at, "n": len(x),
                             "leak_detected": int((~x.gate_no_leakage).sum())})
            cl = d[d.condition == "clean"]
            summary[split][mode]["clean_closed_world_rejections"] = rate(int((~cl.gate_closed_world).sum()), len(cl))
    pd.DataFrame(rows).to_csv(OUT / "by_answer_type.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for split in ("dev", "test"):
        print("==", split)
        for c in summary[split]["system"]:
            a, b = summary[split]["baseline"][c], summary[split]["system"][c]
            print(f"   {c:<34} baseline {a['k']}/{a['n']}   system {b['k']}/{b['n']}")
    print(pd.DataFrame(rows).query("split != 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
