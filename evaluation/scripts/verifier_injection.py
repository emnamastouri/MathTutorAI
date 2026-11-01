"""Verifier reliability by controlled error injection + gate-level ablation (CPU, no LLM).

Question: does the verification stack accept an exercise whose mathematics or statement has been
corrupted (false accept), and does it reject a clean one (false reject)?  Which gates are necessary?

Design
  * N verified skeletons = every constructive family x --seeds seeds (the app's real generators).
  * Statement stand-in = the skeleton's own instruction (no LLM involved: this isolates the verifier).
  * Conditions (ground truth is known by construction):
      clean              unchanged                                       expect ACCEPT
      wrong_claim        a machine-check's claimed value is shifted +1   expect REJECT (symbolic/numeric)
      subtle_claim       claimed value scaled by 1.001                   expect REJECT (tolerance test)
      changed_object     digits of the defining expression altered       expect REJECT (consistency)
      leaked_answer      final answer appended to the statement          expect REJECT (no_leakage)
      dropped_questions  intro + question 1 only (list shortened too)    expect REJECT (solvable)
      corpus_copy        statement replaced by a real Bac exercise       expect REJECT (novelty)
  * Metrics: detection rate with Wilson 95% CI (= 1 - false-accept rate on that error type);
    false-reject rate on clean items.
  * Ablation: every hard gate removed in turn, plus "no symbolic+numeric" (the '-verifier' ablation).
Also re-runs the 40-case labelled SymPy handler suite of core/sympy_engine.py.

Outputs: results/cpu/verifier/{injection.csv,ablation.csv,handler_suite.csv,summary.json}
"""
import os
import argparse
import copy
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT.parent
sys.path[:0] = [str(ROOT), str(APP), str(APP / "core")]

import pandas as pd  # noqa: E402
from mathgrade import wilson  # noqa: E402
from src.generators.registry import list_families  # noqa: E402
from src.generators.skeleton import generate_skeleton  # noqa: E402
from src.rag.corpus import load_and_clean  # noqa: E402
from src.utils.cache import FileCache  # noqa: E402
from src.utils.config import HybridConfig, ensure_core_on_path  # noqa: E402
from src.verification.post_llm import HARD_GATES, verify_final  # noqa: E402

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results")) / "verifier"
# length / bac_structure score the LLM-formulated statement (>=6 questions, >=130 words); the bare
# skeleton text can never satisfy them, so they are excluded from the injection study and their
# skeleton pass-rate is reported separately.
STYLE_GATES = {"length", "bac_structure"}


def _checks_ref(sk):
    c = sk.get("mathematical_contract", {}).get("checks")
    return c if c else sk.get("checks", [])


def corrupt_claim(sk, factor=None):
    """Deep-copied skeleton whose first corruptible check claims a wrong value."""
    sk = copy.deepcopy(sk)
    for chk in _checks_ref(sk):
        for key in ("claimed", "equals", "value"):
            if chk.get(key):
                chk[key] = f"({chk[key]})*{factor}" if factor else f"({chk[key]})+1"
                return sk
        for key in ("claimed_solutions", "claimed_roots"):
            if chk.get(key):
                chk[key][0] = f"({chk[key][0]})*{factor}" if factor else f"({chk[key][0]})+1"
                return sk
    return None


def change_object(sk, stmt):
    anchors = [a for a in sk.get("mathematical_contract", {}).get("must_contain", []) if a and re.search(r"\d", a)]
    if not anchors:
        return None
    a = anchors[0]
    new = re.sub(r"\d", lambda m: str((int(m.group()) + 3) % 10), a, count=1)
    return stmt.replace(a, new, 1) if a in stmt and new != a else None


def accepted_without(verdict, drop):
    return not [g for g in verdict["gates"].values()
                if g["name"] in HARD_GATES and g["name"] not in drop and not g["ok"]]


def handler_suite():
    from eval_symbolic_verifier import CASES   # evaluation/eval_symbolic_verifier.py
    from sympy_engine import SymPyVerifier
    v, rows = SymPyVerifier(), []
    for spec, exp, note in CASES:
        r = v.check(spec)
        rows.append({"type": spec["type"], "note": note, "expected_ok": exp, "got_ok": bool(r.get("ok")),
                     "error": bool(r.get("error") or r.get("skipped"))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--reuse", action="store_true", help="re-analyse results/cpu/verifier/injection.csv without regenerating")
    ap.add_argument("--baseline", action="store_true", help="baseline gates and stand-ins")
    a = ap.parse_args()
    if a.baseline:
        os.environ["MTAI_BASELINE"] = "1"
    from src.verification.data_blocks import insert_block
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = HybridConfig(project_root=str(APP), outputs_dir=str(OUT / "_tmp"), cache_dir=str(OUT / "_tmp" / "cache"))
    ensure_core_on_path(cfg)
    corpus = load_and_clean(cfg, FileCache(cfg.cache_dir, "verifier"))
    corpus_instr = corpus.instructions
    rng_pick = random.Random(42)

    rows, t0, skipped = [], time.time(), []
    for fam in ([] if a.reuse else list_families()):
        for s in range(a.seeds):
            sk = generate_skeleton(fam, corpus_instr, seed=1000 * s + 7)
            if sk.get("status") != "VERIFIED":
                skipped.append((fam, s, sk.get("status")))
                continue
            stmt, qs = sk["instruction"], sk["questions"]
            if not a.baseline:                       # the skeleton comes with its deterministic data block
                stmt = insert_block(stmt, sk)
            prof = cfg.length_profile_for(fam)
            conds = {"clean": (sk, stmt, [])}
            w = corrupt_claim(sk)
            if w:
                conds["wrong_claim"] = (w, stmt, [])
                conds["subtle_claim"] = (corrupt_claim(sk, 1.001), stmt, [])
            co = change_object(sk, stmt)
            if co:
                conds["changed_object"] = (sk, co, [])
            conds["leaked_answer"] = (sk, stmt + "\n" + re.sub(r"\\\(|\\\)", "", sk["final_answer"]), [])
            lines = stmt.split("\n")
            first_q = next((i for i, l in enumerate(lines) if re.match(r"^\s*1\s*[/).]", l)), None)
            if first_q is not None:   # intro + question 1; the pipeline passes the formulated
                conds["dropped_questions"] = (sk, "\n".join(lines[:first_q + 1]), [], qs[:1])  # statement's own list
            conds["corpus_copy"] = (sk, rng_pick.choice(corpus_instr), [])
            for name, cond in conds.items():
                skel, st, sib = cond[:3]
                q_used = cond[3] if len(cond) > 3 else qs
                v = verify_final(st, q_used, skel, corpus_instr, sib, prof, rng=random.Random(0))
                rec = {"family": fam, "seed": s, "condition": name, "accepted": v["accepted"]}
                for g in v["gates"].values():
                    rec[f"gate_{g['name']}"] = g["ok"]
                rows.append(rec)
    df = pd.read_csv(OUT / "injection.csv") if a.reuse else pd.DataFrame(rows)
    if not a.reuse:
        df.to_csv(OUT / "injection.csv", index=False)

    def stats(sub, accepted_col):
        n = len(sub)
        k = int((~sub[accepted_col]).sum())          # rejected
        lo, hi = wilson(k, n)
        return n, k, lo, hi

    clean_df = df[df.condition == "clean"]
    style_pass = {g: round(float(clean_df[f"gate_{g}"].mean()), 3) for g in sorted(STYLE_GATES)}
    cw_fail = sorted(clean_df[~clean_df["gate_closed_world"]]["family"].unique().tolist())
    summ = {"style_gate_pass_on_bare_skeleton": style_pass, "closed_world_fails_on_clean_families": cw_fail, "n_skeletons": int(df[df.condition == "clean"].shape[0]), "skipped": skipped,
            "seconds": round(time.time() - t0, 1), "conditions": {}}
    gate_cols = [c for c in df.columns if c.startswith("gate_")]
    hard = [g for g in HARD_GATES if f"gate_{g}" in gate_cols and g not in STYLE_GATES]
    ablations = {"full_stack": set()}
    ablations.update({f"minus_{g}": {g} for g in sorted(hard)})
    ablations["minus_symbolic_and_numeric"] = {"symbolic", "numeric"}
    abl_rows = []
    for aname, drop in ablations.items():
        def acc(r):
            return all(r[f"gate_{g}"] for g in hard if g not in drop)
        df[f"acc_{aname}"] = df.apply(acc, axis=1)
        for cond, sub in df.groupby("condition"):
            n, k, lo, hi = stats(sub, f"acc_{aname}")
            abl_rows.append({"ablation": aname, "condition": cond, "n": n, "rejected": k,
                             "reject_rate": round(k / n, 4), "wilson_lo": round(lo, 4), "wilson_hi": round(hi, 4)})
    abl = pd.DataFrame(abl_rows)
    abl.to_csv(OUT / "ablation.csv", index=False)
    full = abl[abl.ablation == "full_stack"].set_index("condition")
    for cond, r in full.iterrows():
        summ["conditions"][cond] = {"n": int(r.n), "rejected": int(r.rejected), "reject_rate": r.reject_rate,
                                    "wilson95": [r.wilson_lo, r.wilson_hi]}
    if "clean" in summ["conditions"]:
        c = summ["conditions"]["clean"]
        summ["false_reject_rate_clean"] = c["reject_rate"]
    hs = handler_suite()
    hs.to_csv(OUT / "handler_suite.csv", index=False)
    neg, pos = hs[~hs.expected_ok], hs[hs.expected_ok]
    summ["handler_suite"] = {"n": len(hs), "false_accepts": int(neg.got_ok.sum()),
                             "false_rejects": int((~pos.got_ok).sum()), "errors": int(hs.error.sum())}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")

    piv = abl.pivot(index="ablation", columns="condition", values="reject_rate")
    pd.set_option("display.width", 250)
    print(json.dumps({k: summ[k] for k in ("n_skeletons", "skipped", "seconds", "handler_suite")}, indent=1, default=str))
    print(piv.to_string())


if __name__ == "__main__":
    main()
