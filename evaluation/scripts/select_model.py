"""Select the model + adaptation method from the existing experiments.

Nothing is decided in advance: all six (model x method) cells that were already
run are analysed with the SAME rule, declared here BEFORE looking at the output:

  1. Slot-level scoring.  Each cell was asked for 2 exercises x 94 official
     (section, topic) couples = 188 slots.  A slot with no parsable output
     scores 0, so format failures are penalised instead of silently dropped.
  2. Feasibility gate: >= 95 % of the 94 couples must receive >= 1 output.
  3. Primary criterion: yield-adjusted quality = mean over slots of
     quality_score * [output exists]  (quality_score = the heuristic composite
     recorded in the original run: validity, leakage, LaTeX, novelty, ...).
  4. A cell is "best" if its paired (cluster-bootstrap over couples, B=10000,
     seed=42) difference to every other feasible cell has a 95 % CI lower
     bound > 0.  If the top cells are statistically tied, the tie is broken by
     lower adaptation cost (training minutes, then generation minutes).

Caveat carried into the README: these metrics are format / novelty / leak
heuristics.  They do NOT measure mathematical correctness of the generated
statements and do NOT measure solving accuracy (that is what 02_* adds).

Output: results/cpu/model_selection/{cells.csv,paired_diffs.csv,decision.json,table.md}
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "adaptation_raw"
OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results")) / "model_selection"
MODELS = {"qwen2.5-14b": "Qwen2.5-14B-Instruct",
          "deepseek-r1-distill-qwen-14b": "DeepSeek-R1-Distill-Qwen-14B",
          "phi4-reasoning_plus": "Phi-4-reasoning-plus"}
N_PAIRS, SLOTS_PER_PAIR, B, SEED = 94, 2, 10_000, 42
FEASIBLE_COVERAGE = 0.95
EFF_NAME = {"Memento": "Memento", "Fine-tuning": "Fine-tuning LoRA/QLoRA"}


def load_cells():
    cells, rows = {}, []
    for key, label in MODELS.items():
        df = pd.read_csv(RAW / key / "memento" / "advanced_generated_records_evaluation.csv")
        eff = pd.read_csv(RAW / key / "memento" / "efficiency_comparison_template.csv").set_index("method")
        for m in ("Memento", "Fine-tuning"):
            d = df[df["method"] == m].copy()
            d["pair"] = d["section"] + " || " + d["topic"]
            cells[(label, m)] = d
            rows.append({"model": label, "method": m,
                         "train_min": float(eff.loc[EFF_NAME[m], "training_time_minutes"]),
                         "gen_min": float(eff.loc[EFF_NAME[m], "generation_time_minutes"])})
    return cells, pd.DataFrame(rows).set_index(["model", "method"])


def pair_vector(d, pairs, col):
    """Per-couple mean over the 2 requested slots (missing slots count 0)."""
    s = d.groupby("pair")[col].sum().reindex(pairs).fillna(0.0)
    return (s / SLOTS_PER_PAIR).to_numpy()


def boot_ci(v, idx):
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells, cost = load_cells()
    pairs = sorted(set().union(*[set(d["pair"]) for d in cells.values()]))
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(pairs), size=(B, len(pairs)))

    vec, recs = {}, []
    for (model, method), d in cells.items():
        d = d.copy()
        d["valid_slot"] = d["basic_valid"].astype(float)
        v_q = pair_vector(d, pairs, "quality_score")
        v_valid = pair_vector(d, pairs, "valid_slot")
        vec[(model, method)] = v_q
        cov = d["pair"].nunique() / N_PAIRS
        lo, hi = boot_ci(v_q, idx)
        vlo, vhi = boot_ci(v_valid, idx)
        recs.append({
            "model": model, "method": method, "n_outputs": len(d), "n_slots": N_PAIRS * SLOTS_PER_PAIR,
            "coverage": round(cov, 3), "feasible": cov >= FEASIBLE_COVERAGE,
            "yield_adj_quality": round(float(v_q.mean()), 4), "q_ci95": f"[{lo:.3f}, {hi:.3f}]",
            "valid_rate_slot": round(float(v_valid.mean()), 4), "valid_ci95": f"[{vlo:.3f}, {vhi:.3f}]",
            "quality_cond": round(float(d["quality_score"].mean()), 4),
            "novelty": round(float(d["novelty_score"].mean()), 3),
            "latex_corruption": round(float(d["latex_corruption"].astype(float).mean()), 3),
            "duplicate_rate": round(float(d["possible_duplicate"].astype(float).mean()), 3),
            "leak_rate": round(float(d["solution_leakage"].astype(float).mean()), 3),
            "topic_align_nearest": round(float(d["topic_alignment_by_nearest_case"].astype(float).mean()), 3),
            "train_min": cost.loc[(model, method), "train_min"],
            "gen_min": cost.loc[(model, method), "gen_min"],
            "gen_sec_per_output": round(cost.loc[(model, method), "gen_min"] * 60 / max(len(d), 1), 1),
        })
    cells_df = pd.DataFrame(recs)
    cells_df.to_csv(OUT / "cells.csv", index=False)

    feas = cells_df[cells_df["feasible"]].sort_values("yield_adj_quality", ascending=False)
    top = (feas.iloc[0]["model"], feas.iloc[0]["method"])
    diffs = []
    for _, r in feas.iterrows():
        k = (r["model"], r["method"])
        if k == top:
            continue
        diff = vec[top] - vec[k]
        lo, hi = boot_ci(diff, idx)
        diffs.append({"top": f"{top[0]} / {top[1]}", "vs": f"{k[0]} / {k[1]}",
                      "mean_diff": round(float(diff.mean()), 4), "ci95_lo": round(lo, 4),
                      "ci95_hi": round(hi, 4), "top_significantly_better": lo > 0})
    dd = pd.DataFrame(diffs)
    dd.to_csv(OUT / "paired_diffs.csv", index=False)

    tied = dd[~dd["top_significantly_better"]]
    contenders = [top] + [tuple(s.split(" / ")) for s in tied["vs"]]
    if len(tied):  # tie -> lower adaptation cost wins
        c = cells_df.set_index(["model", "method"]).loc[contenders]
        chosen = c.sort_values(["train_min", "gen_min"]).index[0]
        rule = "statistical tie among top cells -> lowest adaptation cost"
    else:
        chosen, rule = top, "top cell significantly better than all feasible cells"
    decision = {"selected_model": chosen[0], "selected_method": chosen[1], "rule_applied": rule,
                "top_by_point_estimate": f"{top[0]} / {top[1]}",
                "tied_with_top": [f"{m} / {x}" for m, x in contenders[1:]],
                "bootstrap": {"B": B, "seed": SEED},
                "infeasible_cells": cells_df[~cells_df["feasible"]][["model", "method", "coverage"]].to_dict("records"),
                "not_measured": ["mathematical correctness of generated statements",
                                 "solving accuracy (GSM8K / MATH-500 / AIME)",
                                 "reasoning models were run with thinking disabled (budget 0)"]}
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")

    show = cells_df[["model", "method", "coverage", "valid_rate_slot", "yield_adj_quality", "q_ci95",
                     "novelty", "latex_corruption", "duplicate_rate", "topic_align_nearest",
                     "train_min", "gen_sec_per_output"]]
    (OUT / "table.md").write_text(show.to_markdown(index=False) + "\n\nPaired differences (top vs others)\n\n"
                                  + dd.to_markdown(index=False) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(show.to_string(index=False)); print(); print(dd.to_string(index=False)); print()
    print(json.dumps({k: decision[k] for k in ("selected_model", "selected_method", "rule_applied",
                                               "tied_with_top")}, indent=2))


if __name__ == "__main__":
    main()
