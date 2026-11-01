"""SIMULATION: next-exercise policy vs random and fixed-order baselines on simulated learners (no real students).

Simulated learner (ground truth hidden from the policies): each skill of the section is mastered or not; practising a skill
whose prerequisites are mastered teaches it with probability 0.30 (0.05 otherwise); answers follow slip 0.10 / guess 0.20.
Policies: ``bkt`` (mtai.learner_model.recommend on a BKT estimate updated from the simulated answers), ``random`` (uniform
skill), ``fixed`` (programme order, 4 exercises per skill then the next, cycling).  Paired: the same learners and random
streams for every policy.  Metric: number of truly mastered skills after T exercises (T = 20, 40, 60).
Output: <MTAI_OUT_ROOT or results/cpu>/learner_sim/summary.json
"""
import json
import os
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mtai.learner_model import LearnerModel, prerequisites  # noqa: E402

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "learner_sim"
N_LEARNERS, HORIZONS, SEED = 500, (20, 40, 60), 2026
LEARN_OK, LEARN_BLOCKED, SLIP, GUESS = 0.30, 0.05, 0.10, 0.20


def skills_of(section: str):
    meta = json.loads((ROOT / "data/alignment_metadata_existing_couples_clean.json").read_text(encoding="utf-8"))
    return [m["topic"] for m in meta if m["section"] == section]


def simulate(policy: str, skills, learner_seed: int, T: int, world: str = "shared_graph"):
    rng = random.Random(learner_seed)                  # same learner and outcome stream for every policy
    known = {k: rng.random() < 0.15 for k in skills}
    prereq = {k: (prerequisites(k, skills) if world == "shared_graph" else []) for k in skills}
    est = LearnerModel()
    pick_rng = random.Random(learner_seed + 1)
    curve, fixed_i = [], 0
    for t in range(T):
        if policy == "random":
            k = pick_rng.choice(skills)
        elif policy == "fixed":
            k = skills[(fixed_i // 4) % len(skills)]
            fixed_i += 1
        else:
            k = est.recommend("s", skills) or pick_rng.choice(skills)
        u1, u2 = rng.random(), rng.random()
        correct = (u1 > SLIP) if known[k] else (u1 < GUESS)
        if not known[k]:
            p = LEARN_OK if all(known[q] for q in prereq[k]) else LEARN_BLOCKED
            known[k] = u2 < p
        est.update("s", k, correct)
        curve.append(sum(known.values()))
    return curve


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"label": "SIMULATION (simulated learners; not evidence about real students)", "n_learners": N_LEARNERS,
               "worlds": {"shared_graph": "learners follow the same prerequisite graph the policy uses (best case)",
                          "no_graph": "learners have no prerequisites (the policy's gating can only cost)"},
               "params": {"learn_if_prereqs": LEARN_OK, "learn_otherwise": LEARN_BLOCKED, "slip": SLIP, "guess": GUESS,
                          "initially_known": 0.15}, "sections": {}}
    for world, section in [(w, s) for w in ("shared_graph", "no_graph")
                           for s in ("mathematiques", "economie-et-gestion", "sciences-experimentales")]:
        skills = skills_of(section)
        res = {p: [simulate(p, skills, SEED + i, max(HORIZONS), world) for i in range(N_LEARNERS)]
               for p in ("bkt", "random", "fixed")}
        sec = {"n_skills": len(skills), "world": world}
        for T in HORIZONS:
            row = {}
            for p, curves in res.items():
                v = [c[T - 1] for c in curves]
                row[p] = {"mean_mastered": round(statistics.mean(v), 2), "sd": round(statistics.stdev(v), 2)}
            for base in ("random", "fixed"):
                d = [a[T - 1] - b[T - 1] for a, b in zip(res["bkt"], res[base])]
                m, s = statistics.mean(d), statistics.stdev(d)
                row[f"bkt_minus_{base}"] = {"mean": round(m, 2), "ci95": [round(m - 1.96 * s / N_LEARNERS ** 0.5, 2),
                                                                          round(m + 1.96 * s / N_LEARNERS ** 0.5, 2)],
                                            "bkt_better_learners": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)}
            sec[f"T{T}"] = row
        summary["sections"][f"{world}:{section}"] = sec
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for s, v in summary["sections"].items():
        print(s, v["n_skills"], {T: {p: v[T][p]["mean_mastered"] for p in ("bkt", "random", "fixed")} | {
            "d_random": v[T]["bkt_minus_random"]["ci95"], "d_fixed": v[T]["bkt_minus_fixed"]["ci95"]} for T in ("T20", "T40", "T60")})


if __name__ == "__main__":
    main()
