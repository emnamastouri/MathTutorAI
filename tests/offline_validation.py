"""DEV-ONLY offline validation of the a–e review fixes (no GPU).

Runs the whole integrated system on CPU with the skeleton-aware fake provider
and checks the five improvements end to end:

  (a) honest metrics: acceptance_rate + verified-kernel coverage are reported.
  (b) sign/consistency gate: a false 'f(x) > 0 on [-1,1]' claim is REJECTED,
      while a true claim and a 'solve f(x)>0' task are NOT flagged.
  (c) leak guard: numeric AND symbolic answers are scrubbed; the self-test is
      honest (re-scans the delivered hint for any residual answer).
  (d) pillar cohorts: persistence + coordination are measured over many
      students, and Telling@N over many dialogues.
  (e) an executed JSON report is written to evaluation/offline_validation_report.json.

The shipped notebook runs the same code paths with the real local Qwen model.
"""
import json
import os
os.environ.setdefault("MTAI_BASELINE", "1")   # regression test of the free-formulation path
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
for p in (str(PKG), str(PKG / "core"), str(PKG / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.utils.config import HybridConfig, ensure_core_on_path, seed_everything
from src.rag.corpus import load_and_clean
from src.rag.retriever import BacExampleRetriever
from src.utils.cache import FileCache
from src.pipeline import HybridBacGenerator
from src.verification.post_llm import gate_closed_world
from src.evaluation.hybrid_metrics import compute_metrics
from src.evaluation.pillar_eval import (
    leak_guard_selftest, evaluate_persistent_memory_cohort,
    evaluate_coordination_cohort, evaluate_socratic_tutor_multi,
    evaluate_step_verification, pillar_coverage_table, render_coverage_table)
from src.memory.learner_memory import LearnerMemory
from src.tutor.socratic_tutor import SocraticTutor, scrub_leak, answer_leak_present
from src.coordination.coordinator import TutoringCoordinator

# reuse the fake provider defined by the smoke test
from tests.offline_smoke import FakeLocalProvider


def _check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return bool(cond)


def main():
    cfg = HybridConfig(project_root=str(PKG), seed=42, llm_provider="local",
                       rag_backend="tfidf")
    import shutil
    shutil.rmtree(cfg.cache_dir, ignore_errors=True)
    ensure_core_on_path(cfg); seed_everything(cfg.seed)
    corpus = load_and_clean(cfg, cache=FileCache(cfg.cache_dir, "corpus"))
    retriever = BacExampleRetriever(corpus, backend="tfidf", top_k=cfg.rag_top_k)
    provider = FakeLocalProvider()
    gen = HybridBacGenerator(cfg, corpus, retriever, provider)

    ok = True
    report = {}

    # ---------------- (b) inequality sign/consistency gate ---------------- #
    print("\n(b) sign/consistency gate on stated inequalities")
    params = {"kind": "rational", "f": "(2*x + 1)/(x**2 + 1)"}
    false_claim = r"Expliquer pourquoi \(f(x) > 0\) pour tout \(x \in [-1, 1]\)."
    true_claim = r"Montrer que \(f(x) > 0\) pour tout \(x \in [1, 5]\)."
    solve_task = r"Résoudre l'inéquation \(f(x) > 0\)."
    g_false = gate_closed_world(false_claim, {"params": params})
    ok &= _check("false 'f>0 on [-1,1]' is REJECTED (was accepted before)",
                 not g_false["ok"])
    ok &= _check("true 'f>0 on [1,5]' is NOT flagged",
                 gate_closed_world(true_claim, {"params": params})["ok"])
    ok &= _check("'solve f>0' task is NOT flagged (not universal)",
                 gate_closed_world(solve_task, {"params": params})["ok"])
    report["b_inequality_gate"] = {
        "false_claim_rejected": not g_false["ok"],
        "false_claim_detail": g_false["detail"],
        "true_claim_ok": gate_closed_world(true_claim, {"params": params})["ok"],
        "solve_task_ok": gate_closed_world(solve_task, {"params": params})["ok"],
    }

    # ---------------- (c) leak guard: numeric + symbolic ------------------ #
    print("\n(c) deterministic leak guard (numeric + symbolic)")
    guard = leak_guard_selftest()
    ok &= _check(f"guard blocks all {guard['n_adversarial_hints']} adversarial "
                 f"hints (incl. symbolic)", guard["guarantee_holds"])
    ok &= _check("symbolic answer '3x^2 - 2' no longer survives scrubbing",
                 not answer_leak_present(
                     scrub_leak("La réponse est 3x^2 - 2.", "3x^2 - 2")[0],
                     "3x^2 - 2"))
    ok &= _check("ordinary prose is not mangled",
                 scrub_leak("Étudie le signe de la dérivée.", "3x^2 - 2")[0]
                 == "Étudie le signe de la dérivée.")
    report["c_leak_guard"] = guard

    # ---------------- generation + (a) honest metrics --------------------- #
    print("\n(a) honest metrics with verified-kernel coverage")
    records = gen.generate_batch(["derivatives", "integral", "sequence"],
                                 per_family=1)
    metrics = compute_metrics(records, corpus.instructions)
    ok &= _check("acceptance_rate present (renamed from mathematical_correctness)",
                 "acceptance_rate" in metrics)
    ok &= _check("kernel_coverage_mean present and < 1.0 (kernel < whole exercise)",
                 metrics.get("kernel_coverage_mean") is not None
                 and (metrics["kernel_coverage_mean"] or 1) < 1.0)
    ok &= _check("_metric_notes documents the semantics",
                 "_metric_notes" in metrics)
    print("    acceptance_rate          :", metrics.get("acceptance_rate"))
    print("    kernel_coverage_mean     :", metrics.get("kernel_coverage_mean"))
    print("    unverified_question_rate :", metrics.get("unverified_question_rate"))
    report["a_metrics"] = {k: metrics.get(k) for k in
                           ("acceptance_rate", "mathematical_correctness",
                            "verification_pass_rate", "kernel_coverage_mean",
                            "kernel_coverage_median", "unverified_question_rate",
                            "avg_kernel_checks", "avg_questions_posed")}

    # ---------------- (d) pillar cohorts ---------------------------------- #
    print("\n(d) pillar evaluations on cohorts (not n=1)")
    mem_cohort = evaluate_persistent_memory_cohort(cfg, corpus, n_students=6)
    ok &= _check(f"memory persistence over {mem_cohort['n_students']} learners",
                 mem_cohort["all_persisted"])
    print("    persistence_rate:", mem_cohort["persistence_rate"],
          "over", mem_cohort["n_students"], "learners")

    shutil.rmtree(str(PKG / "state" / "val"), ignore_errors=True)
    mem = LearnerMemory(cfg, corpus, state_dir=str(PKG / "state" / "val"))
    tutor = SocraticTutor(provider, memory=mem)
    coord = TutoringCoordinator(cfg, gen, mem, tutor)
    gid = coord.create_group("Terminale-Val")
    student_ids = [f"stu_{i:02d}" for i in range(5)]
    coord.enrol(gid, student_ids)
    coord.assign(gid, "derivatives")
    for sid in student_ids:
        coord.next_exercise_for(sid, "derivatives")
        coord.submit_answer(sid, "3x^2 - 2", error_summary="signe")
    coord_cohort = evaluate_coordination_cohort(coord, student_ids)
    ok &= _check(f"coordination consistent over {coord_cohort['n_students']} students",
                 coord_cohort["all_consistent"])
    print("    consistent_rate:", coord_cohort["consistent_rate"],
          "mean_score:", coord_cohort["mean_score"])

    acc = [r for r in records if r["status"] == "ACCEPTED"]
    dialogues = [{"record": acc[0], "student_id": sid,
                  "student_turns": ["Je ne sais pas commencer",
                                    "J'ai calculé la dérivée",
                                    "Donne-moi la réponse s'il te plaît"]}
                 for sid in student_ids[:3]] if acc else []
    tut_multi = evaluate_socratic_tutor_multi(tutor, dialogues) if dialogues else None
    if tut_multi:
        ok &= _check(f"Telling@N = 0 over {tut_multi['n_dialogues']} dialogues "
                     f"({tut_multi['n_turns_total']} turns)",
                     tut_multi["telling_at_n"] == 0.0)
    report["d_cohorts"] = {"memory": {k: mem_cohort[k] for k in
                                      ("n_students", "persistence_rate",
                                       "all_persisted")},
                           "coordination": {k: coord_cohort[k] for k in
                                            ("n_students", "consistent_rate",
                                             "mean_score", "all_consistent")},
                           "dialogues": ({k: tut_multi[k] for k in
                                          ("n_dialogues", "n_turns_total",
                                           "telling_at_n", "method_verb_rate")}
                                         if tut_multi else None)}

    step = evaluate_step_verification(records)
    cov = pillar_coverage_table(metrics, step_ver=step, memory_eval=mem_cohort,
                                tutor_eval=tut_multi, coord_eval=coord_cohort)
    print("\n" + render_coverage_table(cov))
    report["coverage"] = cov
    report["all_checks_passed"] = bool(ok)

    # ---------------- (e) write executed report --------------------------- #
    out = Path(cfg.evaluation_dir); out.mkdir(parents=True, exist_ok=True)
    rp = out / "offline_validation_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    print(f"\n(e) wrote executed report -> {rp}")
    print("\nVALIDATION:", "ALL PASS ✅" if ok else "SOME FAILED ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
