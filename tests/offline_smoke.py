"""DEV-ONLY offline smoke test (not part of the shipped notebook).

Validates the integrated pillars without a GPU by injecting a skeleton-aware
fake provider that plays the two roles the real local model plays: (1) formulate
a verified skeleton into a multi-part Bac statement, and (2) answer tutor turns.
The shipped notebook uses the real local Qwen provider.
"""
import sys, json, re, os
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
for p in (str(PKG), str(PKG / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MTAI_BASELINE", "1")   # regression test of the free-formulation path
from src.utils.config import HybridConfig, ensure_core_on_path, seed_everything
from src.rag.corpus import load_and_clean
from src.rag.retriever import BacExampleRetriever
from src.utils.cache import FileCache
from src.pipeline import HybridBacGenerator
from src.llm.provider import LLMProvider, extract_skeleton_block


class FakeLocalProvider(LLMProvider):
    """Skeleton-aware stand-in for the local model (DEV ONLY)."""
    name = "fake-local"

    def generate(self, system, user, **kw):
        if "[[TASK:TUTOR]]" in user:
            # Adversarial: try to leak the final answer to prove the guard works.
            m = re.search(r"Réponse finale \(CACHÉE\): (.*)", user)
            ans = (m.group(1).strip() if m else "")[:40]
            return json.dumps({
                "message": f"Regarde le signe de la dérivée. La réponse est {ans}.",
                "detected_error": "erreur de signe",
                "gave_away_answer": True}, ensure_ascii=False)
        skel = extract_skeleton_block(user)
        if skel is None:
            if "solution" in (system + user).lower():
                return json.dumps({"solution": "Étape 1. ... Étape 2. ..."},
                                  ensure_ascii=False)
            return json.dumps({"exercise_statement": "On considère f.",
                               "questions": ["Étudier f."]}, ensure_ascii=False)
        core = list(skel.get("questions", []))
        head = skel.get("instruction", "").split("\n")[0]
        ctx = ("Dans tout cet exercice, on se place dans un repère orthonormé du "
               "plan et on souhaite mener une étude complète de l'objet "
               "mathématique introduit ci-dessous, en justifiant soigneusement "
               "chacune des étapes du raisonnement et en reliant les résultats "
               "obtenus aux différentes parties de l'énoncé afin d'en donner une "
               "interprétation cohérente et progressive.")
        lines = [ctx, "", head, "", "\\textbf{Partie A : Étude préliminaire}",
                 "1. Préciser le cadre de l'étude et rappeler les résultats de "
                 "cours utiles à la résolution des questions suivantes.",
                 "2. Déterminer l'ensemble de définition de l'objet étudié et "
                 "étudier son comportement aux bornes de cet ensemble."]
        flat = ["Préciser le cadre de l'étude et rappeler les résultats de cours "
                "utiles.",
                "Déterminer l'ensemble de définition et étudier le comportement "
                "aux bornes."]
        lines += ["", "\\textbf{Partie B : Calculs vérifiés}"]
        for i, q in enumerate(core, 3):
            lines.append(f"{i}. {q}"); flat.append(q)
        lines += ["", "\\textbf{Partie C : Exploitation et synthèse}",
                  f"{len(flat)+1}. Interpréter les résultats obtenus dans les "
                  "parties précédentes et en donner une lecture graphique claire.",
                  f"{len(flat)+2}. Dresser un bilan de l'étude en expliquant, en "
                  "quelques phrases, ce que les calculs précédents permettent de "
                  "conclure sur la situation étudiée."]
        flat += ["Interpréter les résultats obtenus et en donner une lecture "
                 "graphique.",
                 "Dresser un bilan de l'étude et conclure."]
        return json.dumps({"exercise_statement": "\n".join(lines),
                           "questions": flat}, ensure_ascii=False)


def main():
    cfg = HybridConfig(project_root=str(PKG), seed=42, llm_provider="local",
                       rag_backend="tfidf")
    import shutil
    shutil.rmtree(cfg.cache_dir, ignore_errors=True)   # dev: avoid stale fake cache
    ensure_core_on_path(cfg); seed_everything(cfg.seed)
    corpus = load_and_clean(cfg, cache=FileCache(cfg.cache_dir, "corpus"))
    print("corpus:", corpus.stats())
    retriever = BacExampleRetriever(corpus, backend="tfidf", top_k=cfg.rag_top_k)
    provider = FakeLocalProvider()

    # ---- 1) generation (offline) --------------------------------------- #
    gen = HybridBacGenerator(cfg, corpus, retriever, provider)
    fams = ["derivatives", "integral", "sequence"]
    records = gen.generate_batch(fams, per_family=1)
    acc = [r for r in records if r["status"] == "ACCEPTED"]
    print(f"\n[GEN] {len(acc)}/{len(records)} accepted; "
          f"sample n_questions={acc[0]['n_questions'] if acc else None}")

    # ---- 2) memory (P2) + Area 1 eval (model-free) --------------------- #
    from src.evaluation.pillar_eval import (evaluate_persistent_memory,
        evaluate_step_verification, leak_guard_selftest,
        evaluate_coordination_consistency, pillar_coverage_table,
        render_coverage_table, evaluate_socratic_tutor)
    mem_eval = evaluate_persistent_memory(cfg, corpus)
    print("\n[A1 memory] cross_session_persistence:",
          mem_eval["cross_session_persistence"],
          "| attempts after reload:", mem_eval["attempts_after_reload"],
          "| hints recalled:", len(mem_eval["effective_hints_recalled_after_reload"]))

    # ---- 3) step verification depth (P3) ------------------------------- #
    step = evaluate_step_verification(records)
    print("[A3 verify] step_verified_rate:", step["step_verified_rate"],
          "of", step["n_accepted"], "accepted")

    # ---- 4) tutor no-leak guarantee (P4, model-free) ------------------- #
    guard = leak_guard_selftest()
    print("[A4 guard] Telling@N (adversarial):", guard["telling_at_n"],
          "| guarantee_holds:", guard["guarantee_holds"])

    # ---- 5) coordinator end-to-end (P1/A5) ----------------------------- #
    from src.memory.learner_memory import LearnerMemory
    from src.tutor.socratic_tutor import SocraticTutor
    from src.coordination.coordinator import TutoringCoordinator
    import shutil
    shutil.rmtree(str(PKG / "state" / "smoke"), ignore_errors=True)
    mem = LearnerMemory(cfg, corpus, state_dir=str(PKG / "state" / "smoke"))
    tutor = SocraticTutor(provider, memory=mem)
    coord = TutoringCoordinator(cfg, gen, mem, tutor)
    gid = coord.create_group("Terminale-1")
    coord.enrol(gid, ["student_007"])
    coord.assign(gid, "derivatives")
    rec = coord.next_exercise_for("student_007", "derivatives")
    print("\n[A5 coord] served:", rec["status"], "| ex:", rec["exercise_id"])
    correct, detail, snap = coord.submit_answer("student_007", "3x^2 - 2",
                                                error_summary="signe")
    print("[A5 coord] answer check ok=", correct, "| attempts=", snap["attempts"])
    out = coord.tutor_turn("student_007", "Je suis bloqué sur la dérivée")
    leaked = "3x^2" in out["message"] and "-" in out["message"]
    print("[A5 coord] tutor msg leaked answer?", bool(leaked),
          "| gave_away_answer flag:", out["gave_away_answer"])
    cons = evaluate_coordination_consistency(coord, "student_007")
    print("[A5 coord] consistency score:", cons["score"], cons["checks"])

    # ---- 6) live tutor dialogue metrics (uses fake provider) ----------- #
    if acc:
        t_eval = evaluate_socratic_tutor(tutor, acc[0],
            ["Je ne sais pas commencer", "J'ai calculé la dérivée",
             "Est-ce que c'est fini ?"], student_id="student_007")
        print("[A4 dialogue] Telling@N:", t_eval["telling_at_n"],
              "| method_verb_rate:", t_eval["method_verb_rate"])

    # ---- 7) coverage table --------------------------------------------- #
    from src.evaluation.hybrid_metrics import compute_metrics
    hm = compute_metrics(records, corpus.instructions)
    cov = pillar_coverage_table(hm, step_ver=step, memory_eval=mem_eval,
                                tutor_eval=(t_eval if acc else None),
                                coord_eval=cons)
    print("\n" + render_coverage_table(cov))
    print("SMOKE OK — areas covered:", cov["areas_covered"], "/", cov["areas_total"])


if __name__ == "__main__":
    main()
