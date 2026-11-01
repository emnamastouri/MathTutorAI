# -*- coding: utf-8 -*-
"""hybrid_bridge.py — the engine bridge for the **unified** MathTutorAI app.

The unified app keeps the ``data`` project's polished teacher↔student Streamlit
UI (the original ``app.py`` / ``ui.py``) but swaps the engine underneath: the
"Élève → Générer" action and the tutor now run the **hybrid** pipeline
(verified skeleton → mathematical contract → RAG → LLM formulation → 13 gates),
driven by an official **(section, topic) couple** whose *official programme
scope* is injected into the formulation and scored by a curriculum gate, with a
single **persistent cross-session** ``LearnerMemory`` shared by the generator,
the Socratic tutor, and the teacher.

The UI depends on a narrow engine contract:

    system = build_system(...)            -> {"supervisor", "curriculum",
                                              "casebank", "students", ...}
    supervisor.generate_verified_exercise(section, topic, student_id, on_event)
                                          -> ExerciseBundle
    supervisor.tutor_turn(bundle, student_id, msg, history, hint_level, reveal)
                                          -> {"message", "detected_error",
                                              "solved"/"correct"}

This module provides exactly that, so the original ``app.py`` runs almost unchanged
(only its import line and ``get_system`` are pointed here).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# --------------------------------------------------------------------------- #
#  Path setup — make core/ AND src/ importable, whether we run from app/,      #
#  the repository root, or a copy under /kaggle/working.                        #
# --------------------------------------------------------------------------- #
_APP_DIR = Path(__file__).resolve().parent
_PKG_ROOT = _APP_DIR.parent
for _p in (str(_PKG_ROOT),
           str(_PKG_ROOT / "core"),
           str(_PKG_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# hybrid layer
from src.utils.config import HybridConfig, ensure_core_on_path, seed_everything  # noqa: E402
from src.rag.corpus import load_and_clean                                          # noqa: E402
from src.rag.retriever import BacExampleRetriever                                  # noqa: E402
from src.utils.cache import FileCache                                              # noqa: E402
from src.pipeline import HybridBacGenerator                                        # noqa: E402
from src.memory.learner_memory import LearnerMemory                               # noqa: E402
from src.tutor.socratic_tutor import SocraticTutor                                # noqa: E402
from src.coordination.coordinator import TutoringCoordinator                      # noqa: E402
from src.curriculum.resolver import CoupleResolver                                # noqa: E402
from src.llm.provider import get_provider, provider_mode                                          # noqa: E402


from src.utils.config import DEFAULT_MODEL_ID                                 # noqa: E402


# --------------------------------------------------------------------------- #
#  ExerciseBundle  —  identical shape to the one the UI consumes              #
# --------------------------------------------------------------------------- #
@dataclass
class ExerciseBundle:
    exercise: dict
    solution: dict
    verify_status: str            # VERIFIED | CURATED | UNVERIFIED | FAILED
    judge: dict
    sym_report: dict
    step_report: dict
    attempts: int
    scope: dict
    log: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
#  Small helpers                                                              #
# --------------------------------------------------------------------------- #
def _split_solution(text) -> List[str]:
    """Turn a solution string into display steps."""
    if isinstance(text, dict):
        text = text.get("solution", "") or ""
    s = str(text or "").strip()
    if not s:
        return []
    import re
    # split on explicit "Étape k" markers, else on blank lines / sentences
    if re.search(r"(?i)\bétape\s*\d", s):
        parts = re.split(r"(?i)\bétape\s*\d+\s*[\.\):-]?\s*", s)
    else:
        parts = re.split(r"\n{2,}|(?<=[\.\!])\s+(?=[A-ZÀ-Ü])", s)
    return [p.strip() for p in parts if p and p.strip()]


def _sym_report_from_record(record: dict, ok: bool) -> dict:
    """Build the Symbolic-Verifier report the monitor renders, from the 13-gate
    verdict (each gate becomes a pass/fail row)."""
    gates = ((record.get("verification_detail") or {}).get("gates")) or []
    results = [{"name": g.get("name"), "ok": bool(g.get("ok")),
                "score": g.get("score"), "detail": g.get("detail", {})}
               for g in gates]
    n_total = len(results)
    n_passed = sum(1 for r in results if r["ok"])
    return {"status": "VERIFIED" if ok else "FAILED",
            "results": results, "n_passed": n_passed,
            "n_checked": n_total, "n_total": n_total}


# --------------------------------------------------------------------------- #
#  The Hybrid supervisor adapter                                              #
# --------------------------------------------------------------------------- #
class HybridSupervisor:
    """Presents the Supervisor contract of core/, backed by the hybrid engine."""

    def __init__(self, cfg, coordinator: TutoringCoordinator,
                 resolver: CoupleResolver, curriculum, memory: LearnerMemory,
                 corpus, text_only: bool = False):
        self.cfg = cfg
        self.coord = coordinator
        self.resolver = resolver
        self.curriculum = curriculum
        self.memory = memory
        self.corpus = corpus
        self.text_only = text_only

    # ---- generation ---------------------------------------------------- #
    def generate_verified_exercise(self, section, topic, student_id=None,
                                   on_event=None, avoid_texts=None):
        sid = student_id or "anon"
        scope = self.curriculum.scope(section, topic)
        family = self.resolver.family_for_couple(section, topic)

        if on_event:
            on_event({"stage": "retrieve",
                      "msg": f"Mémoire Memento + profil apprenant ({sid}) · "
                             f"périmètre officiel : {scope.get('section_label', section)}",
                      "error": False})

        if family is None:
            # No constructive generator for this couple (should not happen —
            # all 79 couples are covered) → serve a curated corpus item.
            return self._curated_bundle(section, topic, scope, on_event=on_event,
                                        reason="no_generator")

        record = self.coord.next_exercise_for_couple(
            sid, section, topic, scope=scope, family=family, on_event=on_event)

        if record.get("status") == "ACCEPTED":
            return self._bundle_from_record(record, scope)

        # regeneration budget exhausted → curated fallback so the student always
        # gets a valid, on-curriculum exercise (preserves the data project's
        # "always something usable" guarantee).
        if on_event:
            on_event({"stage": "fallback",
                      "msg": "Aucun exercice frais vérifié — repli sur un exercice "
                             "réel du corpus (CURATED)", "error": False})
        return self._curated_bundle(section, topic, scope, on_event=on_event,
                                    reason=record.get("rejection_reason"))

    def _bundle_from_record(self, record: dict, scope: dict) -> ExerciseBundle:
        ok = record.get("status") == "ACCEPTED"
        skel = record.get("mathematical_skeleton", {}) or {}
        exercise = {
            "instruction": record.get("exercise_statement", ""),
            "final_answer": record.get("ground_truth", ""),
            "checks": skel.get("checks", []),
            "source": "constructed",
            "requires_figure": False,
            "figure": None,
            "novelty": {"max_corpus_similarity": record.get("novelty_score")},
            # stash the full hybrid record so the tutor / answer-check / console
            # can use it (the UI ignores unknown keys; it is not serialised into
            # teacher assignments by exercise_payload).
            "_hybrid_record": record,
            "questions": record.get("questions", []),
            "family": record.get("family"),
        }
        sol_steps = _split_solution(record.get("solution", ""))
        solution = {"steps": [{"text": s, "check": None} for s in sol_steps]
                    or [{"text": record.get("ground_truth", ""), "check": None}],
                    "final_answer": record.get("ground_truth", ""), "checks": []}
        verify_status = "VERIFIED" if ok else "FAILED"
        judge = {"accept": ok, "source": "hybrid",
                 "issues": ([] if ok
                            else [record.get("rejection_reason") or "rejeté"])}
        sym_report = _sym_report_from_record(record, ok)
        step_report = {"status": verify_status, "final_status": verify_status,
                       "results": [], "n_step_checks": 0,
                       "n_final_checks": 1 if ok else 0}
        return ExerciseBundle(
            exercise=exercise, solution=solution, verify_status=verify_status,
            judge=judge, sym_report=sym_report, step_report=step_report,
            attempts=record.get("generation_attempts", 1), scope=scope, log=[])

    def _curated_bundle(self, section, topic, scope, on_event=None,
                        reason=None) -> ExerciseBundle:
        it = self.memory.cases.get_curated(
            section, topic, prefer_text_only=self.text_only)
        if it is None:
            # nothing usable — return an explicit FAILED bundle with a message
            exercise = {"instruction": "Aucun exercice disponible pour ce couple "
                                       "(section, chapitre) pour le moment.",
                        "final_answer": "", "checks": [], "source": "none",
                        "requires_figure": False, "figure": None, "novelty": {},
                        "_hybrid_record": None, "questions": [], "family": None}
            return ExerciseBundle(
                exercise=exercise, solution={"steps": [], "final_answer": ""},
                verify_status="FAILED",
                judge={"accept": False, "source": "none",
                       "issues": [reason or "indisponible"]},
                sym_report={"status": "FAILED", "results": [], "n_passed": 0,
                            "n_checked": 0, "n_total": 0},
                step_report={"status": "FAILED", "final_status": "FAILED",
                             "results": [], "n_step_checks": 0, "n_final_checks": 0},
                attempts=0, scope=scope, log=[])

        steps = _split_solution(it.get("solution", ""))
        _cur_fa = it.get("final_answer", "")
        _cur_sol = str(it.get("solution", "") or "").strip()
        if len(_cur_sol) < 15:  # corpus item without a worked solution
            _cur_sol = (f"Réponse finale : {str(_cur_fa).strip()}." if str(_cur_fa).strip()
                        else "Méthode : identifier la notion en jeu, appliquer le résultat "
                             "de cours correspondant étape par étape, puis conclure.")
        exercise = {"instruction": it.get("instruction", ""),
                    "final_answer": it.get("final_answer", ""),
                    "checks": [], "source": "curated",
                    "requires_figure": bool(it.get("modality")), "figure": None,
                    "novelty": {},
                    # synthesise a record so the tutor + answer check still work
                    "_hybrid_record": {
                        "exercise_statement": it.get("instruction", ""),
                        "ground_truth": it.get("final_answer", ""),
                        "solution": _cur_sol,
                        "mathematical_skeleton": {"checks": []},
                        "checks": [], "topic": topic, "section": section,
                        "family": None, "status": "CURATED"},
                    "questions": [], "family": None}
        solution = {"steps": [{"text": s, "check": None} for s in steps]
                    or [{"text": it.get("solution", ""), "check": None}],
                    "final_answer": it.get("final_answer", ""), "checks": []}
        return ExerciseBundle(
            exercise=exercise, solution=solution, verify_status="CURATED",
            judge={"accept": True, "source": "corpus", "issues": []},
            sym_report={"status": "CURATED", "results": [], "n_passed": 0,
                        "n_checked": 0, "n_total": 0},
            step_report={"status": "CURATED", "final_status": "CURATED",
                         "results": [], "n_step_checks": 0, "n_final_checks": 0},
            attempts=0, scope=scope, log=[])

    # ---- tutoring ------------------------------------------------------ #
    def tutor_turn(self, bundle: ExerciseBundle, student_id, student_msg,
                   history, hint_level, reveal=False):
        record = (bundle.exercise or {}).get("_hybrid_record")
        if record is None:
            return {"message": "Le tuteur n'est pas disponible pour cet exercice.",
                    "detected_error": None, "solved": False, "correct": None}

        # 1) recognise a correct proposed answer (SymPy), so "je pense que c'est …"
        #    is confirmed and recorded as a valid attempt.
        correct, _detail = self.coord.check_answer(record, student_msg)
        if correct is True:
            topic = record.get("topic", bundle.scope.get("topic", ""))
            section = record.get("section", bundle.scope.get("section", "mathematiques"))
            try:
                self.memory.record_attempt(student_id, topic, True, section=section)
            except Exception:
                pass
            return {"message": "C'est exact ! Ta réponse correspond à la valeur "
                               "vérifiée par SymPy. Tu peux consulter le corrigé "
                               "détaillé pour comparer ta rédaction.",
                    "detected_error": None, "solved": True, "correct": True}

        # 2) otherwise, a Socratic hint (verified, never leaks the answer).
        out = self.coord.tutor_turn(student_id, student_msg, history=history,
                                    hint_level=hint_level, record=record)
        out.setdefault("detected_error", None)
        out["solved"] = False
        out["correct"] = False if correct is False else None
        return out


# --------------------------------------------------------------------------- #
#  build_system  —  wire the whole engine, return the UI's SYS dict           #
# --------------------------------------------------------------------------- #
def _build_provider(cfg):
    """Provider by ``provider_mode()``: local GPU Qwen, hosted OpenAI-compatible endpoint, or the
    deterministic CPU demo stand-in (wiring only; never a real generation result)."""
    mode = provider_mode()
    if mode == "demo":
        from src.llm.offline_provider import OfflineWiringProvider
        return OfflineWiringProvider()
    cfg.llm_provider = mode
    return get_provider(cfg)


def build_system(model_id: str = DEFAULT_MODEL_ID, use_mock: bool = False,
                 use_st: bool = False, load_in_4bit: bool = True,
                 text_only: bool = False, dataset_path: Optional[str] = None,
                 curriculum_path: Optional[str] = None, db=None,
                 verbose: bool = True):
    """Build the unified engine and return the SYS dict the UI expects.

    Keys: ``supervisor`` (HybridSupervisor), ``curriculum`` (CurriculumStore),
    ``casebank`` / ``students`` (the shared persistent memory's stores),
    plus ``coordinator``, ``memory``, ``generator``, ``corpus``, ``teacher``,
    ``resolver`` and ``cfg`` for the console/monitor spaces.
    """
    root = str(_PKG_ROOT)
    cfg = HybridConfig(
        project_root=root, model_id=model_id or DEFAULT_MODEL_ID,
        llm_provider="local",
        load_in_4bit=load_in_4bit,
        rag_backend=("st" if use_st else "tfidf"),
    )
    ensure_core_on_path(cfg)
    seed_everything(cfg.seed)

    # corpus + retriever (shared by generation, RAG explorer and novelty)
    corpus = load_and_clean(cfg, cache=FileCache(cfg.cache_dir, "corpus"))
    retriever = BacExampleRetriever(
        corpus, backend=cfg.rag_backend, top_k=cfg.rag_top_k,
        example_max_chars=cfg.rag_example_max_chars)

    # one provider for generation + tutor (real local Qwen, or offline stand-in)
    provider = _build_provider(cfg)
    generator = HybridBacGenerator(cfg, corpus, retriever, provider=provider)

    # persistent cross-session learner memory (wraps core's CaseBank +
    # StudentStore — the exact classes the UI's Données/Console spaces read)
    memory = LearnerMemory(cfg, corpus, state_dir=os.environ.get("MTAI_STATE_DIR") or str(_PKG_ROOT / "state"))

    # verified Socratic tutor + coordinated multi-agent supervisor, all sharing
    # the same memory and the same teacher agent (so state can't drift)
    tutor = SocraticTutor(provider, memory=memory)
    from teacher_agent import TeacherAgent
    teacher = TeacherAgent(persist_dir=memory.state_dir, db=db)
    coordinator = TutoringCoordinator(cfg, generator, memory, tutor, teacher=teacher)

    # curriculum (official programme) — the couple resolver + the UI store
    resolver = CoupleResolver(path=curriculum_path,
                              search_roots=[cfg.data_dir, cfg.core_dir])
    from mathtutorai_core import CurriculumStore, load_curriculum
    entries, _cur_path = load_curriculum(curriculum_path)
    curriculum = CurriculumStore(entries)

    supervisor = HybridSupervisor(cfg, coordinator, resolver, curriculum,
                                  memory, corpus, text_only=text_only)

    if verbose:
        try:
            print(f"[unified] provider={provider.name} · corpus={corpus.stats()} "
                  f"· couples={len(resolver.couples)} · families="
                  f"{len(resolver._topic_family)}")
        except Exception:
            pass

    return {
        "supervisor": supervisor,
        "curriculum": curriculum,
        "casebank": memory.cases,       # CaseBank (Memento)
        "students": memory.students,    # StudentStore
        "coordinator": coordinator,
        "memory": memory,
        "generator": generator,
        "corpus": corpus,
        "items": getattr(corpus, "records", []),   # reference corpus (UI KPI)
        "retriever": retriever,
        "teacher": teacher,
        "resolver": resolver,
        "provider": provider,
        "cfg": cfg,
    }
