"""One service object used by the Streamlit app AND by the evaluation, so what is evaluated is what students use.

    svc = TutorService.build(lang="auto")            # local GPU / hosted API / CPU demo, chosen by provider_mode()
    ex  = svc.get_exercise(section, topic, "stu1")   # bank first (instant), live verified generation otherwise
    fp  = svc.free_problem("A shop sells ...", "stu1")   # any pasted problem: self-consistency reference
    out = svc.tutor(ex, "stu1", "I think it's 12", history, hint_level)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "app", ROOT / "core"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from .bank import ExerciseBank  # noqa: E402
from .i18n import resolve_lang  # noqa: E402
from .solver import solve_reference  # noqa: E402
from .tutor import GuidedTutor  # noqa: E402
from .learner_model import LearnerModel, default_path  # noqa: E402
from . import teacher  # noqa: E402
from .free_certify import certify  # noqa: E402


class TutorService:
    def __init__(self, SYS: dict, lang: str = "auto", bank_dir: Optional[str] = None, max_words: int = 45):
        self.SYS = SYS
        self.lang = lang
        self.cfg = SYS["cfg"]
        self.provider = SYS["provider"]
        self.memory = SYS["memory"]
        self.coord = SYS["coordinator"]
        self.resolver = SYS["resolver"]
        self.guided_tutor = GuidedTutor(self.provider, memory=self.memory, lang=lang, max_words=max_words)
        self.coord.tutor = self.guided_tutor                  # the coordinator (and anything using it) uses the guided tutor
        bank_dir = bank_dir or os.environ.get("MTAI_BANK_DIR") or str(ROOT / "data" / "bank")
        self.banks = {lg: ExerciseBank(bank_dir, lg) for lg in ("fr", "en")}
        self.seen = {}
        self.learner = LearnerModel(default_path())          # per-skill mastery (BKT)
        self.classroom = self.coord.teacher                  # groups and assignments (core/teacher_agent.TeacherAgent)
        # students are served only exercises at or above this trust tier (claims mode: claims_covered)
        self.min_tier = os.environ.get("MTAI_MIN_TIER") or (
            "skeleton_verified" if getattr(self.cfg, "claims_mode", "free") == "free" else "claims_covered")

    @classmethod
    def build(cls, lang: str = "auto", model_id: Optional[str] = None, **kw):
        from hybrid_bridge import build_system
        from src.utils.config import DEFAULT_MODEL_ID
        SYS = build_system(model_id=model_id or os.environ.get("MTAI_MODEL_ID", DEFAULT_MODEL_ID), verbose=False)
        return cls(SYS, lang=lang, **kw)

    # ------------------------------------------------------------------------------------------------------------- #
    @property
    def is_demo(self) -> bool:
        return bool(getattr(self.provider, "is_mock", False))

    def couples(self):
        return self.resolver.all_couples()

    def _skeleton_checker(self, record):
        def f(msg):
            ok, _ = self.coord.check_answer(record, msg)
            return ok
        return f

    def _gen_lang(self, lang):
        return "en" if resolve_lang(lang or self.lang) == "en" else "fr"

    def get_exercise(self, section: str, topic: str, student_id: str, fresh: bool = False, lang: Optional[str] = None,
                     on_event=None) -> dict:
        """Returns {'record', 'provenance': VERIFIED|CURATED|FAILED, 'from_bank': bool, 'seconds': float}."""
        t0 = time.time()
        glang = self._gen_lang(lang)
        bank = self.banks[glang]
        seen = self.seen.setdefault(student_id, set())
        if not fresh:
            item = bank.get(section, topic, seen=seen, min_tier=self.min_tier)
            if item:
                seen.add(item["bank_id"])
                rec = dict(item, lang=glang)
                rec["_skeleton_checker"] = self._skeleton_checker(rec)
                return {"record": rec, "provenance": "VERIFIED", "tier": item.get("tier") or "skeleton_verified", "from_bank": True,
                        "seconds": round(time.time() - t0, 2)}
        old = self.cfg.gen_lang
        self.cfg.gen_lang = glang
        try:
            rec = self.coord.next_exercise_for_couple(student_id, section, topic, scope=self.resolver.scope(section, topic),
                                                      family=self.resolver.family_for_couple(section, topic), on_event=on_event)
        finally:
            self.cfg.gen_lang = old
        from .bank import TIERS
        tier = rec.get("tier") or "skeleton_verified"
        if rec.get("status") == "ACCEPTED":
            bank.add(rec, model=self.cfg.model_id, lang=glang)      # stored even below min_tier: teacher validation queue
        if rec.get("status") == "ACCEPTED" and TIERS.index(tier) >= TIERS.index(self.min_tier):
            rec = dict(rec, lang=glang)
            rec["_skeleton_checker"] = self._skeleton_checker(rec)
            return {"record": rec, "provenance": "VERIFIED", "tier": tier, "from_bank": False, "seconds": round(time.time() - t0, 2)}
        cur = self.memory.cases.get_curated(section, topic, prefer_text_only=True)   # real Bac exercise, labelled as such
        if cur:
            rec = {"exercise_statement": cur.get("instruction", ""), "ground_truth": cur.get("final_answer", ""),
                   "solution": cur.get("solution", ""), "section": section, "topic": topic, "lang": "fr", "checks": []}
            return {"record": rec, "provenance": "CURATED", "from_bank": False, "seconds": round(time.time() - t0, 2),
                    "rejection_reason": rec.get("rejection_reason")}
        return {"record": None, "provenance": "FAILED", "from_bank": False, "seconds": round(time.time() - t0, 2)}

    def free_problem(self, problem: str, student_id: str, lang: Optional[str] = None, k: int = 3,
                     reference: Optional[str] = None) -> dict:
        """Tutoring on any problem.  ``reference`` (e.g. a dataset gold answer) skips solving; otherwise self-consistency."""
        lg = resolve_lang(lang or self.lang, problem)
        if reference is not None:
            sol = {"answer": reference, "agreement": None, "solution": "", "k": 0}
        else:
            sol = solve_reference(self.provider, problem, lang=lg, k=k)
        rec = {"exercise_statement": problem, "ground_truth": sol["answer"] or "", "solution": sol["solution"],
               "topic": "free", "section": "free", "lang": lg, "checks": []}
        cert = None
        if reference is not None:
            prov = "GIVEN"
        elif os.environ.get("MTAI_BASELINE") == "1":                # baseline rule: the vote alone
            prov = "AGREED" if (sol["agreement"] or 0) >= 2 / 3 else "UNCERTIFIED"
        else:                                                    # certified only when SymPy confirms the vote
            cert = certify(problem, sol["answer"])
            prov = "CERTIFIED" if cert["confirmed"] else "UNCERTIFIED"
        return {"record": rec, "provenance": prov, "agreement": sol["agreement"], "k": sol["k"], "certification": cert}

    def tutor(self, exercise: dict, student_id: str, message: str, history: Optional[List[dict]] = None,
              hint_level: int = 1) -> dict:
        rec = exercise["record"] if "record" in exercise else exercise
        out = self.guided_tutor.turn(rec, message, history=history or [], hint_level=hint_level, student_id=student_id)
        if out.get("correct") in (True, False) and rec.get("topic") not in (None, "", "free"):
            out["mastery"] = round(self.learner.update(student_id, rec["topic"], bool(out["correct"])), 3)
        return out

    def skills(self, section: str):
        return [tp for s, tp in self.couples() if s == section]

    def next_topic(self, student_id: str, section: str):
        """Next skill to practise (unmastered, prerequisites mastered, lowest mastery first)."""
        return self.learner.recommend(student_id, self.skills(section))

    def mastery(self, student_id: str, section: str):
        return self.learner.report(student_id, self.skills(section))

    def validation_queue(self, lang: str = "fr"):
        return teacher.queue(self.banks[lang])

    def assign_items(self, gid: str, bank_items: List[dict], note: str = ""):
        for it in bank_items:
            self.classroom.add_assignment(gid, it.get("section"), it.get("topic"), note=note, exercise=it.get("exercise_statement"),
                                          solution=it.get("solution"), verify_status=it.get("tier"), exercise_id=it["bank_id"])

    def assignments(self, student_id: str):
        """The student's assignments; a bank exercise is resolved by its id (rejected since: withdrawn)."""
        by_id = {i["bank_id"]: i for b in self.banks.values() for i in b.items if not i.get("rejected")}
        out = []
        for a in self.classroom.assignments_for_student(student_id):
            if a.get("exercise_id") and a["exercise_id"] not in by_id:
                continue
            out.append({**a, "item": by_id.get(a.get("exercise_id"))})
        return out

    def open_item(self, item: dict, student_id: str) -> dict:
        """An assigned bank exercise in the same shape as get_exercise (assignments may use any non-rejected tier)."""
        self.seen.setdefault(student_id, set()).add(item["bank_id"])
        rec = dict(item)
        rec["_skeleton_checker"] = self._skeleton_checker(rec)
        return {"record": rec, "provenance": "VERIFIED", "tier": item.get("tier") or "skeleton_verified", "from_bank": True,
                "seconds": 0.0}

    def progress(self, student_id: str) -> dict:
        try:
            snap = self.memory.snapshot(student_id)
            return dict(snap)
        except Exception:
            return {}
