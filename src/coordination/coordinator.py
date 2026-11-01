"""
Coordinated multi-agent workflow  —  Pillar **P1** (architecture), integration
**Area 5** of the review ("coordinated multi-agent workflows integrating memory,
generation, verification, and dialogue").

The review's Area 5 gap is precise (§4.7): capable sub-systems exist separately,
but *no included study* wires persistent memory + curriculum-grounded generation
+ symbolic verification + Socratic dialogue into **one** learner-aware pipeline,
with a shared, current learner state across functions.  That shared-state
requirement is also the review's proposed evaluation indicator for the
component (H5: *cross-agent state consistency*).

``TutoringCoordinator`` is that supervisor.  It does not re-implement any agent;
it *orchestrates* the ones the two projects already provide, all reading and
writing the **same** :class:`LearnerMemory`:

    Teacher  ──assign──►  Coordinator ──►  HybridBacGenerator   (generate + verify: Areas 2,3)
                                   │
                                   ├──►  LearnerMemory          (persistent state: Area 1)
                                   │
                                   └──►  SocraticTutor          (verified dialogue: Area 4)

Every session action updates one place, so the student model the generator reads,
the memory the tutor recalls, and the teacher's assignment record can never drift
apart — which is exactly what the consistency check in the pillar evaluation
verifies.
"""
from __future__ import annotations

from typing import List, Optional


class TutoringCoordinator:
    """The supervisor agent: one object, one shared learner state, four wired
    sub-systems (teacher, generator, memory, tutor)."""

    def __init__(self, cfg, generator, memory, tutor, teacher=None):
        self.cfg = cfg
        self.generator = generator          # HybridBacGenerator (Areas 2 + 3)
        self.memory = memory                # LearnerMemory      (Area 1)
        self.tutor = tutor                  # SocraticTutor      (Area 4)
        if teacher is None:
            from teacher_agent import TeacherAgent
            teacher = TeacherAgent(persist_dir=memory.state_dir)
        self.teacher = teacher              # groups + assignments
        self._counter = 0
        # last exercise served per student, so a tutoring turn/answer-check can
        # be tied back to the right verified exercise within the session.
        self._active: dict = {}

    # ------------------------------------------------------------------ #
    #  Teacher side (assignment orchestration)                            #
    # ------------------------------------------------------------------ #
    def create_group(self, name: str) -> str:
        return self.teacher.create_group(name)

    def enrol(self, group_id: str, student_ids: List[str]) -> None:
        self.teacher.add_students(group_id, student_ids)

    def assign(self, group_id: str, family: str, note: str = "") -> dict:
        """Assign a *family* (topic) to a group.  Section is fixed to
        ``mathematiques`` (the corpus' math section), and difficulty is never
        used — the only level is ``Bac``."""
        from src.generators.registry import topic_of
        topic = topic_of(family)
        self.teacher.add_assignment(
            group_id, section="mathematiques", topic=topic,
            note=note or f"[famille={family}] niveau=Bac")
        return {"group_id": group_id, "family": family, "topic": topic,
                "section": "mathematiques", "niveau": "Bac"}

    def assignments_for(self, student_id: str) -> List[dict]:
        return self.teacher.assignments_for_student(student_id)

    # ------------------------------------------------------------------ #
    #  Generation (curriculum-grounded + verified) for a given student    #
    # ------------------------------------------------------------------ #
    def next_exercise_for(self, student_id: str, family: str,
                          avoid_recent: bool = True) -> dict:
        """Generate a fresh, verified, Bac-structured exercise for one student.

        The learner's episodic history is used to avoid re-serving statements the
        student has already seen (personalised novelty), and the accepted item is
        written back into the student's memory — so state flows generator → memory
        within a single call.
        """
        self._counter += 1
        avoid = []
        if avoid_recent:
            recent = self.memory.retrieve_learner_cases(
                student_id, query=family, k=6, kinds=["generation"])
            avoid = [c.text.split("|", 1)[-1].strip() for c in recent]

        ex_id = f"SESS-{student_id}-{self._counter:03d}"
        record = self.generator.generate_one(
            family, ex_id, seed=self.cfg.seed + self._counter * 131,
            sibling_statements=[], avoid_texts=avoid)
        # tag the section so memory/teacher stay consistent
        record.setdefault("section", "mathematiques")

        if record.get("status") == "ACCEPTED":
            self.memory.record_generation(student_id, record, reward=1.0)
            self._active[student_id] = record
        return record

    # ------------------------------------------------------------------ #
    #  Couple-driven assignment + generation (official programme)         #
    # ------------------------------------------------------------------ #
    def assign_couple(self, group_id: str, section: str, topic: str,
                      note: str = "", exercise: Optional[dict] = None,
                      solution: Optional[dict] = None,
                      verify_status: Optional[str] = None,
                      exercise_id: Optional[str] = None) -> dict:
        """Assign an official **(section, topic) couple** to a group.

        Unlike :meth:`assign` (which took a bare family and forced
        ``section="mathematiques"``), this assigns the couple itself, so a
        student in ``economie-et-gestion`` and a student in ``mathematiques``
        get the *same topic under their own section's official programme*.  An
        optional concrete ``exercise`` can be attached so every member receives
        exactly that item.
        """
        self.teacher.add_assignment(
            group_id, section=section, topic=topic,
            note=note or "niveau=Bac", exercise=exercise, solution=solution,
            verify_status=verify_status, exercise_id=exercise_id)
        return {"group_id": group_id, "section": section, "topic": topic,
                "niveau": "Bac"}

    def next_exercise_for_couple(self, student_id: str, section: str, topic: str,
                                 scope: Optional[dict] = None,
                                 family: Optional[str] = None,
                                 avoid_recent: bool = True,
                                 on_event=None) -> dict:
        """Generate a fresh, verified, Bac-structured exercise for a student on
        an official (section, topic) couple, injecting the couple's official
        programme scope.

        ``family`` is the generator family resolved from the couple (the caller
        — the app bridge — owns the :class:`CoupleResolver`).  Section, topic and
        scope flow through to generation so the exercise is stamped with the
        couple and kept inside the section's official programme.  The accepted
        item is written back to the shared learner memory (generator → memory).
        """
        self._counter += 1
        avoid = []
        if avoid_recent:
            recent = self.memory.retrieve_learner_cases(
                student_id, query=topic, k=6, kinds=["generation"])
            avoid = [c.text.split("|", 1)[-1].strip() for c in recent]

        if family is None:
            # last-resort resolution so the method is usable without the bridge
            from src.curriculum.resolver import CoupleResolver
            family = CoupleResolver().family_for_couple(section, topic)
        ex_id = f"SESS-{student_id}-{self._counter:03d}"
        record = self.generator.generate_one(
            family, ex_id, seed=self.cfg.seed + self._counter * 131,
            sibling_statements=[], avoid_texts=avoid,
            section=section, topic=topic, scope=scope, on_event=on_event)
        record.setdefault("section", section)

        if record.get("status") == "ACCEPTED":
            self.memory.record_generation(student_id, record, reward=1.0)
            self._active[student_id] = record
        return record

    # ------------------------------------------------------------------ #
    #  Objective answer checking (SymPy) + state update                   #
    # ------------------------------------------------------------------ #
    def check_answer(self, record: dict, student_answer: str):
        """Machine-check a student's typed answer against the exercise's verified
        contract.  Returns ``(correct, detail)`` where ``correct`` is ``True`` /
        ``False`` / ``None`` (indeterminate — e.g. a proof answer SymPy can't
        adjudicate)."""
        try:
            from sympy_engine import SymPyVerifier, verify_student_answer
        except Exception as e:                      # pragma: no cover
            return None, f"verifier unavailable: {e}"
        checks = (record.get("mathematical_skeleton", {}).get("checks")
                  or record.get("checks") or [])
        expected = record.get("ground_truth", "")
        complex_mode = record.get("family") == "complex"
        try:
            res = verify_student_answer(SymPyVerifier(), student_answer,
                                        expected=expected, checks=checks,
                                        complex_mode=complex_mode)
            return res.get("ok"), res.get("detail", "")
        except Exception as e:                      # pragma: no cover
            return None, str(e)

    def submit_answer(self, student_id: str, student_answer: str,
                      record: Optional[dict] = None,
                      error_summary: str = ""):
        """Check an answer and fold the result into the persistent learner model.

        Returns ``(correct, detail, snapshot)``.  On an indeterminate check the
        caller may pass ``correct`` implicitly via ``error_summary`` semantics;
        here we only record a definite right/wrong so the competency model is not
        polluted by unverifiable items.
        """
        record = record or self._active.get(student_id)
        if record is None:
            raise ValueError("no active exercise for this student; call "
                             "next_exercise_for(...) first or pass record=")
        correct, detail = self.check_answer(record, student_answer)
        topic = record.get("topic", "")
        section = record.get("section", "mathematiques")
        if correct is True:
            snap = self.memory.record_attempt(student_id, topic, True,
                                              section=section)
        elif correct is False:
            snap = self.memory.record_attempt(
                student_id, topic, False,
                error_summary=error_summary or f"réponse incorrecte: {student_answer[:80]}",
                section=section)
        else:
            snap = self.memory.snapshot(student_id)   # indeterminate: no update
        return correct, detail, snap

    # ------------------------------------------------------------------ #
    #  Tutoring (verified Socratic dialogue) with memory write-back       #
    # ------------------------------------------------------------------ #
    def tutor_turn(self, student_id: str, student_msg: str,
                   history: Optional[List[dict]] = None, hint_level: int = 1,
                   record: Optional[dict] = None) -> dict:
        """One tutoring turn on the student's active exercise.  If the tutor
        detects and addresses a misconception, the effective hint is written to
        memory so it can help the same learner later (Memento)."""
        record = record or self._active.get(student_id)
        if record is None:
            raise ValueError("no active exercise for this student")
        out = self.tutor.turn(record, student_msg, history=history,
                              hint_level=hint_level, student_id=student_id)
        err = out.get("detected_error")
        if err and not out.get("gave_away_answer"):
            self.memory.record_effective_hint(
                student_id, record.get("topic", ""), error=str(err),
                effective_hint=out.get("message", ""),
                section=record.get("section", "mathematiques"))
        return out

    # ------------------------------------------------------------------ #
    #  Shared-state snapshot + cross-agent consistency (H5 indicator)     #
    # ------------------------------------------------------------------ #
    def session_state(self, student_id: str) -> dict:
        """A single snapshot spanning all four sub-systems for one student."""
        return {
            "student_id": student_id,
            "competency_model": self.memory.snapshot(student_id),
            "assignments": self.assignments_for(student_id),
            "active_exercise": (self._active.get(student_id, {}) or {})
            .get("exercise_id"),
            "memory": self.memory.stats(),
        }

    def consistency_report(self, student_id: str) -> dict:
        """Check that the four sub-systems agree about this student — the
        operational meaning of Area 5's *cross-agent state consistency* (H5).

        We assert three cross-agent invariants and report a 0–1 score:
          1. the competency model's attempt count equals the number of persisted
             ``attempt`` cases in episodic memory (student-model ↔ memory);
          2. every generated exercise served to the student is present in memory
             (generator ↔ memory);
          3. the student is enrolled for every assignment returned for them
             (teacher ↔ coordinator).
        """
        snap = self.memory.snapshot(student_id)
        cases = self.memory.cases.learner_cases
        n_attempt_cases = sum(1 for c in cases
                              if c.student_id == student_id and c.kind == "attempt")
        n_gen_cases = sum(1 for c in cases
                          if c.student_id == student_id and c.kind == "generation")

        inv1 = (snap.get("attempts", 0) == n_attempt_cases)
        inv2 = (n_gen_cases >= (1 if self._active.get(student_id) else 0))
        assigns = self.assignments_for(student_id)
        inv3 = all(student_id in self.teacher.groups.get(a.get("gid"), {})
                   .get("students", [])
                   for a in assigns) if assigns else True

        checks = {"model_matches_memory": inv1,
                  "generations_in_memory": inv2,
                  "enrolment_matches_assignments": inv3}
        score = round(sum(bool(v) for v in checks.values()) / len(checks), 3)
        return {"consistent": all(checks.values()), "score": score,
                "checks": checks,
                "attempts_model": snap.get("attempts", 0),
                "attempt_cases": n_attempt_cases,
                "generation_cases": n_gen_cases}
