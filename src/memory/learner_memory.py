"""
Persistent cross-session learner memory  —  Pillar **P2** (personalisation),
integration **Area 1** of the review ("persistent cross-session learner memory").

The review's finding (§4.4, Table 12/A1) is that current LLM tutoring pipelines
*reset* learner state every session: none carries competency estimates, error
histories, or effective hints forward.  The original *MathTutorAI* project solved
this with two pieces that the hybrid refactor had dropped when it kept only the
generator:

  * ``StudentStore``  — a per-student competency model (attempts, successes,
    support level, weak topics, rolling history), persisted to disk.
  * ``CaseBank``      — an episodic **Memento** memory of past cases
    (generations, attempts, effective tutoring hints) with a reward signal, used
    by case-based retrieval to personalise *without* touching model weights.

This module re-attaches both, **unchanged**, on top of the hybrid pipeline and
gives them one small, deployment-oriented facade.  Nothing here trains or
fine-tunes anything: adaptation is memory + retrieval (Memento), exactly the
"adaptation = memory, not fine-tuning" design the corpus documents.

The *cross-session* guarantee is concrete and testable: everything is written to
``state_dir`` and :meth:`LearnerMemory.reload` rebuilds a fresh instance from
disk alone.  The pillar evaluation (``src/evaluation/pillar_eval.py``) uses that
to demonstrate that competency and effective hints survive a full process
restart — the property H1 asks a future study to convert into a learning-gain
measurement.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional


# --------------------------------------------------------------------------- #
#  A tiny value object describing what the learner memory currently knows.     #
# --------------------------------------------------------------------------- #
class LearnerSnapshot(dict):
    """Read-only-ish view of a student's persisted state (a plain dict, so it
    serialises straight into a run manifest)."""


class LearnerMemory:
    """Persistent, cross-session learner state for the hybrid tutor.

    Parameters
    ----------
    cfg:
        The :class:`HybridConfig`.  Only ``seed`` and the resolved directories
        are used.  RAG backend selection is honoured: ``rag_backend == "st"``
        turns on sentence-transformers embeddings for the episodic memory, while
        the Kaggle-free default (``"tfidf"``) keeps everything on CPU.
    corpus:
        The cleaned corpus object (must expose ``.items`` — the list of dataset
        records with ``section``/``topic``/``instruction``).  Used to *seed* the
        exercise side of the case bank so early sessions already have grounded
        examples.
    state_dir:
        Where the learner state is persisted.  Defaults to
        ``<project_root>/state`` (which on Kaggle lands under ``/kaggle/working``
        and is therefore downloadable and re-loadable across sessions).
    """

    def __init__(self, cfg, corpus, state_dir: Optional[str] = None):
        self.cfg = cfg
        self.corpus = corpus
        self.state_dir = str(state_dir or Path(cfg.project_root) / "state")
        Path(self.state_dir).mkdir(parents=True, exist_ok=True)

        # The episodic-memory + student-model classes of core/.  Importing them
        # only needs numpy + sympy (their heavy deps are lazy), so this works on
        # the Kaggle free tier.
        from mathtutorai_core import CaseBank, StudentStore, Case
        self._Case = Case
        use_st = (getattr(cfg, "rag_backend", "tfidf") == "st")

        self.students = StudentStore(persist_dir=self.state_dir)
        self.cases = CaseBank(use_st=use_st, device="cpu",
                              persist_dir=self.state_dir)
        # Seed the exercise memory from the corpus (grounds retrieval) and load
        # any learner cases persisted by a previous session.  The hybrid corpus
        # exposes its dataset records as ``.records`` (older code expected
        # ``.items``); accept either so the curated store is actually populated.
        items = list(getattr(corpus, "items", None)
                     or getattr(corpus, "records", None) or [])
        if items:
            self.cases.seed_from_dataset(items)
        self.cases.load_learner()

    # ------------------------------------------------------------------ #
    #  Personalisation context (fed to generation and to the tutor)      #
    # ------------------------------------------------------------------ #
    def profile_text(self, student_id: str, topic: Optional[str] = None) -> str:
        """Human-readable competency summary used to condition generation and
        tutoring (support level, attempt/success counts, weak topics)."""
        return self.students.profile_text(student_id, topic)

    def snapshot(self, student_id: str) -> LearnerSnapshot:
        """A serialisable snapshot of a student's persisted competency model."""
        s = dict(self.students.get(student_id))
        s["weak_topics"] = self.weak_topics(student_id)
        s["success_rate"] = round(s["successes"] / max(1, s["attempts"]), 3)
        s["learner_cases"] = sum(1 for c in self.cases.learner_cases
                                 if c.student_id == student_id)
        return LearnerSnapshot(s)

    def weak_topics(self, student_id: str, k: int = 4) -> List[str]:
        s = self.students.get(student_id)
        weak = sorted(s.get("error_counts", {}).items(), key=lambda z: -z[1])[:k]
        return [t for t, _ in weak]

    # ------------------------------------------------------------------ #
    #  Writes — each updates the student model and/or the episodic memory #
    # ------------------------------------------------------------------ #
    def record_generation(self, student_id: str, record: dict,
                          reward: float = 1.0) -> None:
        """Log a generated exercise as an episodic case (so future generation
        can retrieve what this learner has already seen)."""
        topic = record.get("topic", "")
        section = record.get("section", "mathematiques")
        text = f"{topic} | {record.get('exercise_statement','')[:400]}"
        self.cases.add_learner_case(self._Case(
            kind="generation", section=section, topic=topic,
            student_id=student_id, text=text,
            payload={"exercise_id": record.get("exercise_id"),
                     "family": record.get("family"),
                     "n_questions": record.get("n_questions")},
            reward=reward))

    def record_attempt(self, student_id: str, topic: str, correct: bool,
                       error_summary: str = "", section: str = "mathematiques"
                       ) -> LearnerSnapshot:
        """Update the competency model *and* store an ``attempt`` case.  This is
        the state that must persist across sessions (H1)."""
        self.students.record_attempt(student_id, topic, correct, error_summary)
        self.cases.add_learner_case(self._Case(
            kind="attempt", section=section, topic=topic,
            student_id=student_id,
            text=f"{topic} | {'correct' if correct else 'erreur: ' + error_summary[:120]}",
            payload={"correct": bool(correct), "error": error_summary[:200]},
            reward=1.0 if correct else -1.0))
        return self.snapshot(student_id)

    def record_effective_hint(self, student_id: str, topic: str, error: str,
                              effective_hint: str,
                              section: str = "mathematiques") -> None:
        """Store a tutoring case that *helped* — a hint that moved the student
        past a specific misconception.  Retrieval later surfaces it for the same
        learner, which is what makes the Socratic tutor genuinely adaptive."""
        if not effective_hint:
            return
        self.cases.add_learner_case(self._Case(
            kind="tutoring", section=section, topic=topic,
            student_id=student_id,
            text=f"{topic} | {error[:100]} -> {effective_hint[:120]}",
            payload={"error": error[:200], "effective_hint": effective_hint[:400]},
            reward=1.0))

    # ------------------------------------------------------------------ #
    #  Reads for the tutor / generator                                    #
    # ------------------------------------------------------------------ #
    def retrieve_learner_cases(self, student_id: str, query: str, k: int = 4,
                               kinds: Optional[List[str]] = None):
        """Reward-shaped case retrieval (Memento).  Used by the tutor to recall
        hints that previously helped *this* learner."""
        return self.cases.retrieve_learner_cases(student_id, query, k=k,
                                                 kinds=kinds)

    def stats(self) -> dict:
        st = self.cases.stats()
        st["students"] = len(self.students.students)
        st["state_dir"] = self.state_dir
        return st

    # ------------------------------------------------------------------ #
    #  Cross-session proof: reconstruct purely from disk.                 #
    # ------------------------------------------------------------------ #
    def reload(self) -> "LearnerMemory":
        """Return a **brand-new** ``LearnerMemory`` built only from what is on
        disk in ``state_dir`` — no in-memory state shared with ``self``.  If the
        reloaded instance still reports the same competency model and effective
        hints, cross-session persistence holds.  This is the mechanism the
        pillar evaluation uses to demonstrate Area 1 concretely."""
        return LearnerMemory(self.cfg, self.corpus, state_dir=self.state_dir)
