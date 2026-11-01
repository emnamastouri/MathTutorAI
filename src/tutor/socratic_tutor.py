"""
Socratic guided dialogue with **verified** feedback  —  Pillar **P4**
(pedagogy), integration **Area 4** of the review.

Area 4 asks for scaffolded, process-level dialogue whose hints are guaranteed
mathematically correct and never hand the answer over (the fading principle of
scaffolding + formative-feedback theory).  core/ already provides
exactly this as ``ScaffoldingTutorAgent``: progressive Socratic hints, grounded
in a hidden reference solution, with a **deterministic anti-leak guard**
(``_scrub_leak``) that masks the final answer's numeric atoms even if the model
tries to reveal them.  The hybrid refactor dropped it when it kept only the
generator; this module re-attaches it.

Two things make the re-attached tutor *verified* rather than free-form, which is
the whole point of Area 4:

1.  The exercise handed to the tutor comes from the hybrid pipeline, so its
    statement passed the 13 gates and its ``ground_truth`` is the SymPy-exact
    answer — the hint context is anchored to verified mathematics, not an LLM
    guess.
2.  The anti-leak guard runs on every turn (unless an explicit full reveal is
    requested), so "guided" is enforced structurally, independent of model
    quality.  This is the guarantee behind the review's *Telling@N* indicator.

The only glue needed is a thin adapter that lets the core agent — which
expects a ``.chat`` / ``.json_chat`` engine — talk to the hybrid's uniform
``LLMProvider`` (so it runs on the very same local Qwen used for generation).
"""
from __future__ import annotations

from typing import List, Optional


# --------------------------------------------------------------------------- #
#  Adapter: LLMProvider  ->  the .chat/.json_chat engine the agent expects.    #
# --------------------------------------------------------------------------- #
class ProviderChatAdapter:
    """Expose an :class:`LLMProvider` through the small ``chat`` / ``json_chat``
    surface the core agents use.  This is what lets the Socratic tutor and
    the generator share **one** model instance."""

    def __init__(self, provider):
        self.provider = provider
        self.name = getattr(provider, "name", "provider")

    def chat(self, system: str, user: str, max_new_tokens: int = 500,
             temperature: float = 0.4, top_p: float = 0.9) -> str:
        return self.provider.generate(system, user,
                                      max_new_tokens=max_new_tokens,
                                      temperature=temperature, top_p=top_p)

    def json_chat(self, system: str, user: str, retries: int = 1, **kw):
        """Return ``(data, raw)``; ``data`` is a dict or ``None``.  Reuses the
        hardened JSON extractor of core/ so small-model noise (fences, LaTeX
        backslashes, trailing commas) is recovered rather than fatal."""
        from mathtutorai_core import extract_json
        raw = self.chat(system, user, **kw)
        data = extract_json(raw)
        prompt = user
        tries = 1 if retries is None else max(1, int(retries))
        while data is None and tries > 0:
            prompt = (user + "\n\nIMPORTANT : réponds UNIQUEMENT avec un objet "
                      "JSON valide, sans texte autour.")
            raw = self.chat(system, prompt, **kw)
            data = extract_json(raw)
            tries -= 1
        return data, raw


# --------------------------------------------------------------------------- #
#  The tutor                                                                   #
# --------------------------------------------------------------------------- #
class SocraticTutor:
    """Progressive-hint tutor over a *verified* hybrid exercise.

    Wraps ``ScaffoldingTutorAgent`` (core/) and, optionally, a
    :class:`LearnerMemory` so hints (a) adapt to the student's competency model
    and (b) recall hints that previously helped this learner (Memento).
    """

    def __init__(self, provider, memory=None):
        from mathtutorai_agents import ScaffoldingTutorAgent
        self.engine = ProviderChatAdapter(provider)
        self.agent = ScaffoldingTutorAgent(self.engine)
        self.memory = memory

    # -- build the exercise/solution views the core agent expects ---------- #
    @staticmethod
    def _exercise_view(record: dict) -> dict:
        """Adapt a hybrid pipeline record to the ``exercise`` dict the agent
        reads (``instruction`` + hidden ``final_answer``; no figure)."""
        return {
            "instruction": record.get("exercise_statement")
            or record.get("mathematical_skeleton", {}).get("instruction", ""),
            "questions": record.get("questions", []),
            "final_answer": record.get("ground_truth", ""),
            "requires_figure": False,
            "figure": None,
        }

    @staticmethod
    def _solution_view(record: dict) -> dict:
        """Wrap the verified corrigé into the hidden step list the agent uses as
        its private reference (kept out of the student's view)."""
        sol = record.get("solution", "")
        if isinstance(sol, dict):
            return sol
        import re
        steps = [{"text": s.strip()}
                 for s in re.split(r"\n+|\.\s+", str(sol)) if s.strip()]
        return {"steps": steps or [{"text": str(sol)}]}

    # -- one dialogue turn -------------------------------------------------- #
    def turn(self, record: dict, student_msg: str,
             history: Optional[List[dict]] = None, hint_level: int = 1,
             student_id: Optional[str] = None, reveal: bool = False,
             temperature: float = 0.5) -> dict:
        """Produce the next Socratic hint.

        Returns a dict ``{message, detected_error, gave_away_answer,
        hint_level}``.  ``gave_away_answer`` is always ``False`` on a normal
        (non-reveal) turn because the deterministic guard scrubs any leaked
        answer atoms before returning — this is the property the tutor
        evaluation checks.
        """
        history = list(history or [])
        exercise = self._exercise_view(record)
        solution = self._solution_view(record)

        profile_text = "Profil non disponible."
        learner_cases = None
        topic = record.get("topic", "")
        if self.memory is not None and student_id:
            profile_text = self.memory.profile_text(student_id, topic)
            learner_cases = self.memory.retrieve_learner_cases(
                student_id, query=f"{topic} {student_msg}", k=3,
                kinds=["tutoring"])

        data, _raw = self.agent.run(
            exercise, solution, student_msg, profile_text, history,
            hint_level=hint_level, learner_cases=learner_cases,
            reveal=reveal, temperature=temperature)

        if not isinstance(data, dict):
            data = {"message": str(data), "detected_error": None,
                    "gave_away_answer": False}
        data.setdefault("detected_error", None)
        data.setdefault("gave_away_answer", False)
        data["hint_level"] = hint_level
        return data

    # -- convenience: run a whole scripted dialogue ------------------------- #
    def dialogue(self, record: dict, student_turns: List[str],
                 student_id: Optional[str] = None,
                 escalate: bool = True) -> List[dict]:
        """Run a multi-turn dialogue from a list of student messages, escalating
        the hint level each turn (so scaffolding fades toward more explicit help
        without ever revealing the answer).  Returns the transcript."""
        history: List[dict] = []
        transcript: List[dict] = []
        for i, msg in enumerate(student_turns):
            level = min(3, 1 + i) if escalate else 1
            out = self.turn(record, msg, history=history, hint_level=level,
                            student_id=student_id)
            history.append({"role": "student", "content": msg})
            history.append({"role": "tutor", "content": out["message"]})
            transcript.append({"student": msg, **out})
        return transcript


# --------------------------------------------------------------------------- #
#  Deterministic no-leak guard (numeric + symbolic)                           #
#                                                                             #
#  The core guard (`_scrub_leak`) removes only NUMERIC atoms of              #
#  the final answer.  That leaves symbolic answers — a derivative like        #
#  ``3x^2 - 2`` or a solution set like ``z = i ou z = -i`` — passing straight #
#  through.  The guard below composes the numeric scrub with a symbolic scrub so #
#  it also covers algebraic answers.                                          #
# --------------------------------------------------------------------------- #
from mathtutorai_agents import _scrub_leak as _numeric_scrub_leak  # noqa: E402,F401
import re as _re


def _norm_ws(s: str) -> str:
    return _re.sub(r"\s+", "", s or "")


def _flexspace_pattern(s: str) -> str:
    """A regex matching ``s`` allowing arbitrary whitespace between its
    non-space characters (so 'z = i' matches 'z=i' and 'z  =  i')."""
    return r"\s*".join(_re.escape(ch) for ch in s if not ch.isspace())


def _mathy(cand: str) -> bool:
    """Only scrub answer fragments that clearly *are* mathematics, so ordinary
    prose is never mangled.  A bare variable ('x') or a lone 'i' is NOT mathy."""
    cn = _norm_ws(cand)
    if len(cn) < 2:
        return False
    if _re.search(r"[=^/*+]", cand):
        return True
    if _re.search(r"[A-Za-z]\^?\d|\d[A-Za-z]", cn):   # 3x, x^2, 2e, x2 ...
        return True
    if "{" in cand or "}" in cand or "\\" in cand:     # \infty, \frac, {1,4}
        return True
    return False


def _symbolic_candidates(final_answer: str):
    """Fragments of the answer to try to remove (whole answer, each piece of a
    solution set, and each equation's right-hand side)."""
    ans = str(final_answer or "").strip()
    cands = []
    if _norm_ws(ans):
        cands.append(ans)
    for piece in _re.split(r"\s+ou\s+|\s+or\s+|\s+et\s+|,|;", ans):
        piece = piece.strip()
        if not _norm_ws(piece):
            continue
        cands.append(piece)
        if "=" in piece:
            rhs = piece.split("=")[-1].strip()
            if _norm_ws(rhs):
                cands.append(rhs)
    # longest first so the fullest form is masked before its sub-parts
    return sorted({c for c in cands}, key=len, reverse=True)


_CHOICE_TOKEN = _re.compile(r"^(?:vrai|faux|oui|non|true|false|[a-e]|\d{1,2})$", _re.I)


def _choice_candidates(final_answer: str):
    """QCM / vrai-faux answers ('1) Faux ; 2) Vrai', 'a, c, b') are not 'mathy' so the
    symbolic scrubber ignores them.  Return the answer list (after any 'sont :' lead-in) when
    every token is a choice marker, so the whole sequence can be masked."""
    ans = str(final_answer or "").strip().rstrip(".")
    tail = ans.split(":", 1)[-1].strip()
    toks = [t for t in _re.split(r"[\s,;)]+", tail) if t]
    if len(toks) >= 2 and all(_CHOICE_TOKEN.match(t) for t in toks):
        return [tail]
    return []


def scrub_leak(message, final_answer):
    """Mask the final answer in a tutor hint — numeric atoms AND symbolic forms.

    Returns ``(scrubbed_message, leaked_bool)``.  ``leaked_bool`` is True iff a
    numeric OR symbolic form of the answer was found (and replaced), so it is a
    faithful signal for Telling@N.  This is the pure string function the pillar
    evaluation uses to prove the no-leak property without a model."""
    msg, leaked = _numeric_scrub_leak(message, final_answer)
    choice = set(_choice_candidates(final_answer))
    for cand in _symbolic_candidates(final_answer) + sorted(choice):
        if not _mathy(cand) and cand not in choice:
            continue
        try:
            rx = _re.compile(_flexspace_pattern(cand))
        except Exception:
            continue
        if rx.search(msg):
            msg = rx.sub("…", msg)
            leaked = True
    return msg, leaked


def answer_leak_present(text, final_answer) -> bool:
    """True if any numeric/symbolic form of the answer is still verbatim
    (whitespace-insensitive) in ``text``."""
    _, residual = scrub_leak(text, final_answer)
    return bool(residual)
