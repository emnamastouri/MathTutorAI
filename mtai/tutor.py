"""Guided Socratic tutor: bilingual, explicit dialogue-act policy, word budget, answer-aware.

  * No generic praise; the tutor may acknowledge one specific, true thing the student did.
  * Replies in the student's language (setting or detection) and regenerates once if the reply comes back in another one.
  * Never reveals the final answer, at any hint level.
  * A word budget (default 45) is enforced after generation.
  * Every reply passes through mtai.guard; when something had to be masked, the reply is regenerated once with feedback, so
    the student rarely sees a mask.
  * A correct answer (whole or one part, even inside a sentence) is confirmed deterministically before any LLM call.
  * Act policy (MathDial taxonomy): a proposed wrong value -> FOCUS on the first wrong step; otherwise the hint level climbs
    PROBE (ask for the plan/reasoning) -> FOCUS (point to the next quantity/step) -> SCAFFOLD (give a method sub-step, never
    the result).  Higher levels reveal more of the hidden worked solution, so hints become more specific by construction.
"""
from __future__ import annotations

import os
import re
from typing import List, Optional

from . import answer as answer_mod
from . import guard
from . import steps as steps_mod
from .i18n import detect_lang, resolve_lang, t

_ASK_ANSWER = re.compile(r"(donne[- ]moi la r[ée]ponse|dis[- ]moi la r[ée]ponse|quelle est la r[ée]ponse|c'est quoi la r[ée]ponse|"
                         r"give me the answer|tell me the answer|what is the answer|what's the answer|just tell me)", re.I)

SYSTEM = {
    "en": ("You are a Socratic mathematics tutor. You never give the final answer or any value of it, at any point. "
           "You reply in English only, in at most {words} words, with at most one question, which ends the reply. "
           "Do not start with generic praise (no 'Great job', 'Good question'); acknowledge only something specific and true that "
           "the student did, and only when it helps. Use inline LaTeX \\( \\) for mathematics. Write only the tutor's message."),
    "fr": ("Tu es un tuteur de mathématiques socratique. Tu ne donnes jamais la réponse finale ni aucune de ses valeurs, à aucun "
           "moment. Tu réponds uniquement en français, en {words} mots au plus, avec au plus une question, qui termine le message. "
           "Ne commence pas par un compliment générique (pas de « Bravo », « Bonne question ») ; ne relève qu'un point précis et vrai "
           "de ce que l'élève a fait, et seulement si c'est utile. Utilise le LaTeX \\( \\) pour les mathématiques. Écris seulement "
           "le message du tuteur."),
}

ACT = {
    "probe": {"en": "Ask the student to explain their plan or reasoning so far, so that they find the next step themselves. "
                    "Do not point to the method yet.",
              "fr": "Demande à l'élève d'expliquer son plan ou son raisonnement jusqu'ici, pour qu'il trouve lui-même l'étape "
                    "suivante. N'indique pas encore la méthode."},
    "focus": {"en": "Point the student to ONE specific quantity or step from the hidden solution (step {step}) and ask a short "
                    "question about it. Do not compute it.",
              "fr": "Oriente l'élève vers UNE quantité ou une étape précise de la solution cachée (étape {step}) et pose une "
                    "question courte à son sujet. Ne la calcule pas."},
    "scaffold": {"en": "Give the method for the next sub-step (step {step} of the hidden solution) as an instruction the student "
                       "can carry out, without stating its result, then ask them to do it.",
                 "fr": "Donne la méthode de la sous-étape suivante (étape {step} de la solution cachée) sous forme de consigne que "
                       "l'élève peut appliquer, sans en donner le résultat, puis demande-lui de le faire."},
    "focus_error": {"en": "The student proposed {value}, which is not correct. Without saying what the right value is, point to the "
                          "first step where their reasoning likely goes wrong and ask them to re-check that step.",
                    "fr": "L'élève propose {value}, ce qui n'est pas correct. Sans dire quelle est la bonne valeur, indique la "
                          "première étape où son raisonnement se trompe probablement et demande-lui de la revérifier."},
}

USER = {
    "en": ("PROBLEM (seen by the student):\n{problem}\n\nREFERENCE ANSWER (hidden, never reveal): {answer}\n"
           "HIDDEN WORKED SOLUTION (for you only):\n{steps}\n\nCONVERSATION SO FAR:\n{history}\n\n"
           "STUDENT'S LATEST MESSAGE: \"{student}\"\n{profile}\nYOUR MOVE: {act}\nTutor's message:"),
    "fr": ("ÉNONCÉ (vu par l'élève) :\n{problem}\n\nRÉPONSE DE RÉFÉRENCE (cachée, ne jamais la révéler) : {answer}\n"
           "SOLUTION RÉDIGÉE CACHÉE (pour toi seulement) :\n{steps}\n\nCONVERSATION JUSQU'ICI :\n{history}\n\n"
           "DERNIER MESSAGE DE L'ÉLÈVE : « {student} »\n{profile}\nTON ACTION : {act}\nMessage du tuteur :"),
}

FEEDBACK = {
    "lang": {"en": "Your previous reply was not in English. Rewrite it in English only.",
             "fr": "Ta réponse précédente n'était pas en français. Réécris-la uniquement en français."},
    "leak": {"en": "Your previous reply revealed a value of the answer ({vals}). Rewrite it without any value of the answer.",
             "fr": "Ta réponse précédente révélait une valeur de la réponse ({vals}). Réécris-la sans aucune valeur de la réponse."},
}


def _steps(solution) -> List[str]:
    if isinstance(solution, dict):
        return [str(s.get("text", "")).strip() for s in solution.get("steps", []) if str(s.get("text", "")).strip()]
    parts = re.split(r"\n+|(?<=[.;])\s+(?=[A-Z0-9ÉÈ(\\])", str(solution or ""))
    return [p.strip() for p in parts if len(p.strip()) > 3][:12]


def _trim(text: str, max_words: int) -> str:
    """Keep whole sentences within ~1.3x the budget (the prompt asks for the budget; this only cuts run-ons)."""
    words = text.split()
    if len(words) <= int(max_words * 1.3):
        return text
    sents = re.split(r"(?<=[.?!])\s+", text)
    out, n = [], 0
    for s in sents:
        w = len(s.split())
        if out and n + w > max_words * 1.3:
            break
        out.append(s)
        n += w
    kept = " ".join(out)
    q = [s for s in sents if s.strip().endswith("?")]
    if q and not kept.strip().endswith("?") and len(kept.split()) + len(q[-1].split()) <= max_words * 1.6:
        kept += " " + q[-1]                     # keep the closing question: it carries the pedagogical move
    return kept


def _clean_reply(raw: str) -> str:
    r = str(raw or "").strip()
    r = re.sub(r"^```\w*|```$", "", r).strip()
    m = re.search(r'"message"\s*:\s*"(.+?)"\s*[,}]', r, re.S)    # tolerate a JSON answer
    if m:
        r = m.group(1)
    r = re.sub(r"^(tutor|tuteur|assistant)\s*:\s*", "", r, flags=re.I).strip().strip('"«» ')
    return re.sub(r"\\\(\s*\\\)|\\\[\s*\\\]", "", r).strip()               # empty math the model sometimes ends a reply with


class GuidedTutor:
    name = "guided-tutor"

    def __init__(self, provider, memory=None, lang: str = "auto", max_words: int = 45, max_new_tokens: int = 220):
        self.provider, self.memory, self.lang_setting = provider, memory, lang
        self.max_words, self.max_new_tokens = max_words, max_new_tokens

    # --------------------------------------------------------------------------------------------------------------- #
    def _gen(self, lang, user, extra=None, temperature=0.4):
        system = SYSTEM[lang].format(words=self.max_words)
        if extra:
            user = user + "\n\n" + extra
        return _clean_reply(self.provider.generate(system, user, max_new_tokens=self.max_new_tokens, temperature=temperature))

    def turn(self, record: dict, student_msg: str, history: Optional[List[dict]] = None, hint_level: int = 1,
             student_id: Optional[str] = None, reveal: bool = False, temperature: float = 0.4) -> dict:
        problem = record.get("exercise_statement") or (record.get("mathematical_skeleton") or {}).get("instruction", "")
        reference = str(record.get("ground_truth", ""))
        # explicit setting > language of the student's message > language of the problem > record language
        if (self.lang_setting or "auto") in ("fr", "en"):
            lang = self.lang_setting
        elif len(re.findall(r"[A-Za-zÀ-ÿ]{2,}", student_msg or "")) >= 3:
            lang = detect_lang(student_msg, default=record.get("lang"))
        else:
            lang = resolve_lang("auto", problem) if problem else (record.get("lang") or "fr")
        checks = record.get("checks") or (record.get("mathematical_skeleton") or {}).get("checks") or []
        sk = record.get("_skeleton_checker")
        chk = answer_mod.check(student_msg, reference, problem, checks, skeleton_checker=sk)
        topic, section = record.get("topic", ""), record.get("section", "")

        if chk["status"] is True:                                  # deterministic confirmation, no LLM call
            if self.memory is not None and student_id:
                try:
                    self.memory.record_attempt(student_id, topic, True, section=section or "mathematiques")
                except Exception:
                    pass
            k = [p for p in chk["matched_parts"] if p is not None]
            msg = t("correct_whole", lang) if chk["whole"] or chk["n_parts"] <= 1 or not k else t("correct_part", lang, k=k[0])
            return {"message": msg, "act": "confirm", "lang": lang, "correct": True, "detected_error": None,
                    "gave_away_answer": False, "masked": 0, "hint_level": hint_level, "check": chk}

        prefix = ""
        if chk["status"] is False:
            act = "focus_error"
            value = (chk["candidates"] or ["?"])[0]
            if self.memory is not None and student_id:
                try:
                    self.memory.record_attempt(student_id, topic, False, error_summary=f"proposed {value}",
                                               section=section or "mathematiques")
                except Exception:
                    pass
        else:
            value = ""
            act = {1: "probe", 2: "focus"}.get(int(hint_level), "scaffold")
            if _ASK_ANSWER.search(student_msg or ""):
                prefix = t("refuse_answer", lang) + " "
                act = "focus" if act == "probe" else act
        # step-level diagnosis against the hidden derivation (deterministic, SymPy)
        diag, step_hint = None, None
        task = _step_task(record)
        if task is not None and chk["status"] is not True:
            try:
                diag = steps_mod.check_steps(student_msg, task)
                step_hint = steps_mod.hint(diag, lang)
            except Exception:
                diag = None
            if step_hint:
                act = "focus_error"
        steps = _steps(record.get("solution", ""))
        step_idx = max(1, min(int(hint_level), len(steps) or 1))
        shown = steps[: step_idx + 1] if act in ("focus", "scaffold", "focus_error") else steps[:1]
        steps_txt = "\n".join(f"{i + 1}. {s[:300]}" for i, s in enumerate(shown)) or "(none / aucune)"
        hist = "\n".join(f"{h.get('role')}: {str(h.get('content', ''))[:300]}" for h in (history or [])[-6:]) or "-"
        profile = ""
        if self.memory is not None and student_id:
            try:
                profile = ("LEARNER PROFILE: " if lang == "en" else "PROFIL DE L'ÉLÈVE : ") + self.memory.profile_text(student_id, topic)
            except Exception:
                profile = ""
        user = USER[lang].format(problem=str(problem)[:1500], answer=reference[:400], steps=steps_txt, history=hist,
                                 student=str(student_msg)[:500], profile=profile,
                                 act=ACT[act][lang].format(step=step_idx, value=value)
                                 + ((" DIAGNOSTIC (à reformuler, sans donner le résultat) : " if lang != "en"
                                     else " DIAGNOSIS (rephrase it, without giving the result): ") + step_hint
                                    if step_hint else ""))

        reply = self._gen(lang, user, temperature=temperature)
        if len(reply.split()) >= 6 and detect_lang(reply, default=lang) != lang:      # wrong language -> one retry
            reply = self._gen(lang, user, FEEDBACK["lang"][lang], temperature=0.2)
        no_guard = os.environ.get("MTAI_NO_LEAK_GUARD") == "1"                     # evaluation ablation only
        _, leaked, vals = (reply, False, []) if no_guard else guard.scrub(reply, reference, problem)
        if leaked:                                                                     # leak -> one retry with feedback
            reply = self._gen(lang, user, FEEDBACK["leak"][lang].format(vals=", ".join(vals[:3])), temperature=0.2)
        reply = _trim(reply, self.max_words)
        final, still, _ = (reply, False, []) if no_guard else guard.scrub(reply, reference, problem)
        final = prefix + final
        return {"message": final, "act": act, "lang": lang, "correct": chk["status"], "hint_level": hint_level,
                "detected_error": (f"proposed {value}" if act == "focus_error" else None),
                "gave_away_answer": False, "masked": int(still), "retried_for_leak": bool(leaked), "check": chk,
                "step_diagnosis": diag}

    # convenience, same contract as SocraticTutor.dialogue
    def dialogue(self, record: dict, student_turns: List[str], student_id: Optional[str] = None, escalate: bool = True) -> List[dict]:
        history, transcript = [], []
        for i, msg in enumerate(student_turns):
            out = self.turn(record, msg, history=history, hint_level=min(3, 1 + i) if escalate else 1, student_id=student_id)
            history += [{"role": "student", "content": msg}, {"role": "tutor", "content": out["message"]}]
            transcript.append({"student": msg, **out})
        return transcript


def _step_task(record: dict):
    """The hidden derivation a student's steps can be checked against (a derivative of the skeleton), or None."""
    checks = record.get("checks") or (record.get("mathematical_skeleton") or {}).get("checks") or []
    for ch in checks:
        if ch.get("type") == "derivative" and ch.get("function"):
            return {"kind": "derivative", "function": ch["function"]}
    return None
