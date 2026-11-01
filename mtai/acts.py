"""Deterministic dialogue-act classifier for tutor replies (MathDial labels: probing, focus, telling, generic).

These rules are independent of any model (a judge from the same model family as the tutor would not be independent),
reproducible, and applied identically to human teachers' replies and to the system's, so comparisons are like-for-like.  Their agreement with MathDial's human labels is measured, not assumed
(evaluation/scripts/component_benchmark.py).  The rules were fixed before that measurement and were not tuned on it.

Order of decision:
  telling  the reply reveals the answer value, states a result/correction ("the answer is", "the error is", "you should get")
           or shows a computation with a new result (a op b = c, c not in the problem or the student's message)
  focus    points at a specific quantity or step (look at / check / how many / what is ...) - with a number from the
           problem or the student's turn, or a focus cue
  probing  asks the student to explain or reflect (why / how did you / explain / tell me ...), or any other question
  generic  everything else (encouragement, small talk)
"""
from __future__ import annotations

import re

from .guard import leaks

_TELL = re.compile(r"\b(the (correct |right )?answer (is|should be|would be)|answer should be|you should (get|have)|it should be|"
                   r"the (error|mistake) is|the correct (way|calculation)|instead of|you need to (add|subtract|multiply|divide)|"
                   r"la (bonne )?r[ée]ponse (est|serait)|tu dois trouver|tu devrais trouver|l'erreur est|tu aurais d[ûu]|au lieu de|"
                   r"il faut (ajouter|soustraire|multiplier|diviser))\b", re.I)
_CALC = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*(?:x|×|\*|/|\+|-|÷|times|plus|minus|divided by)\s*(-?\d+(?:[.,]\d+)?)\s*(?:=|is|equals|gives|makes)\s*(-?\d+(?:[.,]\d+)?)", re.I)
_PROBE = re.compile(r"\b(why|how did you|how do you|how would you|how could you|explain|tell me|what did you|walk me through|"
                    r"describe|what makes you|are you sure|what do you think|pourquoi|comment as-tu|comment tu|comment pourrais|"
                    r"explique|dis-moi|qu'as-tu|peux-tu me dire|es-tu s[ûu]r|que penses-tu)\b", re.I)
_FOCUS = re.compile(r"\b(look at|look again|notice|check|re-?check|double-?check|consider|what is|what's|how many|how much|which|"
                    r"remember|think about|pay attention|focus on|regarde|remarque|v[ée]rifie|rev[ée]rifie|consid[èe]re|quel(?:le)? est|"
                    r"combien|rappelle-toi|pense [àa]|concentre-toi|observe)\b", re.I)
_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


def _nums(s):
    return {x.replace(",", ".") for x in _NUM.findall(s or "")}


def classify(reply: str, reference: str = "", problem: str = "", student: str = "") -> str:
    r = str(reply or "")
    if not r.strip():
        return "generic"
    if reference and leaks(r, reference, problem):
        return "telling"
    if _TELL.search(r):
        return "telling"
    known = _nums(problem) | _nums(student)
    for m in _CALC.finditer(r):
        if m.group(3).replace(",", ".") not in known:
            return "telling"
    question = "?" in r
    mentions_quantity = bool(_nums(r) & known)
    if _FOCUS.search(r) and (mentions_quantity or not _PROBE.search(r)):
        return "focus"
    if _PROBE.search(r):
        return "probing"
    if question:
        return "focus" if mentions_quantity else "probing"
    return "generic"
