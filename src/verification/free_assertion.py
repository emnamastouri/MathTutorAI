"""Gate ``no_free_assertion`` and the trust tiers of a generated exercise.

In claims-by-construction mode every assertion must come from the verified catalogue.  The gate reads the RAW structured
output (before placeholders are substituted) and rejects:

  * an asserting sentence (Montrer que, Vérifier que, En déduire que, Justifier que, Show that, ...) without a valid
    placeholder, or whose remaining text still carries a relation (=, <, >, ≤, ≥, ≠) or a property word;
  * a placeholder that is unknown or not assertable (an answer of the skeleton);
  * a declarative sentence that states a relation or a property outside a definition, a task or a question.

Tiers: ``skeleton_verified`` (all hard gates of the classic stack), ``claims_covered`` (also: no free assertion and the
claims gate finds no false assertion in the rendered text), ``teacher_validated`` (accepted in the teacher queue).
"""
from __future__ import annotations

import re
from typing import Dict, List

from .claims import _CUE, _MATH, _NOT_ASSERTED, _TASK

PLACEHOLDER = re.compile(r"\{\s*(C\d+)\s*\}")
_TASK2 = re.compile(r"\b(?:[ée]crire|mettre|placer|repr[ée]senter|construire|compl[ée]ter|interpr[ée]ter|expliquer|comparer|"
                    r"lire|conjecturer|d[ée]duire|write|put|plot|place|represent|construct|complete|interpret|explain|compare|read|"
                    r"deduce)\b", re.I)
TIERS = ("skeleton_verified", "claims_covered", "teacher_validated")
_REL = re.compile(r"(?<![\\a-z])(=|<|>)|\\(?:leq?|geq?|leqslant|geqslant|neq|ne|lt|gt)(?![a-z])")
_PROP = re.compile(r"\b(asymptot\w*|tangent\w*|maximum|minimum|extremum|croissante|d[ée]croissante|increasing|decreasing|"
                   r"convexe|concave|convex|positive|n[ée]gative|negative|bijection|bijective|solutions?|coupe|intersects?|"
                   r"parall[èe]le|parallel|perpendiculaire|perpendicular|align[ée]s|collinear|rectangle|isoc[èe]le|isosceles|"
                   r"[ée]quilat[ée]ral|equilateral|continue|continuous|d[ée]rivable|differentiable|primitive|antiderivative|"
                   r"born[ée]e|bounded|converge\w*|monotone)\b", re.I)
_DEFN = re.compile(r"\b(soit|soient|on\s+consid[èe]re|on\s+pose|on\s+note|on\s+d[ée]finit|d[ée]finie?s?\s+(?:sur|par|pour)|"
                   r"on\s+donne|donn[ée]e?s?\s+par|let|consider|we\s+(?:set|define|denote)|defined\s+(?:on|by|for)|given\s+by|"
                   r"où|where)\b", re.I)


def _sentences(text: str) -> List[str]:
    flat = _MATH.sub(lambda m: " ⟦" + (next(g for g in m.groups() if g is not None)).replace("⟧", "") + "⟧ ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", flat) if s.strip()]


def _math_parts(s: str) -> List[str]:
    return re.findall(r"⟦(.*?)⟧", s, re.S)


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "").lower()


def gate_no_free_assertion(items: List[Dict], intro: str, catalogue: dict, skeleton_texts=()) -> dict:
    """``skeleton_texts``: the verified skeleton's own instruction and questions.  A sentence copied from them, or whose
    mathematics is all copied from them (givens restated in other words), is not a free assertion: the skeleton
    pipeline verified it."""
    by_id = {c["id"]: c for c in catalogue.get("claims", [])}
    problems = []
    sk_flat = _norm(" ".join(skeleton_texts))
    sk_math = {_norm(m) for t in skeleton_texts for m in _math_parts(" ".join(_sentences(t)))}

    def check(text: str, where: str, allow_definitions: bool):
        for s in _sentences(text):
            ids = PLACEHOLDER.findall(s)
            if not ids and sk_flat and (_norm(s.replace("⟦", "").replace("⟧", "")) in sk_flat.replace("\\(", "").replace(
                    "\\)", "") or (_math_parts(s) and all(_norm(m) in sk_math for m in _math_parts(s))
                                    and not _CUE.search(s))):
                continue                                           # verified skeleton text (or its givens)
            bare = PLACEHOLDER.sub(" ", s)
            for i in ids:
                if i not in by_id:
                    problems.append(f"{where}: unknown claim {{{i}}}")
                elif not by_id[i].get("assertable"):
                    problems.append(f"{where}: {{{i}}} is an answer of the exercise and cannot be asserted")
            asserting = bool(_CUE.search(bare)) and not _NOT_ASSERTED.search(bare)
            rel = any(_REL.search(m) for m in _math_parts(bare))
            prop = bool(_PROP.search(re.sub(r"⟦.*?⟧", " ", bare)))
            if asserting:
                if not ids:
                    problems.append(f"{where}: assertion without a verified claim: {s[:120]}")
                elif rel or (prop and not _TASK.search(bare)):
                    problems.append(f"{where}: assertion adds content beyond the cited claim: {s[:120]}")
                continue
            if _NOT_ASSERTED.search(bare) or _TASK.search(bare) or _TASK2.search(bare):
                continue                                           # a question or a task, not a statement of fact
            if allow_definitions and _DEFN.search(bare):
                continue
            if rel or prop:
                problems.append(f"{where}: declarative statement not covered by a claim: {s[:120]}")

    check(intro, "intro", allow_definitions=True)
    for it in items:
        check(it["raw"], f"Q{it['n']}", allow_definitions=True)
    return {"name": "no_free_assertion", "ok": not problems, "score": 1.0 if not problems else 0.0,
            "detail": {"problems": problems[:12], "n_problems": len(problems),
                       "claims_cited": sorted({i for it in items for i in it.get("claims", [])})}}


def tier_of(verdict: dict, nfa: dict = None) -> str:
    """Tier of an exercise accepted by the classic hard gates."""
    if not verdict.get("accepted"):
        return "rejected"
    claims = (verdict.get("gates") or {}).get("claims") or {}
    claims_ok = claims.get("ok", True) and not (claims.get("detail") or {}).get("problems")
    if nfa is not None and nfa.get("ok") and claims_ok:
        return "claims_covered"
    return "skeleton_verified"

