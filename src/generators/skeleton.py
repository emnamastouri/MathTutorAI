"""
STEP 2–3 of the brief: generate a **verified mathematical skeleton** and its
immutable **mathematical contract**, entirely before any LLM is involved (§8,
§9, §33).

The skeleton is produced by :class:`VerifiedGenerator` (core/), which
already runs the full gate stack (anti-tautology, SymPy symbolic verification,
independent numeric oracle, corpus novelty, sibling novelty, self-containment,
no figure-leak).  We do NOT re-implement that logic — we reuse it so the
original research code stays authoritative.

What this module adds on top:

*   a friendly **family** selector (§8 STEP 1),
*   removal of the numeric ``difficulty`` field from anything the hybrid layer
    exposes or records — replaced by ``niveau = "Bac"`` (§4, §24),
*   a machine-readable **skeleton** dict (§8) and a **mathematical_contract**
    (§12) carrying the immutable facts the LLM may never alter.
"""
from __future__ import annotations

import re
from typing import List, Optional

from .registry import Family, get_family, pin_generator


# --------------------------------------------------------------------------- #
#  Parse the numbered questions out of a verified instruction                 #
# --------------------------------------------------------------------------- #
_Q_SPLIT = re.compile(r"(?m)^\s*\d+\s*[\)\.\/]\s*")


def split_questions(instruction: str) -> List[str]:
    """Turn a multi-part instruction into a clean list of questions."""
    if not instruction:
        return []
    # find the first numbered item; everything before it is the object setup.
    m = re.search(r"(?m)^\s*1\s*[\)\.\/]", instruction)
    body = instruction[m.start():] if m else instruction
    parts = _Q_SPLIT.split(body)
    qs = [p.strip().replace("\n", " ").strip() for p in parts if p.strip()]
    # collapse internal whitespace
    return [re.sub(r"\s+", " ", q) for q in qs]


# --------------------------------------------------------------------------- #
#  Mathematical contract  (§12) — the immutable facts                        #
# --------------------------------------------------------------------------- #
def build_contract(ex: dict) -> dict:
    """Extract the immutable mathematical facts from a verified exercise.

    These are the things the LLM formulation is FORBIDDEN to change: the
    functions/objects, the machine-checkable claims, and the ground-truth
    final answer.  Post-LLM verification checks the final exercise against this.
    """
    checks = ex.get("checks", []) or []
    objects = []
    for c in checks:
        for k in ("function", "expr", "expression", "lhs"):
            if c.get(k):
                objects.append(str(c[k]))
    return {
        "final_answer": ex.get("final_answer", ""),
        # the checks ARE the contract: each is a machine-verifiable claim.
        "checks": checks,
        "objects": sorted(set(objects)),
        "params": ex.get("params", {}),
        # anchors that must survive verbatim in the LLM statement:
        "must_contain": _contract_anchors(ex),
    }


def _contract_anchors(ex: dict) -> List[str]:
    """Short, high-signal strings that MUST appear (verbatim) in the final
    statement — chiefly the defined function/objects.  Used by the post-LLM
    consistency gate to detect a silently changed function.

    The anchor is the *object-definition* math span (e.g. the LaTeX body of
    ``f(x) = ...``, a recurrence ``u_{n+1} = ...``, a complex ``z = ...``): the
    longest inline-math ``\\( ... \\)`` span that appears before the first
    numbered question.  This is general across families and survives verbatim
    when the LLM keeps the mathematics unchanged.
    """
    instr = ex.get("instruction", "")
    # restrict to the object-definition head (before question 1)
    m = re.search(r"(?m)^\s*1\s*[\)\.\/]", instr)
    head = instr[:m.start()] if m else instr
    spans = re.findall(r"\\\((.+?)\\\)", head, re.S)
    spans = [s.strip() for s in spans if len(s.strip()) >= 6]
    # the object definition is the longest such span (it carries the function)
    spans.sort(key=len, reverse=True)
    return spans[:2]


# --------------------------------------------------------------------------- #
#  Skeleton generation                                                        #
# --------------------------------------------------------------------------- #
def _strip_difficulty(ex: dict) -> dict:
    """§4/§24: the hybrid layer never carries a numeric difficulty."""
    ex.pop("difficulty", None)
    ex["niveau"] = "Bac"
    return ex


def generate_skeleton(family_slug: str, corpus_instructions: List[str],
                      seed: int = 0, novelty_threshold: float = 0.60,
                      sibling_threshold: float = 0.70,
                      use_oracle: bool = True,
                      avoid_texts: Optional[List[str]] = None,
                      max_resamples: int = 60,
                      section: str = "mathematiques") -> dict:
    """Return a verified skeleton dict, or a ``{"status": "EXHAUSTED"/"NO_TEMPLATE"}``.

    Guarantees on a returned skeleton (all inherited from the core gate
    stack): every SymPy check passes, the independent numeric oracle agrees, it
    is novel vs the corpus and vs same-batch siblings, and it is self-contained.
    """
    import verified_pipeline as vp

    fam: Family = get_family(family_slug)
    gen = vp.VerifiedGenerator(
        corpus_instructions, seed=seed,
        novelty_threshold=novelty_threshold, sibling_threshold=sibling_threshold,
        max_resamples=max_resamples, use_oracle=use_oracle,
        require_self_contained=True, diversify=True)

    # Pin the topic to this family's single generator, then run the full,
    # core pipeline.  NOTE: no `difficulty` argument is ever passed.
    with pin_generator(fam):
        ex = gen.generate(section, fam.topic, avoid_texts=avoid_texts or [])

    if ex.get("status") != "VERIFIED":
        ex["family"] = family_slug
        ex["gate_stats"] = dict(gen.stats)
        return ex

    ex = _strip_difficulty(ex)
    questions = split_questions(ex.get("instruction", ""))

    skeleton = {
        "status": "VERIFIED",
        "family": family_slug,
        "topic": ex.get("topic", fam.topic),
        "section": ex.get("section", "mathematiques"),
        "niveau": "Bac",
        "instruction": ex.get("instruction", ""),
        "questions": questions,
        "final_answer": ex.get("final_answer", ""),
        "checks": ex.get("checks", []),
        "params": ex.get("params", {}),
        "verify_report": ex.get("verify_report", {}),
        "oracle_report": ex.get("oracle_report", {}),
        "novelty": ex.get("novelty", {}),
        "self_contained": ex.get("self_contained", True),
        "source": "constructed",
    }
    skeleton["mathematical_contract"] = build_contract(ex)
    skeleton["gate_stats"] = dict(gen.stats)
    # sibling de-dup key (answer + params), reused by the batch loop
    skeleton["sibling_key"] = (ex.get("final_answer", "") + "|"
                               + repr(ex.get("params", {})))
    return skeleton
