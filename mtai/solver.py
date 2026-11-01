"""Reference answer for a FREE problem typed by the student (no verified skeleton exists).

Self-consistency: one greedy solution plus k-1 sampled ones; answers are grouped by mathematical equivalence (mtai.mathgrade)
and the majority group wins.  ``agreement`` = size of that group / k is reported to the student: with low agreement the app
says the reference is not certified.  This is how the tutor can work on English word problems (GSM8K, MathDial) and on any
pasted exercise, while the Baccalaureate mode keeps its SymPy-verified references.
"""
from __future__ import annotations

from typing import List

from .mathgrade import extract_answer, grade

SYS = {"en": "Solve the problem step by step and put the final answer within \\boxed{}.",
       "fr": "Résous le problème étape par étape et mets la réponse finale dans \\boxed{}."}


def solve_reference(provider, problem: str, lang: str = "en", k: int = 3, temperature: float = 0.7,
                    max_new_tokens: int = 900) -> dict:
    sols: List[dict] = []
    for i in range(max(1, k)):
        text = provider.generate(SYS.get(lang, SYS["en"]), problem, max_new_tokens=max_new_tokens,
                                 temperature=0.0 if i == 0 else temperature)
        sols.append({"text": text, "answer": extract_answer(text, "gsm8k")})
    groups: List[List[int]] = []
    for i, s in enumerate(sols):
        if s["answer"] is None:
            continue
        for g in groups:
            if grade(s["answer"], sols[g[0]]["answer"])[0]:
                g.append(i)
                break
        else:
            groups.append([i])
    if not groups:
        return {"answer": None, "agreement": 0.0, "solution": sols[0]["text"] if sols else "", "k": len(sols), "samples": sols}
    best = max(groups, key=lambda g: (len(g), -g[0]))
    return {"answer": sols[best[0]]["answer"], "agreement": round(len(best) / len(sols), 3),
            "solution": sols[best[0]]["text"], "k": len(sols), "samples": sols}
