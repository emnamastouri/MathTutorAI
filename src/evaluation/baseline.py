"""
Baseline vs hybrid comparison (§15, §33).

Two baselines make the case for the hybrid design:

*   **LLM-only** — the model *invents* the exercise and its own answer with no
    verified skeleton and no contract (the "trust the LLM to invent maths and
    hope verification catches it" approach §33 warns against).  We run the SAME
    post-verification on it.  Because an invented exercise rarely ships a
    correct, machine-checkable claim, its verification pass rate collapses.

*   **Retrieval-only** — serve the nearest real corpus exercise.  It is correct
    (human-authored) but has ~zero novelty (it *is* the corpus), so it fails the
    novelty gate — i.e. it is plagiarism, which the whole project refuses.

The comparison shows the hybrid uniquely achieves *correct AND novel AND
Bac-structured*.
"""
from __future__ import annotations

from typing import List

from ..llm.formulate import load_prompt, _parse_json
from ..verification.post_llm import verify_final


def run_llm_only_baseline(provider, prompts_dir: str, corpus,
                          families: List[str], topic_of, cfg) -> List[dict]:
    """Generate one exercise per family with the LLM inventing everything, then
    run the same verification.  Returns records comparable to the hybrid ones."""
    system, user_tpl = load_prompt(prompts_dir, "baseline_generation.txt")
    records = []
    sibling_statements: List[str] = []
    for i, fam in enumerate(families):
        topic = topic_of(fam)
        user = user_tpl.format(topic=topic)
        raw = provider.generate(system, user)
        parsed = _parse_json(raw) or {}
        statement = str(parsed.get("exercise_statement", "")).strip()
        questions = [str(q) for q in (parsed.get("questions") or [])]
        # An invented "skeleton": whatever checks the LLM supplied (often none).
        skel = {
            "family": fam, "topic": topic, "niveau": "Bac",
            "instruction": statement,
            "questions": questions,
            "final_answer": str(parsed.get("final_answer", "")),
            "checks": parsed.get("checks", []) or [],
            "mathematical_contract": {"checks": parsed.get("checks", []) or [],
                                      "must_contain": [], "objects": []},
            "self_contained": True,
        }
        verdict = verify_final(
            statement, questions, skel, corpus.instructions,
            sibling_statements, profile="bac_standard",
            novelty_threshold=cfg.novelty_threshold,
            sibling_threshold=cfg.sibling_threshold)
        rec = {
            "exercise_id": f"BASE-{fam}-01", "family": fam, "topic": topic,
            "status": "ACCEPTED" if verdict["accepted"] else "REJECTED",
            "symbolic_verification":
                verdict["gates"].get("symbolic", {}).get("detail", {}).get("status", "n/a"),
            "numerical_verification":
                verdict["gates"].get("numeric", {}).get("detail", {}).get("status", "n/a"),
            "rejection_reason": verdict["rejection_reason"],
            "n_questions": verdict["gates"].get("length", {}).get("detail", {}).get("n_questions"),
            "generation_attempts": 1,
            "exercise_statement": statement,
        }
        records.append(rec)
        if rec["status"] == "ACCEPTED":
            sibling_statements.append(statement)
    return records


def compare(hybrid_records, llm_only_records, retrieval_records) -> dict:
    def _rate(recs):
        return round(sum(1 for r in recs if r.get("status") == "ACCEPTED")
                     / len(recs), 3) if recs else 0.0

    def _mathver(recs):
        n = len(recs)
        return round(sum(1 for r in recs
                         if r.get("symbolic_verification") == "VERIFIED") / n, 3) \
            if n else 0.0

    return {
        "hybrid": {
            "verification_pass_rate": _rate(hybrid_records),
            "machine_verified_rate": _mathver(hybrid_records),
            "note": "correct-by-construction + verified + novel + Bac-structured",
        },
        "llm_only": {
            "verification_pass_rate": _rate(llm_only_records),
            "machine_verified_rate": _mathver(llm_only_records),
            "note": "LLM invents maths; rarely machine-verifiable -> low pass rate",
        },
        "retrieval_only": {
            "verification_pass_rate": _rate(retrieval_records),
            "machine_verified_rate": 0.0,
            "note": "correct but copied verbatim -> fails novelty (plagiarism)",
        },
    }
