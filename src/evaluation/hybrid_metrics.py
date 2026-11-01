"""
Evaluation metrics for the hybrid architecture (§22).

These are the NEW metrics that assess the skeleton-first + LLM-formulation +
post-verification design.  They are *added* to — not a replacement for — the
evaluation metrics of core/.

Everything is computed from the generation records produced by
:class:`HybridBacGenerator`, so evaluation needs no LLM and runs on CPU.
"""
from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import List


def _acc(records):
    return [r for r in records if r.get("status") == "ACCEPTED"]


def _f(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(mean(xs), 4) if xs else None


def _median(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    m = len(xs) // 2
    return round((xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2), 4)


def _kernel_checks(record: dict):
    """How many questions of this exercise are actually re-run through the
    symbolic verifier (the 'verified kernel').  The remaining questions are
    LLM-authored scaffolding that the hard math gates do NOT certify."""
    vd = record.get("verification_detail", {}) or {}
    for g in (vd.get("gates", []) or []):
        if g.get("name") == "symbolic":
            return (g.get("detail", {}) or {}).get("n_checked")
    return None


def _kernel_coverage(record: dict):
    """Fraction of the questions POSED that lie inside the verified kernel."""
    nchk = _kernel_checks(record)
    nq = record.get("n_questions")
    if not nq or nchk is None:
        return None
    try:
        return min(1.0, float(nchk) / float(nq))
    except Exception:
        return None


def compute_metrics(records: List[dict], corpus_instructions: List[str]) -> dict:
    n = len(records)
    acc = _acc(records)
    n_acc = len(acc)

    # --- mathematical correctness (verified-correct / generated) ---------- #
    math_correct = sum(1 for r in acc
                       if r.get("symbolic_verification") == "VERIFIED")
    # --- verification pass rate + regeneration --------------------------- #
    attempts = [r.get("generation_attempts", 0) for r in records]
    regen = [r for r in records if r.get("generation_attempts", 1) > 1]

    # --- diversity of accepted statements (reuse core metric) ------------- #
    distinct2 = distinct4 = mean_pair_sim = None
    try:
        import verified_pipeline as vp
        stmts = [r["exercise_statement"] for r in acc if r.get("exercise_statement")]
        if len(stmts) >= 2:
            distinct2 = round(vp.distinct_n(stmts, 2), 4)
            distinct4 = round(vp.distinct_n(stmts, 4), 4)
            mean_pair_sim = round(vp.mean_pairwise_similarity(stmts), 4)
    except Exception:
        pass

    # --- verified-kernel coverage (fix a) -------------------------------- #
    # The symbolic/numeric gates certify only the constructed "kernel" of each
    # exercise (typically 1-3 questions); the LLM wraps additional Bac questions
    # around it that those hard gates do NOT check.  Report that coverage openly
    # so "mathematical correctness" is never mistaken for whole-exercise proof.
    cov = [c for c in (_kernel_coverage(r) for r in acc) if c is not None]
    kchk = [k for k in (_kernel_checks(r) for r in acc) if isinstance(k, (int, float))]
    nq_acc = [r.get("n_questions") for r in acc
              if isinstance(r.get("n_questions"), (int, float))]

    # --- rejection reasons histogram ------------------------------------- #
    reasons = Counter()
    for r in records:
        for a in r.get("attempts_log", []):
            rr = a.get("rejection_reason")
            if rr:
                for part in str(rr).split(";"):
                    reasons[part.strip()] += 1

    metrics = {
        "n_generated": n,
        "n_accepted": n_acc,
        # correctness / verification
        # acceptance_rate = share of generated exercises that survived every
        # HARD gate.
        "acceptance_rate": round(n_acc / n, 4) if n else 0.0,
        "mathematical_correctness": round(math_correct / n, 4) if n else 0.0,
        "verification_pass_rate": round(n_acc / n, 4) if n else 0.0,
        # --- verified-kernel coverage (see note below) ------------------- #
        "kernel_coverage_mean": _f(cov),
        "kernel_coverage_median": _median(cov),
        "unverified_question_rate": (round(1 - mean(cov), 4) if cov else None),
        "avg_kernel_checks": _f(kchk),
        "avg_questions_posed": _f(nq_acc),
        "ground_truth_agreement": round(
            sum(1 for r in acc
                if r.get("symbolic_verification") == "VERIFIED"
                and r.get("numerical_verification") in ("ORACLE_OK",
                                                        "ORACLE_SKIPPED"))
            / n_acc, 4) if n_acc else None,
        "symbolic_pass_rate_accepted": round(math_correct / n_acc, 4) if n_acc else None,
        # regeneration
        "avg_generation_attempts": _f(attempts),
        "regeneration_rate": round(len(regen) / n, 4) if n else 0.0,
        # novelty / similarity
        "avg_novelty_corpus_similarity": _f([r.get("novelty_score") for r in acc]),
        "avg_sibling_similarity": _f([r.get("sibling_similarity") for r in acc]),
        "distinct_2": distinct2,
        "distinct_4": distinct4,
        "mean_pairwise_similarity": mean_pair_sim,
        # self-containment / structure / richness
        "self_containment_rate": _f([r.get("self_containment_score") for r in acc]),
        "avg_bac_style_score": _f([r.get("bac_style_score") for r in acc]),
        "avg_length_score": _f([r.get("length_score") for r in acc]),
        "avg_n_questions": _f([r.get("n_questions") for r in acc]),
        "avg_n_words": _f([r.get("n_words") for r in acc]),
        # completeness: fraction of accepted with >=6 questions AND structure
        "exercise_completeness": round(
            sum(1 for r in acc
                if (r.get("n_questions") or 0) >= 6
                and (r.get("bac_style_score") or 0) >= 0.66) / n_acc, 4)
        if n_acc else None,
        # solution presence
        "solution_present_rate": round(
            sum(1 for r in acc if r.get("solution")) / n_acc, 4) if n_acc else None,
        "rejection_reasons": dict(reasons.most_common()),
        # --- how to read these numbers (fix a) --------------------------- #
        "_metric_notes": {
            "acceptance_rate": "share of generated exercises that passed every "
                               "HARD gate (renamed from 'mathematical_correctness').",
            "mathematical_correctness": "DEPRECATED alias of acceptance_rate; it "
                               "is an acceptance/verification rate, NOT a proof "
                               "that the whole exercise is correct.",
            "symbolic_pass_rate_accepted": "of the ACCEPTED exercises, share "
                               "whose verified kernel re-passes SymPy (=1.0 by "
                               "construction of the accept rule).",
            "kernel_coverage_mean": "mean fraction of the questions POSED that are "
                               "actually symbolically re-verified. The rest are "
                               "LLM-authored scaffolding certified only by the "
                               "softer heuristic gates (incl. closed_world sign "
                               "checks). Scope your correctness claim to this.",
            "unverified_question_rate": "1 - kernel_coverage_mean: the share of "
                               "posed questions outside the hard-verified kernel.",
        },
    }
    return metrics


def per_family(records: List[dict]) -> dict:
    """Acceptance + richness broken down by family."""
    by = {}
    fams = sorted({r.get("family", "?") for r in records})
    for fam in fams:
        rs = [r for r in records if r.get("family") == fam]
        acc = _acc(rs)
        by[fam] = {
            "n": len(rs),
            "accepted": len(acc),
            "accept_rate": round(len(acc) / len(rs), 3) if rs else 0.0,
            "avg_n_questions": _f([r.get("n_questions") for r in acc]),
            "avg_n_words": _f([r.get("n_words") for r in acc]),
        }
    return by

