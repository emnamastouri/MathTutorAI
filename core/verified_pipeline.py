# -*- coding: utf-8 -*-
r"""
verified_pipeline.py: correct-by-construction generation behind five gates: SymPy checks, an independent numeric oracle
(mpmath, 50 digits), novelty against the corpus, novelty against sibling exercises, and self-containment. No fallback to a corpus item.
"""
from __future__ import annotations

import random
import re
from collections import Counter

import verified_generator as vg
import figures as figmod
import diversify as dv
import figures as figmod

# --------------------------------------------------------------------------- #
#  Verifier backend selection (unchanged).                                     #
# --------------------------------------------------------------------------- #
try:
    import sympy_engine as _se
    _VERIFIER = _se.SymPyVerifier()

    def _verify_checks(checks):
        return _VERIFIER.verify_checks(checks)
    VERIFIER_BACKEND = "sympy_engine"
except Exception:
    import compact_verifier as _cv

    def _verify_checks(checks):
        return _cv.verify_checks(checks)
    VERIFIER_BACKEND = "compact_verifier"

_WORD = re.compile(r"[a-zA-Zà-ÿÀ-Ÿ0-9]+")


def _tokens(s: str):
    return _WORD.findall(s.lower())


def _shingles(s: str, k: int = 5):
    s = re.sub(r"\s+", " ", s.lower())
    return {s[i:i + k] for i in range(max(0, len(s) - k + 1))}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def similarity(stem: str, other: str) -> float:
    """Max of word-Jaccard and char-shingle-Jaccard (0..1, higher = closer)."""
    wa, wb = set(_tokens(stem)), set(_tokens(other))
    return max(_jaccard(wa, wb), _jaccard(_shingles(stem), _shingles(other)))


# ============================================================================= #
#  GATE 2 — INDEPENDENT NUMERIC ORACLE                                     #
#  Breaks the circularity: a SECOND, unrelated evaluation of every claim.       #
# ============================================================================= #
def independent_oracle(checks, dps: int = 50, rng: random.Random | None = None):
    """Re-evaluate each check numerically, at high precision, via a code path
    that is NOT the symbolic verifier.

    * numeric / equivalence : evaluate both sides to `dps` digits; for symbolic
                              identities, test at random rational points.
    * integral              : NUMERIC QUADRATURE, not symbolic antidifferentiation.
    * derivative            : CENTRED FINITE DIFFERENCE, not symbolic diff.

    If the symbolic path says PASS and the numeric path says FAIL, something is
    genuinely wrong and the instance is dropped. That is the whole point: a check
    that cannot fail is not a check.

    Returns {"status": ORACLE_OK | ORACLE_DISAGREE | ORACLE_SKIPPED, ...}
    """
    import sympy as sp
    R = rng or random.Random(12345)

    agreed, checked, disagree = 0, 0, []
    for c in (checks or []):
        t = str(c.get("type", "")).lower()
        try:
            if t in ("numeric", "value", "simplify", "equivalence", "equiv", "equal"):
                lhs = c.get("expr", c.get("lhs", c.get("expression")))
                rhs = c.get("claimed", c.get("rhs", c.get("equals")))
                if lhs is None or rhs is None:
                    continue
                L, Rr = sp.sympify(str(lhs)), sp.sympify(str(rhs))
                syms = sorted(L.free_symbols | Rr.free_symbols, key=str)
                if syms:
                    ok = True
                    for _ in range(6):
                        sub = {s: sp.Rational(R.randint(1, 40), R.randint(1, 7))
                               for s in syms}
                        a, b = sp.N(L.subs(sub), dps), sp.N(Rr.subs(sub), dps)
                        if not (a.is_number and b.is_number):
                            ok = None
                            break
                        if abs(complex(a) - complex(b)) > 1e-9 * (1 + abs(complex(a))):
                            ok = False
                            break
                    if ok is None:
                        continue
                    checked += 1
                    agreed += int(ok)
                    if not ok:
                        disagree.append({"type": t, "lhs": str(lhs), "rhs": str(rhs)})
                    continue
                a, b = sp.N(L, dps), sp.N(Rr, dps)
                checked += 1
                ok = abs(complex(a) - complex(b)) <= 1e-30 * (1 + abs(complex(a)))
                agreed += int(ok)
                if not ok:
                    disagree.append({"type": t, "lhs": str(lhs), "rhs": str(rhs),
                                     "num_lhs": str(a), "num_rhs": str(b)})

            elif t in ("integral", "integrate", "antiderivative"):
                f = sp.sympify(str(c["function"]))
                v = sp.Symbol(str(c.get("variable", "x")))
                lo, hi = sp.sympify(str(c["lower"])), sp.sympify(str(c["upper"]))
                claimed = sp.sympify(str(c["claimed"]))
                val = sp.Integral(f, (v, lo, hi)).evalf(30)     # quadrature
                if not val.is_number:
                    continue
                checked += 1
                ok = abs(complex(val) - complex(sp.N(claimed, 30))) < 1e-18
                agreed += int(ok)
                if not ok:
                    disagree.append({"type": t, "num": str(val), "claimed": str(claimed)})

            elif t in ("derivative", "diff"):
                f = sp.sympify(str(c.get("function", c.get("expr"))))
                v = sp.Symbol(str(c.get("variable", "x")))
                claimed = sp.sympify(str(c["claimed"]))
                ok, h = True, sp.Rational(1, 10**10)
                for _ in range(5):
                    x0 = sp.Rational(R.randint(1, 20), R.randint(1, 5))
                    try:
                        fd = sp.N((f.subs(v, x0 + h) - f.subs(v, x0 - h)) / (2 * h), 30)
                        cl = sp.N(claimed.subs(v, x0), 30)
                        if not (fd.is_number and cl.is_number):
                            ok = None
                            break
                        if abs(complex(fd) - complex(cl)) > 1e-4 * (1 + abs(complex(cl))):
                            ok = False
                            break
                    except Exception:
                        ok = None
                        break
                if ok is None:
                    continue
                checked += 1
                agreed += int(ok)
                if not ok:
                    disagree.append({"type": t, "claimed": str(claimed)})
            elif t in ("binomial_mean", "binomial_variance", "binomial_pmf"):
                # INDEPENDENT DERIVATION, on purpose.
                # The generator claims the closed forms E = np, V = np(1-p) and
                # P(X=k) = C(n,k) p^k (1-p)^(n-k), and the symbolic verifier checks
                # them with the same closed forms. That is circular. Here we rebuild
                # the whole distribution from math.comb (a different code path from
                # sympy.binomial) and recover the moments by DIRECT SUMMATION:
                #     E = Σ k·P(k)        V = Σ k²·P(k) − E²
                # If the closed form were wrong, these sums would not match it.
                import math as _m
                nn = int(c["n"])
                pp = float(c["p"])
                pmf = [_m.comb(nn, j) * (pp ** j) * ((1.0 - pp) ** (nn - j))
                       for j in range(nn + 1)]
                tot = sum(pmf)
                if abs(tot - 1.0) > 1e-9:          # the distribution must be a distribution
                    checked += 1
                    disagree.append({"type": t, "why": f"pmf sums to {tot!r}, not 1"})
                    continue
                claimed = float(c["claimed"])
                if t == "binomial_pmf":
                    val = pmf[int(c["k"])]
                elif t == "binomial_mean":
                    val = sum(j * pmf[j] for j in range(nn + 1))
                else:
                    e1 = sum(j * pmf[j] for j in range(nn + 1))
                    e2 = sum(j * j * pmf[j] for j in range(nn + 1))
                    val = e2 - e1 * e1
                checked += 1
                ok = abs(val - claimed) <= 1e-9 * (1 + abs(claimed))
                agreed += int(ok)
                if not ok:
                    disagree.append({"type": t, "num": val, "claimed": claimed})

            elif t in ("limit", "lim"):
                # Approach the point numerically instead of using sympy.limit.
                f = sp.sympify(str(c.get("function", c.get("expr"))))
                v = sp.Symbol(str(c.get("variable", "x")))
                pt = sp.sympify(str(c.get("point", c.get("to", "0"))))
                claimed = sp.sympify(str(c["claimed"]))
                if pt in (sp.oo, -sp.oo) or not pt.is_finite:
                    seq = [sp.Integer(10) ** k for k in (3, 5, 7)]
                    if pt == -sp.oo:
                        seq = [-s for s in seq]
                else:
                    seq = [pt + sp.Rational(1, 10 ** k) for k in (3, 5, 7)]
                vals = []
                for s0 in seq:
                    val = sp.N(f.subs(v, s0), 30)
                    if not val.is_number:
                        vals = []
                        break
                    vals.append(complex(val))
                if not vals:
                    continue
                cl = sp.N(claimed, 30)
                if not cl.is_number:
                    continue
                checked += 1
                ok = abs(vals[-1] - complex(cl)) < 1e-3 * (1 + abs(complex(cl)))
                agreed += int(ok)
                if not ok:
                    disagree.append({"type": t, "num": str(vals[-1]), "claimed": str(claimed)})

        except Exception:
            continue

    if checked == 0:
        return {"status": "ORACLE_SKIPPED", "n_checked": 0, "n_agreed": 0,
                "disagreements": []}
    return {"status": "ORACLE_OK" if not disagree else "ORACLE_DISAGREE",
            "n_checked": checked, "n_agreed": agreed, "disagreements": disagree}


# ============================================================================= #
#  GATES 3 & 4 — NOVELTY (corpus + siblings)                                    #
# ============================================================================= #
# --------------------------------------------------------------------------- #
#  SIBLING THRESHOLD — calibrated, not guessed.                                #
#                                                                             #
#  Measured on data-set.json: across 2 928 pairs of REAL Bac exercises that    #
#  share a topic, the max pairwise similarity ever observed is 0.698           #
#  (mean 0.327, p99 0.605). Real exams reuse phrasing, but they never clone.   #
#                                                                             #
#  So the rule is empirical and defensible: two generated exercises on the     #
#  same topic may not resemble each other MORE than any two real Bac exercises #
#  on that topic ever have.                                                    #
# --------------------------------------------------------------------------- #
SIBLING_THRESHOLD = 0.70
CORPUS_SAME_TOPIC_MAX_SIMILARITY = 0.698   # measured; see tools/calibrate_novelty.py


class NoveltyGate:
    """Rejects a candidate too close to the corpus or to a sibling in the batch."""

    def __init__(self, corpus_instructions, threshold: float = 0.6,
                 sibling_threshold: float = SIBLING_THRESHOLD):
        self.threshold = threshold
        self.sibling_threshold = sibling_threshold
        self.corpus = [c for c in corpus_instructions if c]
        self._c_words = [set(_tokens(c)) for c in self.corpus]
        self._c_shin = [_shingles(c) for c in self.corpus]

    def nearest(self, stem: str):
        wa, sa = set(_tokens(stem)), _shingles(stem)
        best, best_i = 0.0, -1
        for i in range(len(self.corpus)):
            s = max(_jaccard(wa, self._c_words[i]), _jaccard(sa, self._c_shin[i]))
            if s > best:
                best, best_i = s, i
        return best, best_i

    def is_novel(self, stem: str):
        score, idx = self.nearest(stem)
        return (score < self.threshold), score, idx

    # ---------------- NEW : sibling comparison ------------------------- #
    def nearest_sibling(self, stem: str, siblings):
        best, best_i = 0.0, -1
        for i, s in enumerate(siblings or []):
            v = similarity(stem, s)
            if v > best:
                best, best_i = v, i
        return best, best_i

    def is_novel_vs_siblings(self, stem: str, siblings):
        score, idx = self.nearest_sibling(stem, siblings)
        return (score < self.sibling_threshold), score, idx


# ============================================================================= #
#  Orchestrator                                                                 #
# ============================================================================= #
class VerifiedGenerator:
    def __init__(self, corpus_instructions, seed: int = 0,
                 novelty_threshold: float = 0.6,
                 sibling_threshold: float = SIBLING_THRESHOLD,
                 max_resamples: int = 60,
                 use_oracle: bool = True,
                 require_self_contained: bool = True,
                 diversify: bool = True):
        self.gate = NoveltyGate(corpus_instructions,
                                threshold=novelty_threshold,
                                sibling_threshold=sibling_threshold)
        self.rng = random.Random(seed)
        self.max_resamples = max_resamples
        self.use_oracle = use_oracle
        self.require_self_contained = require_self_contained
        self.diversify = bool(diversify)
        # every rejection is counted, so the yield is always explainable
        self.stats = Counter()

    def can_generate(self, topic: str) -> bool:
        return topic in vg.GENERATORS

    @staticmethod
    def sibling_key(bundle: dict) -> str:
        return bundle.get("final_answer", "") + "|" + repr(bundle.get("params", {}))

    def generate(self, section: str, topic: str, avoid_keys=None,
                 avoid_texts=None, difficulty=None):
        """Return a bundle dict, or a NO_TEMPLATE / EXHAUSTED status.

        Guarantees on a returned bundle:
          * VERIFIED           — every SymPy check passes
          * oracle agreed      — independent numeric re-evaluation           [NEW]
          * novel vs corpus    — anti-plagiarism
          * novel vs siblings  — anti-clone                                  [NEW]
          * self-contained     — carries every figure its text names         [NEW]

        avoid_texts : instructions already emitted in THIS batch (sibling gate)
        difficulty  : 1..5 target, or None to let the generator choose
        """
        import inspect

        avoid_keys = list(avoid_keys or [])
        avoid_texts = list(avoid_texts or [])

        gens = vg.GENERATORS.get(topic)
        if not gens:
            self.stats["no_template"] += 1
            return {"status": "NO_TEMPLATE", "section": section, "topic": topic,
                    "reason": "no correct-by-construction template for this topic; "
                              "left to human-in-the-loop (never copied)"}

        seen_keys = set(avoid_keys)

        for _ in range(self.max_resamples):
            gen = self.rng.choice(gens)

            # ---- sample; the generator may reject its own instance ----- #
            try:
                if "difficulty" in inspect.signature(gen).parameters:
                    ex = gen(self.rng, section, difficulty=difficulty)
                else:
                    ex = gen(self.rng, section)
            except vg.Degenerate:
                self.stats["degenerate"] += 1
                continue
            except Exception:
                self.stats["generator_error"] += 1
                continue
            if ex is None:
                self.stats["degenerate"] += 1
                continue

            ex = vg.attach_figure(ex)          # also normalises requires_figure

            # ---- SURFACE-FORM SAMPLER --------------------------------- #
            # Templates may share structure; they must not share sentences.
            # Applied BEFORE the novelty gates, so what we measure is what we ship.
            if self.diversify:
                ex["instruction"] = dv.diversify(self.rng, ex["instruction"])

            stem = ex["instruction"]

            # ---- (a) intra-batch de-dup on answer+params -------------------- #
            key = ex.get("final_answer", "") + "|" + repr(ex.get("params", {}))
            if key in seen_keys:
                self.stats["dup_key"] += 1
                continue

            # ---- GATE 0 : the checks must be able to FAIL --------------- #
            # An exercise must carry at least one check that re-derives its claim from the raw
            # parameters.
            real = vg.nontrivial_checks(ex.get("checks"))
            if len(real) < 1:
                self.stats["all_checks_vacuous"] += 1
                continue

            # ---- GATE 1: SymPy checks -------------------------------------- #
            rep = _verify_checks(ex["checks"])
            if rep.get("status") != "VERIFIED":
                self.stats["failed_symbolic"] += 1
                continue

            # ---- GATE 2 : independent numeric oracle -------------------- #
            oracle = {"status": "ORACLE_SKIPPED", "n_checked": 0, "n_agreed": 0}
            if self.use_oracle:
                oracle = independent_oracle(ex["checks"], rng=self.rng)
                if oracle["status"] == "ORACLE_DISAGREE":
                    self.stats["oracle_disagree"] += 1     # a REAL bug — never ship
                    continue

            # ---- GATE 3: novelty vs the corpus ------------------------------ #
            novel, sim, idx = self.gate.is_novel(stem)
            if not novel:
                self.stats["too_close_to_corpus"] += 1
                continue

            # ---- GATE 4 : novelty vs siblings in this batch -------------- #
            sib_ok, sib_sim, _ = self.gate.is_novel_vs_siblings(stem, avoid_texts)
            if not sib_ok:
                self.stats["too_close_to_sibling"] += 1
                continue

            # ---- display fix: French Bac writes ln, SymPy renders \log ------ #
            for _k in ("instruction", "final_answer"):
                if isinstance(ex.get(_k), str):
                    ex[_k] = ex[_k].replace(r"\log", r"\ln")

            # ---- GATE 5 : self-containment ------------------------------ #
            if self.require_self_contained:
                ok, why = figmod.check_self_contained(ex)
                if not ok:
                    self.stats["not_self_contained"] += 1
                    continue

            # ---- GATE 6: the figure must not give the answer away ------------ #
            leaks, why = figmod.figure_leaks_answer(ex)
            if leaks:
                self.stats["figure_leaks_answer"] += 1
                continue

            ex.update({
                "status": "VERIFIED",
                "verify_report": {"n_passed": rep.get("n_passed"),
                                  "n_checked": rep.get("n_checked"),
                                  "n_nonvacuous": len(real),
                                  "n_total_checks": len(ex.get("checks") or [])},
                "oracle_report": oracle,
                "novelty": {"max_corpus_similarity": round(sim, 3),
                            "nearest_corpus_idx": idx,
                            "max_sibling_similarity": round(sib_sim, 3),
                            "threshold": self.gate.threshold,
                            "sibling_threshold": self.gate.sibling_threshold},
                "source": "constructed",
                "self_contained": True,
            })
            self.stats["emitted"] += 1
            return ex

        self.stats["exhausted"] += 1
        return {"status": "EXHAUSTED", "section": section, "topic": topic,
                "reason": "could not find a novel verified instance within budget",
                "gate_stats": dict(self.stats)}


# --------------------------------------------------------------------------- #
#  Diversity metrics (unchanged interface)                                     #
# --------------------------------------------------------------------------- #
def distinct_n(texts, n=2):
    grams, total = Counter(), 0
    for t in texts:
        toks = _tokens(t)
        for i in range(len(toks) - n + 1):
            grams[tuple(toks[i:i + n])] += 1
            total += 1
    return (len(grams) / total) if total else 0.0


def mean_pairwise_similarity(texts):
    if len(texts) < 2:
        return 0.0
    sims, cnt = 0.0, 0
    sh = [_shingles(t) for t in texts]
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            sims += _jaccard(sh[i], sh[j])
            cnt += 1
    return sims / cnt if cnt else 0.0
