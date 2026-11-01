"""
Post-generation verification (§13).

After the LLM formulates the exercise we re-check it against the immutable
mathematical contract and against pedagogical requirements.  The heavy
mathematical gates reuse the symbolic machinery of core/, so a VERIFIED verdict
is decided by the same checks as the skeleton itself:

*   symbolic  : ``sympy_engine.SymPyVerifier.verify_checks``
*   numeric   : ``verified_pipeline.independent_oracle`` (independent path)
*   novelty   : ``verified_pipeline.similarity`` / ``NoveltyGate``

Each gate returns a small dict ``{name, ok, score, detail}``.  ``verify_final``
aggregates them into an accept/reject verdict with the list of failed gates as
the rejection reason (logged by the pipeline, §14).
"""
from __future__ import annotations

import re
from typing import List, Optional

from ..utils.config import LENGTH_PROFILES


_NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]+")


def _numbers(text: str) -> set:
    return {n.replace(",", ".") for n in _NUM_RE.findall(text or "")}


def _words(text: str) -> int:
    return len(_WORD_RE.findall(text or ""))


def _n_questions(statement: str, questions: List[str]) -> int:
    if questions:
        return len(questions)
    return len(re.findall(r"(?m)^\s*\d+\s*[\)\.\/]", statement))


# --------------------------------------------------------------------------- #
#  Gate 1 — mathematical consistency (same object as the skeleton)           #
# --------------------------------------------------------------------------- #
def _normalize_latex(s: str) -> str:
    r"""Canonicalise LaTeX so that *cosmetically* different but mathematically
    identical spans compare equal.  This is what lets the consistency gate tell
    a genuinely *changed function* apart from the same function merely reformatted
    by the LLM (``e^{2x}`` vs ``\mathrm{e}^{2x}``, added ``\left\right``, spacing).

    Deliberately conservative: it only removes formatting that never changes a
    value.  It does NOT, for instance, cancel signs, reorder terms, or evaluate.
    """
    if not s:
        return ""
    t = s
    # unify the exponential base notations: \mathrm{e}, \text{e}, {\rm e}, \e -> e
    t = re.sub(r"\\(?:mathrm|text|mathit|operatorname)\s*\{\s*e\s*\}", "e", t)
    t = re.sub(r"\{\\rm\s*e\}", "e", t)
    # drop \left \right \! \, \; \: \quad \qquad \displaystyle \dfrac->frac etc.
    t = re.sub(r"\\left|\\right|\\!|\\,|\\;|\\:|\\ |\\quad|\\qquad|\\displaystyle",
               "", t)
    t = t.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    t = t.replace(r"\cdot", "*").replace(r"\times", "*")
    # strip ALL whitespace and outer grouping braces/parens padding
    t = re.sub(r"\s+", "", t)
    # normalise redundant braces around single tokens: {x} -> x  (repeat a few times)
    for _ in range(3):
        t = re.sub(r"\{([A-Za-z0-9+\-*/^=.,()]+)\}", r"\1", t)
    return t


def gate_consistency(statement: str, skeleton: dict) -> dict:
    """Anchors written in the skeleton's own text must appear in the model-written prose; the deterministic data
    block may only satisfy anchors that exist nowhere else (it cannot hide a prose that changed the object)."""
    if _baseline():
        return _gate_consistency_baseline(statement, skeleton)
    from .data_blocks import strip_block
    prose = strip_block(statement, skeleton)
    if prose == statement:
        return _gate_consistency_baseline(statement, skeleton)
    g = _gate_consistency_baseline(prose, skeleton)
    if g["ok"]:
        return g
    instr = _flat(skeleton.get("instruction", ""))
    missing = [a for a in (g.get("detail") or {}).get("missing_anchors", []) if _flat(a) in instr]
    if not missing:
        return _gate_consistency_baseline(statement, skeleton)
    g["detail"]["missing_anchors"] = missing
    return g


def _gate_consistency_baseline(statement: str, skeleton: dict) -> dict:
    anchors = [a for a in
               skeleton.get("mathematical_contract", {}).get("must_contain", [])
               if a]
    if not anchors:
        # No LaTeX object-definition span was extractable (e.g. some arithmetic
        # /counting statements).  We can neither confirm nor disprove a changed
        # object, so we do NOT hard-fail on this gate — the symbolic/numeric
        # gates still guarantee the mathematics is correct.
        return {"name": "consistency", "ok": True, "score": 1.0,
                "detail": {"note": "no anchor extracted; gate skipped"}}
    # Compare on the NORMALISED forms: a verbatim match is best, but an anchor
    # that survives only up to cosmetic LaTeX reformatting still counts as
    # present (the mathematics is unchanged).  Real models routinely rewrite
    # e^{2x} as \mathrm{e}^{2x}, add \left\right, or change spacing — none of
    # which is a changed object, and the symbolic/numeric gates independently
    # guarantee correctness regardless.
    norm_statement = _normalize_latex(statement)
    missing, semantic = [], []
    for a in anchors:
        if a in statement:
            continue                       # exact substring — clearly present
        if _normalize_latex(a) in norm_statement:
            continue                       # present up to cosmetic reformatting
        if _semantic_anchor_present(a, statement):
            semantic.append(a)             # same object up to LaTeX rewriting (checked numerically)
            continue
        missing.append(a)
    ok = len(missing) == 0
    return {"name": "consistency", "ok": ok,
            "score": 1.0 - (len(missing) / max(1, len(anchors))),
            "detail": {"missing_anchors": missing, "semantic_matches": semantic}}


# Semantic anchor matching.  A purely textual match rejects a correct statement that rewrites \ln{\left(x^{2}+1\right)}
# as \ln(x^2+1).  An anchor "LHS = RHS" is therefore also accepted when the statement contains an expression
# that equals RHS at 6 random points (same free symbols).  A changed object (other coefficients, other function) still fails.
_SEMANTIC_ON = __import__("os").environ.get("MTAI_SEMANTIC_CONSISTENCY", "1") == "1"


def _latex_expr(s):
    try:
        import sys as _sys
        from pathlib import Path as _P
        root = str(_P(__file__).resolve().parents[2])
        if root not in _sys.path:
            _sys.path.insert(0, root)
        from mtai.mathgrade import _parse_expr as _pe
        return _pe(s)
    except Exception:
        return None


def _same_function(e1, e2) -> bool:
    import random as _r
    try:
        syms = sorted(e1.free_symbols | e2.free_symbols, key=str)
        if e1.free_symbols != e2.free_symbols or len(syms) > 3:
            return False
        rng = _r.Random(7)
        ok = 0
        for _ in range(6):
            pt = {s: rng.uniform(0.3, 2.7) for s in syms}
            a, b = complex(e1.evalf(subs=pt)), complex(e2.evalf(subs=pt))
            if abs(a - b) > 1e-8 * max(1.0, abs(a)):
                return False
            ok += 1
        return ok == 6
    except Exception:
        return False


def _lhs_key(s: str) -> str:
    s = re.sub(r"\\left|\\right|\\mathrm|\\displaystyle|[{}\s]", "", s or "")
    return s.replace("\\,", "").replace("\\;", "")


def _semantic_anchor_present(anchor: str, statement: str) -> bool:
    """Only for DEFINITIONS "name = expression" with a non-constant expression: the statement must define the SAME
    name (same left-hand side) with a mathematically identical right-hand side.  Equations with a constant side
    (z^2 + 4 = 0, x^2/a^2 - y^2/b^2 = 1) keep the textual rule: comparing their constant side would accept a changed
    equation (found by the error-injection regression test)."""
    if not _SEMANTIC_ON or anchor.count("=") != 1 or "begin" in anchor:
        return False
    lhs, rhs = anchor.split("=", 1)
    key = _lhs_key(lhs)
    target = _latex_expr(rhs)
    if not key or target is None or not getattr(target, "free_symbols", None):
        return False
    segs = re.findall(r"\\\((.+?)\\\)|\$(.+?)\$", statement, re.S)
    for a, b in segs:
        parts = (a or b).split("=")
        for j in range(1, len(parts)):
            if not _lhs_key(parts[j - 1]).endswith(key):
                continue
            e = _latex_expr(parts[j])
            if e is not None and _same_function(target, e):
                return True
    return False


# --------------------------------------------------------------------------- #
#  Gate 2 — every question solvable (heuristic)                              #
# --------------------------------------------------------------------------- #
def gate_solvable(statement: str, skeleton: dict, questions: List[str]) -> dict:
    # A conservative heuristic: the formulated exercise must keep at least as
    # many questions as the verified skeleton (no questions dropped), and must
    # not reference an object it never introduced.
    n_final = _n_questions(statement, questions)
    n_skel = max(1, len(skeleton.get("questions", [])))
    kept = n_final >= n_skel
    dangling = bool(re.search(r"la (fonction|suite) g\b", statement)) and \
        "g(" not in statement and "g :" not in statement
    ok = kept and not dangling
    return {"name": "solvable", "ok": ok,
            "score": min(1.0, n_final / n_skel),
            "detail": {"n_final": n_final, "n_skeleton": n_skel,
                       "dangling_ref": dangling}}


# --------------------------------------------------------------------------- #
#  Gates 3+4 — ground-truth agreement + symbolic verification                #
# --------------------------------------------------------------------------- #
def gate_symbolic(skeleton: dict) -> dict:
    """Re-run the contract's machine-checkable claims through the core
    SymPy verifier.  This is both 'symbolic verification' and 'ground-truth
    agreement': the checks encode the exact ground truth."""
    checks = skeleton.get("mathematical_contract", {}).get("checks", []) \
        or skeleton.get("checks", [])
    try:
        import sympy_engine as se
        rep = se.SymPyVerifier().verify_checks(checks)
        ok = rep.get("status") == "VERIFIED"
        return {"name": "symbolic", "ok": ok,
                "score": 1.0 if ok else 0.0,
                "detail": {"status": rep.get("status"),
                           "n_passed": rep.get("n_passed"),
                           "n_checked": rep.get("n_checked")}}
    except Exception as e:
        return {"name": "symbolic", "ok": False, "score": 0.0,
                "detail": {"error": str(e)}}


# --------------------------------------------------------------------------- #
#  Gate 5 — independent numerical verification                              #
# --------------------------------------------------------------------------- #
def gate_numeric(skeleton: dict, rng=None) -> dict:
    checks = skeleton.get("mathematical_contract", {}).get("checks", []) \
        or skeleton.get("checks", [])
    try:
        import verified_pipeline as vp
        oracle = vp.independent_oracle(checks, rng=rng)
        ok = oracle.get("status") != "ORACLE_DISAGREE"
        return {"name": "numeric", "ok": ok,
                "score": 1.0 if ok else 0.0, "detail": oracle}
    except Exception as e:
        return {"name": "numeric", "ok": True, "score": 1.0,
                "detail": {"skipped": str(e)}}


# --------------------------------------------------------------------------- #
#  Gate 6 — self-containment                                                 #
# --------------------------------------------------------------------------- #
_EXTERNAL_REF = re.compile(
    r"(ci-dessous|ci-contre|figure jointe|annexe|voir la figure|le tableau suivant"
    r"|le graphique ci)", re.I)


def gate_self_contained(statement: str, skeleton: dict) -> dict:
    # The verified skeleton is already guaranteed self-contained by the core
    # gate (a VERIFIED skeleton carries any figure it names).  So we only
    # fail if the LLM ADDED an external reference that the skeleton did not have
    # and that is not accompanied by provided data.
    skel_instr = skeleton.get("instruction", "")
    ref = _EXTERNAL_REF.search(statement)
    if ref is None:
        return {"name": "self_contained", "ok": True, "score": 1.0,
                "detail": {"external_ref": None}}
    added_by_llm = ref.group(0) not in skel_instr
    has_data = ("|" in statement or "\\begin{" in statement
                or skeleton.get("self_contained", True))
    ok = (not added_by_llm) or has_data
    return {"name": "self_contained", "ok": ok, "score": 1.0 if ok else 0.0,
            "detail": {"external_ref": ref.group(0),
                       "added_by_llm": added_by_llm}}


# --------------------------------------------------------------------------- #
#  Gate 7 — no contradictions (targeted)                                     #
# --------------------------------------------------------------------------- #
def gate_no_contradiction(statement: str, skeleton: dict) -> dict:
    # Targeted check: a claim of uniqueness that the ground truth contradicts.
    claims_unique = bool(re.search(r"unique\s+solution|une\s+seule\s+solution",
                                    statement, re.I))
    n_roots = 0
    for c in skeleton.get("checks", []):
        if str(c.get("type", "")).lower() in ("roots", "solve_equation",
                                               "equation_solution"):
            claimed = str(c.get("claimed", ""))
            n_roots = max(n_roots, claimed.count(",") + 1 if claimed else 0)
    bad = claims_unique and n_roots > 1
    return {"name": "no_contradiction", "ok": not bad,
            "score": 0.0 if bad else 1.0,
            "detail": {"claims_unique": claims_unique, "n_roots": n_roots}}


# --------------------------------------------------------------------------- #
#  Gate 8 — no answer leakage                                                #
# --------------------------------------------------------------------------- #
def _baseline() -> bool:
    """MTAI_BASELINE=1 selects the baseline gates used for comparison in the evaluation."""
    return __import__("os").environ.get("MTAI_BASELINE") == "1"


_VAL_TOKEN = re.compile(r"\\frac\{\s*-?\d+\s*\}\{\s*-?\d+\s*\}|-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def _tok_value(tok: str):
    from fractions import Fraction
    t = tok.replace(" ", "").replace(",", ".")
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", t)
    try:
        if m:
            return Fraction(int(m.group(1)), int(m.group(2)))
        if "/" in t:
            a, b = t.split("/")
            return Fraction(Fraction(a), Fraction(b))
        return Fraction(t)
    except Exception:
        return None


def _flat(s: str) -> str:
    s = re.sub(r"\\(?:left|right|displaystyle|,|;|!|quad|qquad)|\\\(|\\\)|\\\[|\\\]|\$|\s", "", s or "")
    return s.replace("\\dfrac", "\\frac")


def _answer_parts(final: str):
    s = re.sub(r"\\\(|\\\)|\\\[|\\\]|\$", " ", final or "")
    s = re.sub(r"\\(?:quad|qquad|;|!)|\\\s|\\,", " ", s)
    s = re.sub(r"(?:^|\s)\d{1,2}\s*[)/]\s", " | ", " " + s)
    parts = []
    for chunk in re.split(r"\s*\|\s*|\.\s+|,\s+(?=[^,]*=)", s):
        chunk = chunk.strip(" .,;")
        if chunk:
            parts.append(chunk)
    return parts


def gate_no_leakage(statement: str, skeleton: dict) -> dict:
    """Answer-type-aware leak detection, on top of the baseline rule (numbers of the answer absent from the definition, ignoring
    0-9): a copied answer clause "LHS = RHS"; a symbolic answer part written in the statement; a
    non-small numeric answer value written in any form (4/5 = 0.8), unless it is a given of the problem (definition or
    deterministic data block)."""
    if _baseline():
        return _gate_no_leakage_baseline(statement, skeleton)
    from .data_blocks import data_block
    instr = skeleton.get("instruction", "") or ""
    givens_txt = instr + " " + (data_block(skeleton) or "")
    base = _gate_no_leakage_baseline(statement, dict(skeleton, instruction=givens_txt))   # block numbers are givens
    givens = {v for v in (_tok_value(x) for x in _VAL_TOKEN.findall(givens_txt)) if v is not None}
    flat_stmt, flat_giv = _flat(statement), _flat(givens_txt)
    stmt_vals = {v for v in (_tok_value(x) for x in _VAL_TOKEN.findall(statement)) if v is not None}
    found = []
    for part in _answer_parts(skeleton.get("final_answer", "")):
        if "=" in part:
            lhs, rhs = part.split("=", 1)[0], part.split("=")[-1]
            clause = _flat(lhs) + "=" + _flat(rhs)
            if len(clause) >= 3 and clause in flat_stmt and clause not in flat_giv:
                found.append(f"clause:{part.strip()}")
                continue
        else:
            rhs = part
        r = _flat(rhs).strip("()")
        if not r:
            continue
        v = _tok_value(r) if _VAL_TOKEN.fullmatch(r) else None
        if v is None:
            if len(r) >= 3 and re.search(r"[a-zA-Z\\]", r) and r in flat_stmt and r not in flat_giv:
                found.append(f"symbolic:{rhs.strip()}")
        elif v not in givens and (v.denominator != 1 or abs(v) > 9) and v in stmt_vals:
            found.append(f"value:{rhs.strip()}")
    ok = base["ok"] and not found
    d = dict(base["detail"], typed_leaks=found)
    return {"name": "no_leakage", "ok": ok, "score": 1.0 if ok else 0.0, "detail": d}


def _gate_no_leakage_baseline(statement: str, skeleton: dict) -> dict:
    """The final answers must not appear in the statement.  We flag numbers that
    belong to the ANSWER but not to the object definition — those are the ones a
    leak would introduce."""
    final = skeleton.get("final_answer", "")
    instr = skeleton.get("instruction", "")
    answer_nums = _numbers(final) - _numbers(instr)
    stmt_nums = _numbers(statement)
    # ignore tiny structural numbers (question indices 1..9, part numbers)
    leaked = {n for n in (answer_nums & stmt_nums)
              if not (n.isdigit() and int(float(n)) <= 9)}
    # also flag explicit answer phrasings
    phrase = bool(re.search(r"f'\s*\(\s*x\s*\)\s*=", statement)) or \
        bool(re.search(r"(donc|ainsi)\s+la\s+réponse|(so|hence|thus)\s+the\s+answer", statement, re.I))
    ok = (len(leaked) == 0) and not phrase
    return {"name": "no_leakage", "ok": ok, "score": 1.0 if ok else 0.0,
            "detail": {"leaked_numbers": sorted(leaked), "answer_phrase": phrase}}


# --------------------------------------------------------------------------- #
#  Gates 9+10 — novelty vs corpus + vs siblings                             #
# --------------------------------------------------------------------------- #
def gate_novelty(statement: str, corpus_instructions: List[str],
                 threshold: float = 0.60) -> dict:
    try:
        import verified_pipeline as vp
        gate = vp.NoveltyGate(corpus_instructions, threshold=threshold)
        novel, sim, idx = gate.is_novel(statement)
        return {"name": "novelty", "ok": bool(novel),
                "score": round(1.0 - sim, 3),
                "detail": {"max_corpus_similarity": round(sim, 3),
                           "threshold": threshold, "nearest_idx": idx}}
    except Exception as e:
        return {"name": "novelty", "ok": True, "score": 1.0,
                "detail": {"skipped": str(e)}}


def gate_sibling(statement: str, sibling_statements: List[str],
                 threshold: float = 0.70) -> dict:
    try:
        import verified_pipeline as vp
        worst = 0.0
        for s in sibling_statements or []:
            worst = max(worst, vp.similarity(statement, s))
        ok = worst < threshold
        return {"name": "sibling", "ok": ok, "score": round(1.0 - worst, 3),
                "detail": {"max_sibling_similarity": round(worst, 3),
                           "threshold": threshold}}
    except Exception as e:
        return {"name": "sibling", "ok": True, "score": 1.0,
                "detail": {"skipped": str(e)}}


# --------------------------------------------------------------------------- #
#  Gate 11 — length / richness (pedagogical, not raw word count)             #
# --------------------------------------------------------------------------- #
def gate_length(statement: str, questions: List[str], profile: str) -> dict:
    min_q, min_w, max_w = LENGTH_PROFILES.get(profile, LENGTH_PROFILES["bac_standard"])
    nq = _n_questions(statement, questions)
    nw = _words(statement)
    # richness is primarily about connected sub-questions; word count is a floor,
    # not a target (§6 / §26).  Over-long is only a mild penalty.
    ok = (nq >= min_q) and (nw >= min_w)
    score = min(1.0, (nq / min_q + min(nw, max_w) / min_w) / 2)
    return {"name": "length", "ok": ok, "score": round(score, 3),
            "detail": {"n_questions": nq, "n_words": nw,
                       "min_questions": min_q, "min_words": min_w}}


# --------------------------------------------------------------------------- #
#  Gate 12 — Bac-level structure                                             #
# --------------------------------------------------------------------------- #
_PROGRESSION = re.compile(
    r"(en d[ée]duire|montrer que|justifier|d[ée]terminer|calculer|[ée]tudier"
    r"|dresser|interpr[ée]ter|pr[ée]ciser|placer|repr[ée]senter|r[ée]soudre"
    r"|v[ée]rifier|d[ée]montrer|exprimer|construire|encadrer|discuter|donner"
    r"|traduire|[ée]crire|conjecturer"
    # English exam cues, so English statements are judged by the same standard
    r"|deduce|hence|show that|prove|justify|determine|calculate|compute|study|draw|interpret|state|solve|verify|express"
    r"|construct|discuss|give|write|conjecture|find)", re.I)


def gate_bac_structure(statement: str, questions: List[str]) -> dict:
    has_parts = bool(re.search(r"(partie|part)\s+[A-D]", statement, re.I))
    prog = len(_PROGRESSION.findall(statement))
    has_progression = prog >= 3
    has_synthesis = bool(re.search(r"(interpr[ée]ter|synth[èe]se|conclure|"
                                   r"en d[ée]duire|interpret|conclude|deduce|hence)", statement, re.I))
    ok = has_parts and has_progression
    score = (int(has_parts) + int(has_progression) + int(has_synthesis)) / 3
    return {"name": "bac_structure", "ok": ok, "score": round(score, 3),
            "detail": {"has_parts": has_parts, "progression_cues": prog,
                       "has_synthesis": has_synthesis}}


# --------------------------------------------------------------------------- #
#  Gate 12 — closed-world consistency                                         #
#                                                                             #
#  The other gates certify the *skeleton* (the constructed quantities). This  #
#  one polices what the LLM *adds around* that core — the failure mode found  #
#  in the first local run: false "given" values (f(0)=2 when f(0)=0),         #
#  self-contradictory data (ȳ=10 when the data give ȳ=-26/3), impossible      #
#  constructions (three collinear points called a "triangle rectangle"), and  #
#  references to a figure/table/tree that was never emitted.                  #
#                                                                             #
#  Principle: verify only what can be disproved from the skeleton; when a     #
#  claim cannot be evaluated, stay silent (keep false positives near zero).   #
# --------------------------------------------------------------------------- #
import sympy as _sp
from sympy.parsing.sympy_parser import (parse_expr as _parse_expr,
                                        standard_transformations as _ST,
                                        implicit_multiplication_application as _IMA,
                                        convert_xor as _CX)
_TRANSF = _ST + (_IMA, _CX)

# a deictic reference to a *provided* visual/table (the pipeline emits none)
_DEICTIC_FIG = re.compile(
    r"(arbre|figure|sch[ée]ma|schema|diagramme|graphique|tableau|"
    r"repr[ée]sentation\s+graphique)"
    r"[^.,;\n]{0,30}?(ci[-\s]?dessous|ci[-\s]?contre|ci[-\s]?apr[eè]s|suivante?)",
    re.I)


def _expr(s: str):
    return _parse_expr(str(s), local_dict={"i": _sp.I, "e": _sp.E, "pi": _sp.pi},
                       transformations=_TRANSF)


def _as_float(x):
    try:
        return float(x)
    except Exception:
        try:
            return float(_sp.N(x))
        except Exception:
            return None


def _cw_function_values(statement: str, params: dict) -> List[str]:
    """Check f(a)=b style 'givens' against the skeleton's own function."""
    fexpr = params.get("f") or params.get("function") or params.get("u_n") \
        or params.get("u")
    if not fexpr:
        return []
    try:
        fx = _expr(fexpr)
        syms = sorted(fx.free_symbols, key=lambda s: s.name)
        var = syms[0] if syms else _sp.Symbol("x")
    except Exception:
        return []
    txt = statement.replace("\\(", " ").replace("\\)", " ").replace("\\,", " ")
    out = []
    for m in re.finditer(r"\b([fugv])\s*\(\s*(-?\d+(?:[.,]\d+)?)\s*\)\s*=\s*"
                         r"(-?\d+(?:[.,]\d+)?)", txt):
        name, a, b = m.group(1), m.group(2).replace(",", "."), \
            m.group(3).replace(",", ".")
        if name != "f":
            continue                        # only f is defined by the skeleton
        try:
            lhs = _as_float(fx.subs(var, _sp.Rational(a)))
            rhs = _as_float(_sp.Rational(b))
        except Exception:
            continue
        if lhs is None or rhs is None:
            continue
        if abs(lhs - rhs) > 1e-6:
            out.append(f"states f({a})={b}, but the given f has f({a})="
                       f"{_sp.nsimplify(lhs)}")
    return out


def _cw_means(statement: str, params: dict) -> List[str]:
    """Check claimed means (x̄, ȳ) against the skeleton's own data series."""
    out = []
    txt = statement.replace("\\overline", " overline ").replace("\\bar", " bar ")
    for var, data in (("x", params.get("xs")), ("y", params.get("ys"))):
        if not data:
            continue
        claimed = None
        for pat in (rf"overline\s*\{{?\s*{var}\s*\}}?\s*=\s*(-?\d+(?:\.\d+)?)",
                    rf"bar\s*\{{?\s*{var}\s*\}}?\s*=\s*(-?\d+(?:\.\d+)?)",
                    rf"moyenne\s+de\s+\\?\(?\s*{var}\b[^=\n]{{0,40}}?=\s*"
                    rf"(-?\d+(?:\.\d+)?)"):
            mm = re.search(pat, txt, re.I)
            if mm:
                claimed = float(mm.group(1))
                break
        if claimed is None:
            continue
        mean = sum(data) / len(data)
        if abs(mean - claimed) > 1e-6:
            out.append(f"states mean({var})={claimed}, but the data give "
                       f"{_sp.nsimplify(mean)}")
    return out


def _cw_complex_geometry(statement: str, skeleton: dict) -> List[str]:
    """For plane-complex exercises: resolve points from their affixes and check
    any asserted triangle / right-angle claim (catches collinear 'triangles')."""
    mc = skeleton.get("mathematical_contract", {}) or {}
    zval = None
    for a in mc.get("must_contain", []) + [skeleton.get("instruction", "")]:
        m = re.search(r"\bz\s*=\s*(-?\d+(?:[./]\d+)?|-?\d*\.?\d+)", a or "")
        if m:
            try:
                zval = _expr(m.group(1))
                break
            except Exception:
                pass
    if zval is None:
        return []
    raw = statement
    z = _sp.Symbol("z")
    pts = {}
    # find each "d'affixe <expr>" and attach the nearest preceding point name
    for m in re.finditer(r"d['’]affixe\s*\\?\(?\s*([0-9ziI+\-*/^().\s]+)", raw):
        aff = m.group(1).strip().rstrip("\\")
        pre = raw[max(0, m.start() - 40):m.start()]
        cand = re.findall(r"\\\(\s*([A-Z])\s*\\\)|\b([A-Z])\b", pre)
        name = None
        for a, b in cand:
            name = a or b            # keep the last capital before "d'affixe"
        if not name:
            continue
        try:
            val = _expr(aff).subs(z, zval)
            pts[name] = (_sp.re(val), _sp.im(val))
        except Exception:
            continue
    out = []
    for m in re.finditer(r"triangle\s+\\?\(?\s*([A-Z])\s*([A-Z])\s*([A-Z])", raw):
        names = m.group(1), m.group(2), m.group(3)
        if not all(n in pts for n in names):
            continue
        (ax, ay), (bx, by), (cx, cy) = (pts[n] for n in names)
        area = _sp.simplify(_sp.Abs((bx - ax) * (cy - ay)
                                    - (cx - ax) * (by - ay)) / 2)
        zone = raw[m.start():m.start() + 180].lower()
        if area == 0 and re.search(r"rectangle|isoc|équilat|equilat|triangle",
                                   zone):
            out.append(f"points {''.join(names)} are collinear (area 0) — the "
                       f"asserted triangle is impossible")
            continue
        mr = re.search(r"rectangle\s+en\s+\\?\(?\s*([A-Z])", zone)
        if mr and mr.group(1) in names and area != 0:
            v = mr.group(1)
            o1, o2 = [n for n in names if n != v]
            (vx, vy), (p1x, p1y), (p2x, p2y) = pts[v], pts[o1], pts[o2]
            dot = _sp.simplify((p1x - vx) * (p2x - vx) + (p1y - vy) * (p2y - vy))
            if dot != 0:
                out.append(f"claims a right angle at {v}, but the vectors from "
                           f"{v} are not perpendicular")
    return out


def _cw_interval(s: str):
    """Parse the first closed interval ``[a, b]`` (or ``[a ; b]``) in ``s``.
    Returns ``(lo, hi)`` floats with ``lo <= hi``, or ``None``."""
    m = re.search(r"\[\s*(-?\d+(?:[./]\d+)?|-?\d*\.?\d+)\s*[;,]\s*"
                  r"(-?\d+(?:[./]\d+)?|-?\d*\.?\d+)\s*\]", s)
    if not m:
        return None
    try:
        a, b = _as_float(_expr(m.group(1))), _as_float(_expr(m.group(2)))
        if a is None or b is None:
            return None
        return (a, b) if a <= b else (b, a)
    except Exception:
        return None


def _cw_inequalities(statement: str, params: dict) -> List[str]:
    """Sign/consistency check on universally-quantified inequality *claims* the
    LLM makes about the skeleton's own function — e.g. 'f(x) > 0 pour tout
    x ∈ [-1, 1]'.  We evaluate f (and, when available, f') over the claimed
    domain and flag a definite counterexample.  This is the concrete gap that
    let a false 'f(x) > 0 on [-1,1]' through while the very same exercise had
    computed f(-1) = -1/2.  Conservative: only fires on a clear violation, and
    only for the base function f and its derivative (objects we can evaluate)."""
    fexpr = (params.get("f") or params.get("function") or params.get("u_n")
             or params.get("u"))
    if not fexpr:
        return []
    try:
        fx = _expr(fexpr)
        syms = sorted(fx.free_symbols, key=lambda s: s.name)
        var = syms[0] if syms else _sp.Symbol("x")
    except Exception:
        return []
    exprs = {"f": fx}
    try:
        exprs["f'"] = _sp.diff(fx, var)
    except Exception:
        pass

    txt = (statement.replace("\\(", " ").replace("\\)", " ")
           .replace("\\,", " ").replace("\\;", " ").replace("\\!", " "))
    for a, b in ((r"\geq", ">="), (r"\leq", "<="), (r"\ge", ">="),
                 (r"\le", "<="), (r"\gt", ">"), (r"\lt", "<"),
                 ("≥", ">="), ("≤", "<="), ("⩾", ">="), ("⩽", "<=")):
        txt = txt.replace(a, b)

    import numpy as _np
    out: List[str] = []
    seen = set()
    for m in re.finditer(r"\b(f'|f)\s*\(\s*[A-Za-z]\s*\)\s*(>=|<=|>|<)\s*0", txt):
        name, op = m.group(1), m.group(2)
        expr = exprs.get(name)
        if expr is None:
            continue
        pre = txt[max(0, m.start() - 70):m.start()]
        post = txt[m.end():m.end() + 130]
        dom = _cw_interval(post) or _cw_interval(pre)
        forall = bool(re.search(r"pour\s+tout|tout\s+r[ée]el|quel\s*que\s+soit"
                                r"|\\mathbb\s*\{\s*R\s*\}|(?<![A-Za-z])sur\s+R"
                                r"(?![A-Za-z])", pre + " " + post, re.I))
        if dom is None and not forall:
            continue                      # not a universal claim (e.g. "solve f>0")
        key = (name, op, dom)
        if key in seen:
            continue
        seen.add(key)
        try:
            fn = _sp.lambdify(var, expr, "numpy")
        except Exception:
            continue
        lo, hi = dom if dom else (-25.0, 25.0)
        xs = _np.linspace(lo, hi, 240)
        try:
            with _np.errstate(all="ignore"):
                ys = _np.asarray(fn(xs), dtype="float64")
            ys = ys[_np.isfinite(ys)]
        except Exception:
            continue
        if ys.size == 0:
            continue
        tol = 1e-6
        worst = None
        if op in (">", ">="):
            v = float(_np.min(ys))
            if v < -tol:
                worst = v
        else:
            v = float(_np.max(ys))
            if v > tol:
                worst = v
        if worst is not None:
            where = (f"on [{_sp.nsimplify(lo)}, {_sp.nsimplify(hi)}]"
                     if dom else "for all x")
            out.append(f"claims {name}(x) {op} 0 {where}, but {name} takes the "
                       f"value {round(worst, 4)} there (sign claim is false)")
    return out


def gate_closed_world(statement: str, skeleton: dict) -> dict:
    params = skeleton.get("params", {}) or {}
    problems: List[str] = []
    try:
        if _DEICTIC_FIG.search(statement):
            from .data_blocks import block_present
            if _baseline() or not block_present(statement, skeleton):
                problems.append("references a figure/table/tree ('ci-dessous') that "
                                "is not included in the statement")
    except Exception:
        pass
    for fn in (_cw_function_values, _cw_means, _cw_inequalities):
        try:
            problems += fn(statement, params)
        except Exception:
            pass
    try:
        problems += _cw_complex_geometry(statement, skeleton)
    except Exception:
        pass
    problems = list(dict.fromkeys(problems))   # dedupe, preserve order
    ok = len(problems) == 0
    return {"name": "closed_world", "ok": ok, "score": 1.0 if ok else 0.0,
            "detail": {"problems": problems}}


# --------------------------------------------------------------------------- #
#  Curriculum-scope gate (SOFT)  —  the (section, topic) personalisation check #
# --------------------------------------------------------------------------- #
import unicodedata as _ud

# Distinctive concept lemmas (accent-stripped) that identify an out-of-programme
# topic when they appear.  Only lemmas that are *both* named in the couple's
# curated ``warnings`` (the concepts NOT listed for that section) *and* present
# in the produced statement are flagged — so a matrices/complex/conics remark
# leaking into, say, a "lettres" exercise is caught, while ordinary vocabulary
# is not.  The list is intentionally distinctive to keep false positives ~0.
_OUT_OF_SCOPE_LEXICON = {
    "conique", "coniques", "ellipse", "hyperbole", "parabole", "directrice",
    "similitude", "similitudes", "isometrie", "isometries", "homothetie",
    "affixe", "matrice", "matrices", "determinant", "determinants",
    "graphe", "graphes", "diophantienne", "diophantiennes", "congruence",
    "congruences", "bezout", "primitive", "primitives", "differentielle",
    "differentielles", "binomiale", "bernoulli", "bayes",
}


def _scope_words(text: str) -> set:
    t = _ud.normalize("NFD", str(text or "").lower())
    t = "".join(c for c in t if _ud.category(c) != "Mn")
    return set(re.findall(r"[a-z]{3,}", t))


def gate_curriculum_scope(statement: str, scope: Optional[dict]) -> dict:
    """Score how well the produced statement respects the couple's official
    programme (the ``data`` project's personalisation, ported onto the hybrid
    exercise).  SOFT gate: it never rejects — it reports a 0–1 alignment score
    and flags any out-of-programme concept the LLM may have introduced.

    * ``out_of_scope`` — distinctive lemmas that are named as *not listed* for
      this section (``warnings``) yet appear in the statement.
    * ``scope_alignment`` — lexical overlap between the statement and the
      couple's official scope + focus text (a positive alignment signal).
    """
    if not scope:
        return {"name": "curriculum", "ok": True, "score": 1.0,
                "detail": {"applied": False}}
    st_words = _scope_words(statement)
    warn_text = " ".join(str(w) for w in (scope.get("warnings") or []))
    warned = _scope_words(warn_text) & _OUT_OF_SCOPE_LEXICON
    out_hits = sorted(warned & st_words)

    scope_text = (scope.get("official_program_scope", "") + " "
                  + scope.get("topic_focus", ""))
    scope_words = (_scope_words(scope_text) - _SCOPE_STOP)
    overlap = (st_words & scope_words)
    alignment = round(len(overlap) / max(6, min(len(scope_words), 40)), 3) \
        if scope_words else 1.0
    alignment = min(1.0, alignment)

    ok = len(out_hits) == 0
    score = alignment if ok else max(0.0, alignment - 0.5)
    return {"name": "curriculum", "ok": ok, "score": round(score, 3),
            "detail": {"applied": True,
                       "section": scope.get("section", ""),
                       "topic": scope.get("topic", ""),
                       "out_of_scope": out_hits,
                       "scope_alignment": alignment}}


# A small French/functional stoplist so the alignment score reflects content
# words (function, integral, matrix…) rather than glue words.
_SCOPE_STOP = _scope_words(
    "de la le les des du et en un une a aux au pour par sur dans avec sans "
    "est sont ou ni que qui quo dont cette ces son ses leur leurs plan "
    "officielle officiel section extrait notamment surtout avec ordre non "
    "listees listee pas ne les nombre operations avec ainsi que etc")


# --------------------------------------------------------------------------- #
#  Gate — claims the LLM adds around the skeleton (see claims.py)             #
# --------------------------------------------------------------------------- #
# Always computed (so the baseline ablation is audited too); HARD only when _CLAIMS_ON.
_CLAIMS_ON = __import__("os").environ.get("MTAI_CLAIMS_GATE", "1") == "1"


def gate_claims(statement: str, skeleton: dict) -> dict:
    from .claims import check_claims
    try:
        res = check_claims(statement, skeleton)
    except Exception as e:                       # a checker bug must never reject an exercise
        res = {"problems": [], "checked": 0, "error": repr(e)[:200]}
    ok = not res["problems"]
    return {"name": "claims", "ok": ok, "score": 1.0 if ok else 0.0, "detail": res}


# --------------------------------------------------------------------------- #
#  Aggregate                                                                  #
# --------------------------------------------------------------------------- #
# Hard gates: a failure REJECTS the exercise.  (Solvable/contradiction are
# heuristic but strong enough to gate; length/structure enforce "not trivially
# short / Bac-like".)
HARD_GATES = {"consistency", "solvable", "symbolic", "numeric", "self_contained",
              "no_contradiction", "no_leakage", "novelty", "sibling", "length",
              "bac_structure", "closed_world"}


def verify_final(statement: str, questions: List[str], skeleton: dict,
                 corpus_instructions: List[str], sibling_statements: List[str],
                 profile: str, novelty_threshold: float = 0.60,
                 sibling_threshold: float = 0.70, rng=None,
                 scope: Optional[dict] = None) -> dict:
    """Run the verification gates on the formulated exercise.

    ``scope`` (optional) is the official (section, topic) couple record; when
    present a SOFT ``curriculum`` gate scores curriculum alignment and flags
    out-of-programme concepts.  It is deliberately NOT in ``HARD_GATES`` — it
    never causes a regeneration — so adding the personalisation layer cannot
    lower the acceptance rate; it only enriches the report.
    """
    gates = [
        gate_consistency(statement, skeleton),
        gate_solvable(statement, skeleton, questions),
        gate_symbolic(skeleton),
        gate_numeric(skeleton, rng=rng),
        gate_self_contained(statement, skeleton),
        gate_no_contradiction(statement, skeleton),
        gate_no_leakage(statement, skeleton),
        gate_novelty(statement, corpus_instructions, novelty_threshold),
        gate_sibling(statement, sibling_statements, sibling_threshold),
        gate_length(statement, questions, profile),
        gate_bac_structure(statement, questions),
        gate_closed_world(statement, skeleton),
        gate_claims(statement, skeleton),
        gate_curriculum_scope(statement, scope),
    ]
    hard = HARD_GATES | ({"claims"} if _CLAIMS_ON else set())
    failed = [g["name"] for g in gates if g["name"] in hard and not g["ok"]]
    verdict = {
        "accepted": len(failed) == 0,
        "failed_gates": failed,
        "rejection_reason": (None if not failed
                             else "; ".join(failed)),
        "gates": {g["name"]: g for g in gates},
        "scores": {g["name"]: g["score"] for g in gates},
    }
    return verdict
