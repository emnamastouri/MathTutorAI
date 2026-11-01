"""
The hybrid Bac exercise generator (the primary objective, §33).

Order of operations for ONE exercise (§8–§14):

    family
      -> verified mathematical skeleton      (correct-by-construction, §8/§9)
      -> retrieve 3–5 Bac examples           (RAG style reference, §10)
      -> LLM pedagogical formulation         (§11, contract-constrained, §12)
      -> post-generation verification        (§13, the 13 gates)
      -> ACCEPT  or  regenerate (bounded)    (§14)

Every attempt draws **fresh parameters** (a new verified skeleton), which is
both what §14 asks ("GENERATE NEW PARAMETERS -> VERIFY AGAIN") and what makes the
loop terminate cleanly for a deterministic provider.  Rejection reasons are
logged.  The output record carries everything needed for research
reproducibility (§20/§21).
"""
from __future__ import annotations

import os
import re
from collections import Counter
from typing import List, Optional

from .utils.config import HybridConfig
from .utils.cache import FileCache, stable_hash
from .llm.provider import LLMProvider, get_provider
from .llm.formulate import (formulate_exercise, generate_solution,
                            repair_exercise, REPAIRABLE_GATES)
from .generators.skeleton import generate_skeleton
from .generators.registry import get_family
from .rag.retriever import BacExampleRetriever
from .verification.post_llm import verify_final
from .verification.catalogue import build_catalogue
from .verification.data_blocks import insert_block
from .verification.function_figures import add_graph_part, function_artifacts
from .verification.free_assertion import gate_no_free_assertion, tier_of
from .llm.claims_formulate import formulate_with_claims, prune, render
from .llm.formulate import _repair_feedback
from .curriculum.resolver import scope_block_text


_LENGTH_HINTS = {
    "bac_standard": ("un exercice de Bac COMPLET : plusieurs parties, 8 à 15 "
                     "questions/sous-questions reliées, environ 300–800 mots."),
    "bac_short": ("un exercice de Bac cohérent mais naturellement plus court "
                  "(4 à 8 questions reliées) : ne rallonge pas artificiellement."),
}

# Explicit structure targets per profile (§6/§26).  These give the model a
# concrete, checkable shape — the number of parts and the minimum number of
# numbered questions — so thin families (e.g. a bare sequence or a short
# binomial) reliably clear the length/bac_structure gates instead of relying on
# regeneration.  It never pads: it asks for connected sub-questions of the SAME
# verified object, which is exactly what a real Bac exercise does.
_STRUCTURE_HINTS = {
    "bac_standard": ("Organise l'énoncé en AU MOINS 3 parties (Partie A, B, C) "
                     "et AU MOINS 8 questions numérotées reliées entre elles "
                     "(chaque partie a plusieurs sous-questions qui se "
                     "réutilisent)."),
    "bac_short": ("Organise l'énoncé en AU MOINS 2 parties (Partie A, B) et "
                  "AU MOINS 5 questions numérotées reliées entre elles, sans "
                  "rallonger artificiellement."),
}


_LENGTH_HINTS_EN = {
    "bac_standard": ("a COMPLETE exam exercise: several parts, 8 to 15 linked questions/sub-questions, about 300-800 words."),
    "bac_short": ("a coherent but naturally shorter exam exercise (4 to 8 linked questions): do not pad it."),
}
_STRUCTURE_HINTS_EN = {
    "bac_standard": ("Organise the statement in AT LEAST 3 parts (Part A, B, C) and AT LEAST 8 numbered questions that build on "
                     "each other (each part has several sub-questions that reuse earlier results)."),
    "bac_short": ("Organise the statement in AT LEAST 2 parts (Part A, B) and AT LEAST 5 linked numbered questions, without "
                  "padding."),
}


def _free_assertion_items(nfa: dict) -> set:
    """Question numbers flagged by the no-free-assertion gate; empty when the intro is flagged (cannot be pruned)."""
    probs = nfa.get("detail", {}).get("problems") or []
    if nfa.get("ok", True) or any(p.startswith("intro") for p in probs):
        return set()
    return {int(m.group(1)) for p in probs for m in [re.match(r"Q(\d+):", p)] if m}


class HybridBacGenerator:
    def __init__(self, cfg: HybridConfig, corpus, retriever: BacExampleRetriever,
                 provider: Optional[LLMProvider] = None):
        self.cfg = cfg
        self.corpus = corpus
        self.retriever = retriever
        self.provider = provider or get_provider(cfg)
        self.cache = FileCache(cfg.cache_dir, "llm", enabled=cfg.use_cache)
        self.stats = Counter()

    # ------------------------------------------------------------------ #
    def generate_one(self, family_slug: str, exercise_id: str,
                     seed: int, sibling_statements: List[str],
                     avoid_texts: List[str],
                     section: str = "mathematiques",
                     topic: Optional[str] = None,
                     scope: Optional[dict] = None,
                     on_event=None) -> dict:
        """Generate one verified, Bac-structured exercise.

        Couple-aware parameters (all optional, defaulting to the original
        family-only behaviour):

        * ``section`` — the official Bac section of the (section, topic) couple.
          It is stamped onto the verified skeleton so memory/teacher stay
          consistent, and it selects which official programme scope applies.
        * ``topic`` — the official topic label (metadata only here; the
          generator family is already fixed by ``family_slug``, which the caller
          resolves from the couple).
        * ``scope`` — the couple's official programme record (scope + points to
          check).  Injected into the LLM formulation prompt and scored by the
          curriculum-scope gate, so the rich exercise stays inside the section's
          official programme.  ``None`` reproduces the plain topic-only path.
        """
        cfg = self.cfg
        get_family(family_slug)
        profile = cfg.length_profile_for(family_slug)
        gl = getattr(cfg, "gen_lang", "fr")
        lh = _LENGTH_HINTS_EN if gl == "en" else _LENGTH_HINTS
        sh = _STRUCTURE_HINTS_EN if gl == "en" else _STRUCTURE_HINTS
        length_hint = lh.get(profile, lh["bac_standard"])
        structure_hint = sh.get(profile, sh["bac_standard"])
        scope_block = scope_block_text(scope)
        import random
        rng = random.Random(seed)

        def _emit(stage, msg, error=False):
            if on_event:
                try:
                    on_event({"stage": stage, "msg": msg, "error": bool(error)})
                except Exception:
                    pass

        attempts_log: List[dict] = []
        examples = None

        for attempt in range(1, cfg.max_generation_attempts + 1):
            # --- fresh verified skeleton (new parameters each attempt) ----- #
            skel = generate_skeleton(
                family_slug, self.corpus.instructions,
                seed=seed + attempt * 7919,
                novelty_threshold=cfg.novelty_threshold,
                sibling_threshold=cfg.sibling_threshold,
                use_oracle=cfg.use_independent_oracle,
                avoid_texts=avoid_texts,
                max_resamples=cfg.max_skeleton_resamples,
                section=section)
            if skel.get("status") != "VERIFIED":
                reason = "skeleton_" + skel.get("status", "unknown").lower()
                attempts_log.append({"attempt": attempt, "stage": "skeleton",
                                     "rejection_reason": reason,
                                     "gate_stats": skel.get("gate_stats", {})})
                self.stats["skeleton_reject"] += 1
                _emit("generate", f"Squelette non vérifié ({reason}) — nouvel essai",
                      error=True)
                continue
            _emit("generate", f"Squelette correct par construction vérifié "
                  f"(famille {family_slug}, {len(skel.get('questions', []))} questions "
                  f"atomiques, SymPy OK) — tentative {attempt}")

            # --- retrieve Bac examples (once per family is enough) --------- #
            if examples is None:
                q = f"{skel['topic']} {' '.join(skel.get('questions', [])[:2])}"
                examples = self.retriever.retrieve(q, topic=skel["topic"],
                                                   k=cfg.rag_top_k,
                                                   section=section)
                _emit("retrieve", f"RAG : {len(examples)} exemples du Bac récupérés "
                      f"(référence de style, corpus réel)")
            examples_block = self.retriever.examples_block(examples)

            # --- claims by construction: the model may assert only verified catalogue claims ----------------- #
            if getattr(cfg, "claims_mode", "free") == "construct":
                res = self._claims_attempt(skel, attempt, examples_block, length_hint, structure_hint, scope_block,
                                           scope, sibling_statements, profile, rng, attempts_log, _emit)
                if res is None:
                    continue
                statement, questions, verdict, extra = res
                if verdict["accepted"]:
                    solution = generate_solution(self.provider, cfg.prompts_dir, statement, skel.get("final_answer", ""),
                                                 skeleton=skel, lang=getattr(cfg, "gen_lang", "fr"))
                    solution = _with_tables(solution, extra, getattr(cfg, "gen_lang", "fr"))
                    self.stats["accepted"] += 1
                    _emit("done", f"Exercice accepté ({extra['tier']})")
                    rec = self._record(exercise_id, family_slug, skel, statement, questions, solution, examples, verdict,
                                       attempt, attempts_log, status="ACCEPTED")
                    rec.update(extra)
                    return rec
                self.stats["verify_reject"] += 1
                continue

            # --- LLM formulation (cached by skeleton) --------------------- #
            _emit("generate", "Formulation LLM de l'énoncé Bac multi-parties "
                  "(contrat mathématique immuable" +
                  (", périmètre officiel injecté" if scope_block else "") + ")")
            cache_key = stable_hash({"skel": skel.get("instruction"),
                                     "q": skel.get("questions"),
                                     "prov": self.provider.name,
                                     "scope": (scope or {}).get("topic_focus", ""),
                                     "attempt": attempt,
                                     "lang": getattr(cfg, "gen_lang", "fr"),
                                     "v1p": getattr(cfg, "baseline_prompt", False)})
            formulated = self.cache.get(cache_key)
            if formulated is None:
                formulated = formulate_exercise(
                    self.provider, cfg.prompts_dir, skel,
                    examples_block, length_hint, structure_hint=structure_hint,
                    scope_block=scope_block, lang=getattr(cfg, "gen_lang", "fr"),
                    baseline_prompt=getattr(cfg, "baseline_prompt", False))
                self.cache.set(cache_key, formulated)

            if not formulated.get("parse_ok"):
                # keep a short snippet of the raw output so parse failures are
                # diagnosable after the run (truncated to keep records small)
                raw_snip = (formulated.get("raw") or "")[:400]
                attempts_log.append({"attempt": attempt, "stage": "llm_parse",
                                     "rejection_reason": "llm_json_parse_failed",
                                     "raw_snippet": raw_snip})
                self.stats["parse_reject"] += 1
                _emit("generate", "Sortie LLM non parsable (JSON) — nouvel essai",
                      error=True)
                continue

            statement = formulated["exercise_statement"]
            questions = formulated.get("questions") or skel.get("questions", [])

            # --- post-generation verification (§13) ----------------------- #
            verdict = verify_final(
                statement, questions, skel,
                self.corpus.instructions, sibling_statements,
                profile=profile,
                novelty_threshold=cfg.novelty_threshold,
                sibling_threshold=cfg.sibling_threshold, rng=rng,
                scope=scope)

            attempts_log.append({"attempt": attempt, "stage": "verify",
                                 "accepted": verdict["accepted"],
                                 "rejection_reason": verdict["rejection_reason"],
                                 # diagnostics: the rejected statement and the failing gates' details
                                 # (e.g. which anchor expression the consistency gate could not find)
                                 "statement": statement[:2500],
                                 "failed_gate_details": {
                                     name: g.get("detail") for name, g in
                                     (verdict.get("gates", {}) or {}).items() if not g.get("ok", True)}})
            # --- targeted repair (same verified skeleton, exact gate feedback) -------- #
            repairs_left = getattr(cfg, "repair_attempts", 0)
            while (not verdict["accepted"] and repairs_left > 0
                   and set(verdict.get("failed_gates") or []) <= REPAIRABLE_GATES):
                repairs_left -= 1
                self.stats["repair_calls"] += 1
                _emit("repair", f"Réparation ciblée : {verdict['rejection_reason']}")
                fixed = repair_exercise(self.provider, statement, questions, verdict, skel,
                                        lang=getattr(cfg, "gen_lang", "fr"))
                if not fixed.get("parse_ok"):
                    attempts_log.append({"attempt": attempt, "stage": "repair",
                                         "rejection_reason": "repair_parse_failed"})
                    break
                statement = fixed["exercise_statement"]
                questions = fixed["questions"] or questions
                verdict = verify_final(
                    statement, questions, skel,
                    self.corpus.instructions, sibling_statements,
                    profile=profile,
                    novelty_threshold=cfg.novelty_threshold,
                    sibling_threshold=cfg.sibling_threshold, rng=rng,
                    scope=scope)
                attempts_log.append({"attempt": attempt, "stage": "repair",
                                     "accepted": verdict["accepted"],
                                     "rejection_reason": verdict["rejection_reason"],
                                     "statement": statement[:2500],
                                     "failed_gate_details": {
                                         name: g.get("detail") for name, g in
                                         (verdict.get("gates", {}) or {}).items() if not g.get("ok", True)}})
                if verdict["accepted"]:
                    self.stats["repaired"] += 1
            n_gates = len(verdict.get("gates", {}))
            if verdict["accepted"]:
                _emit("verify_ex", f"{n_gates} portes de vérification franchies "
                      "(cohérence, symbolique, numérique, anti-fuite, nouveauté, "
                      "structure Bac, périmètre officiel…)")
            else:
                _emit("verify_ex", f"Portes échouées : {verdict['rejection_reason']} "
                      "— régénération", error=True)

            if verdict["accepted"]:
                _emit("solve", "Génération du corrigé détaillé (ancré sur la "
                      "réponse vérifiée)")
                solution = generate_solution(
                    self.provider, cfg.prompts_dir, statement,
                    skel.get("final_answer", ""), skeleton=skel,
                    lang=getattr(cfg, "gen_lang", "fr"))
                self.stats["accepted"] += 1
                _emit("done", "Exercice hybride accepté (VERIFIED)")
                rec = self._record(exercise_id, family_slug, skel, statement,
                                   questions, solution, examples, verdict,
                                   attempt, attempts_log, status="ACCEPTED")
                rec["tier"] = tier_of(verdict, None)
                return rec

            self.stats["verify_reject"] += 1

        # --- exhausted the retry budget ---------------------------------- #
        self.stats["rejected"] += 1
        _emit("fallback", "Budget de régénération épuisé — repli", error=True)
        last = attempts_log[-1] if attempts_log else {}
        return self._record(exercise_id, family_slug,
                            skel if "skel" in dir() else {}, "", [], "",
                            examples or [], {"accepted": False,
                                             "rejection_reason": last.get("rejection_reason"),
                                             "scores": {}, "gates": {}},
                            cfg.max_generation_attempts, attempts_log,
                            status="REJECTED")

    # ------------------------------------------------------------------ #
    def _claims_attempt(self, skel, attempt, examples_block, length_hint, structure_hint, scope_block, scope,
                        sibling_statements, profile, rng, attempts_log, _emit):
        """One attempt in claims-by-construction mode: catalogue -> structured formulation -> gates (+ no free assertion)
        -> targeted re-formulation with the gate feedback.  Returns (statement, questions, verdict, extra) or None."""
        cfg = self.cfg
        lang = getattr(cfg, "gen_lang", "fr")
        cat = build_catalogue(skel)
        art = function_artifacts(skel, lang, seed=attempt)       # deterministic plot, tables, graph questions
        _emit("generate", f"Catalogue : {sum(c['assertable'] for c in cat['claims'])} affirmations vérifiées citables")
        feedback, last = "", None
        for k in range(1 + max(0, getattr(cfg, "repair_attempts", 0))):
            if k:
                self.stats["repair_calls"] += 1
            f = formulate_with_claims(self.provider, skel, cat, examples_block, length_hint, structure_hint, scope_block,
                                      lang=lang, feedback=feedback)
            if not f.get("parse_ok"):
                attempts_log.append({"attempt": attempt, "stage": "llm_parse" if k == 0 else "repair",
                                     "rejection_reason": "llm_json_parse_failed", "raw_snippet": (f.get("raw") or "")[:400],
                                     "raw_tail": (f.get("raw") or "")[-300:], "raw_chars": len(f.get("raw") or ""),
                                     "finish_reason": getattr(self.provider, "last_finish_reason", None)})
                self.stats["parse_reject"] += 1
                return last
            statement, questions, verdict, nfa = self._claims_verify(f, skel, cat, art, lang, sibling_statements, profile,
                                                                     rng, scope)
            pruned = []
            bad = _free_assertion_items(nfa)
            if not verdict["accepted"] and bad and os.environ.get("MTAI_NO_PRUNE") != "1":
                # deterministic repair: drop the questions that assert something outside the catalogue, re-run every gate
                fp = render(prune(f["structured"], bad), cat, lang)
                fp.update(parse_ok=True, structured=prune(f["structured"], bad))
                cand = self._claims_verify(fp, skel, cat, art, lang, sibling_statements, profile, rng, scope)
                attempts_log.append({"attempt": attempt, "stage": "prune", "dropped_items": sorted(bad),
                                     "accepted": cand[2]["accepted"], "rejection_reason": cand[2]["rejection_reason"]})
                self.stats["prune_calls"] = self.stats.get("prune_calls", 0) + 1
                if cand[2]["accepted"]:
                    self.stats["pruned"] = self.stats.get("pruned", 0) + 1
                    statement, questions, verdict, nfa = cand
                    f, pruned = fp, sorted(bad)
            attempts_log.append({"attempt": attempt, "stage": "verify" if k == 0 else "repair", "accepted": verdict["accepted"],
                                 "rejection_reason": verdict["rejection_reason"], "statement": statement[:2500],
                                 "claims_cited": nfa["detail"]["claims_cited"],
                                 "failed_gate_details": {n: g.get("detail") for n, g in verdict["gates"].items()
                                                         if not g.get("ok", True)}})
            figs = [art["plot"]] if art and art.get("graph_questions") else []
            from .verification.data_blocks import figure_spec
            if figure_spec(skel):
                figs.append(figure_spec(skel))
            extra = {"tier": tier_of(verdict, nfa), "claims_catalogue": cat["claims"], "figures": figs,
                     "graph_reading": (art or {}).get("graph_questions", []),
                     "variation_table": (art or {}).get("variation_table"), "sign_table": (art or {}).get("sign_table"),
                     "claims_dropped": cat["dropped"], "structured": f.get("structured"), "claims_mode": "construct",
                     "pruned_items": pruned}
            last = (statement, questions, verdict, extra)
            if verdict["accepted"]:
                if k:
                    self.stats["repaired"] += 1
                return last
            if not set(verdict.get("failed_gates") or []) <= (REPAIRABLE_GATES | {"no_free_assertion"}):
                break
            feedback = _repair_feedback(verdict, skel, lang) + "\n" + "\n".join(
                "- " + p for p in nfa["detail"]["problems"])
        return last

    def _claims_verify(self, f, skel, cat, art, lang, sibling_statements, profile, rng, scope):
        """Statement with the deterministic data block and graph part, every gate, and the no-free-assertion gate."""
        cfg = self.cfg
        statement, questions = insert_block(f["exercise_statement"], skel, lang), f["questions"]
        statement, questions = add_graph_part(statement, questions, art, lang)
        verdict = verify_final(statement, questions, skel, self.corpus.instructions, sibling_statements,
                               profile=profile, novelty_threshold=cfg.novelty_threshold,
                               sibling_threshold=cfg.sibling_threshold, rng=rng, scope=scope)
        nfa = gate_no_free_assertion(f["items"], f["intro"], cat,
                                     skeleton_texts=[skel.get("instruction", "")] + list(skel.get("questions") or []))
        verdict.setdefault("gates", {})["no_free_assertion"] = nfa
        if not nfa["ok"]:
            verdict["accepted"] = False
            verdict["failed_gates"] = list(verdict.get("failed_gates") or []) + ["no_free_assertion"]
            verdict["rejection_reason"] = "; ".join(verdict["failed_gates"])
        return statement, questions, verdict, nfa

    def _record(self, exercise_id, family, skel, statement, questions, solution,
                examples, verdict, attempts, attempts_log, status) -> dict:
        g = verdict.get("gates", {})
        sc = verdict.get("scores", {})

        def _detail(name, key, default=None):
            return (g.get(name, {}) or {}).get("detail", {}).get(key, default)

        return {
            "exercise_id": exercise_id,
            "topic": skel.get("topic", ""),
            "section": skel.get("section", "mathematiques"),
            "family": family,
            "niveau": "Bac",
            "source_type": "hybrid_constructed+llm",
            "retrieved_examples": [{"year": e.get("year"), "score": e.get("score")}
                                   for e in (examples or [])],
            "mathematical_skeleton": {
                "instruction": skel.get("instruction", ""),
                "questions": skel.get("questions", []),
                "params": skel.get("params", {}),
                "checks": skel.get("checks", []),
                "mathematical_contract": skel.get("mathematical_contract", {}),
            },
            "exercise_statement": statement,
            "questions": questions,
            "ground_truth": skel.get("final_answer", ""),
            "solution": solution,
            "verification_status": "ACCEPTED" if verdict.get("accepted") else "REJECTED",
            "status": status,
            "symbolic_verification": _detail("symbolic", "status", "n/a"),
            "numerical_verification": _detail("numeric", "status", "n/a"),
            "novelty_score": _detail("novelty", "max_corpus_similarity"),
            "sibling_similarity": _detail("sibling", "max_sibling_similarity"),
            "self_containment_score": sc.get("self_contained"),
            "bac_style_score": sc.get("bac_structure"),
            "length_score": sc.get("length"),
            "n_questions": _detail("length", "n_questions"),
            "n_words": _detail("length", "n_words"),
            "rejection_reason": verdict.get("rejection_reason"),
            "generation_attempts": attempts,
            "attempts_log": attempts_log,
            "provider": self.provider.name,
            # full per-gate verdict (name -> {ok, score, detail}); used by the
            # Streamlit console to render all 13 gates, and handy for analysis.
            "verification_detail": {
                "gates": [{**(gate or {}), "name": name}
                          for name, gate in (verdict.get("gates", {}) or {}).items()],
                "scores": verdict.get("scores", {}),
            },
        }

    # ------------------------------------------------------------------ #
    def generate_batch(self, families: List[str], per_family: int = 1) -> List[dict]:
        """Generate a batch, maintaining sibling/avoid context across it so the
        sibling-novelty gate is meaningful (§13 Check 10)."""
        records: List[dict] = []
        sibling_statements: List[str] = []
        avoid_texts: List[str] = []
        n = 0
        for fam in families:
            for j in range(per_family):
                n += 1
                ex_id = f"HYB-{fam}-{j+1:02d}"
                rec = self.generate_one(
                    fam, ex_id, seed=self.cfg.seed + n * 101,
                    sibling_statements=sibling_statements,
                    avoid_texts=avoid_texts)
                records.append(rec)
                if rec.get("status") == "ACCEPTED":
                    sibling_statements.append(rec["exercise_statement"])
                    avoid_texts.append(rec["mathematical_skeleton"]["instruction"])
        return records


# --------------------------------------------------------------------------- #
#  Convenience builder                                                         #
def _with_tables(solution, extra: dict, lang: str):
    """Append the deterministic tables and graph-reading answers to the solution (never written by the model)."""
    add = []
    if extra.get("variation_table"):
        add += ["Tableau de variations (calcul symbolique) :" if lang != "en" else "Variation table (symbolic computation):",
                extra["variation_table"]]
    if extra.get("sign_table"):
        add += ["Tableau de signes :" if lang != "en" else "Sign table:", extra["sign_table"]]
    for q in extra.get("graph_reading") or []:
        add.append(f"{q['text']} -> {q['answer']}")
    if not add:
        return solution
    if isinstance(solution, dict):
        solution = dict(solution, deterministic_appendix="\n\n".join(add))
        return solution
    return (solution or "") + "\n\n" + "\n\n".join(add)


# --------------------------------------------------------------------------- #
