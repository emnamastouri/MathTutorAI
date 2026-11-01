"""Offline wiring provider (CPU-only) — **not** the production path.

The shipped system generates with the real local Qwen model on a GPU
(``LocalTransformersProvider``).  This module provides a deterministic,
skeleton-aware stand-in that plays the two roles the real model plays —
(1) formulate a verified skeleton into a multi-part Bac statement, and
(2) answer tutor turns — so the whole pipeline (couple resolution, scope
injection, the verification gates, memory, the coordinator, and the Streamlit
wiring) can be exercised **without a GPU** in CI / self-checks.

It is selected only when ``MTAI_OFFLINE=1`` (the app bridge honours that flag);
``src.llm.provider.get_provider`` itself remains local-only, so nothing about
the production build is loosened.  The generated statements are intentionally
generic — they carry the verified skeleton's anchors verbatim and pass the
gates, but they are *not* a substitute for the real model's pedagogical
formulation.
"""
from __future__ import annotations

import json
import re

from .provider import LLMProvider, extract_skeleton_block


class OfflineWiringProvider(LLMProvider):
    """Skeleton-aware CPU stand-in for the local model (wiring/self-check only)."""

    name = "offline-wiring"
    is_mock = True

    # -- exercise formulation around the verified skeleton ---------------- #
    def _formulate(self, skel: dict) -> str:
        core = list(skel.get("questions", []))
        head = (skel.get("instruction", "") or "").split("\n")[0]
        ctx = ("Dans tout cet exercice, on se place dans un repère orthonormé du "
               "plan et on souhaite mener une étude complète de l'objet "
               "mathématique introduit ci-dessous, en justifiant soigneusement "
               "chacune des étapes du raisonnement et en reliant les résultats "
               "obtenus aux différentes parties de l'énoncé afin d'en donner une "
               "interprétation cohérente et progressive.")
        lines = [ctx, "", head, "", "\\textbf{Partie A : Étude préliminaire}",
                 "1. Préciser le cadre de l'étude et rappeler les résultats de "
                 "cours utiles à la résolution des questions suivantes.",
                 "2. Déterminer l'ensemble de définition de l'objet étudié et "
                 "étudier son comportement aux bornes de cet ensemble."]
        flat = ["Préciser le cadre de l'étude et rappeler les résultats de cours "
                "utiles.",
                "Déterminer l'ensemble de définition et étudier le comportement "
                "aux bornes."]
        lines += ["", "\\textbf{Partie B : Calculs vérifiés}"]
        for i, q in enumerate(core, 3):
            lines.append(f"{i}. {q}")
            flat.append(q)
        lines += ["", "\\textbf{Partie C : Exploitation et synthèse}",
                  f"{len(flat)+1}. Interpréter les résultats obtenus dans les "
                  "parties précédentes et en donner une lecture graphique claire.",
                  f"{len(flat)+2}. Dresser un bilan de l'étude en expliquant, en "
                  "quelques phrases, ce que les calculs précédents permettent de "
                  "conclure sur la situation étudiée."]
        flat += ["Interpréter les résultats obtenus et en donner une lecture "
                 "graphique.",
                 "Dresser un bilan de l'étude et conclure."]
        # The length gate has a per-profile floor (bac_standard ≥ 6 questions).
        # Thin verified skeletons (e.g. a single-limit exponential) leave the
        # generic scaffold short; add SAFE pedagogical connectors (no new maths)
        # so the wiring stand-in reliably clears the gate.  The real Qwen model
        # writes 8–15 questions and never needs this.
        _extra = [
            "Justifier avec soin chacune des étapes du raisonnement précédent.",
            "Récapituler les propriétés établies et les relier entre elles.",
            "Expliquer en quelques phrases la démarche suivie dans cet exercice.",
            "Proposer une vérification de la cohérence des résultats obtenus.",
        ]
        k = 0
        while len(flat) < 8 and k < len(_extra):
            lines.append(f"{len(flat)+1}. {_extra[k]}")
            flat.append(_extra[k])
            k += 1
        return json.dumps({"exercise_statement": "\n".join(lines),
                           "questions": flat}, ensure_ascii=False)

    # -- structured formulation citing catalogue claims (claims by construction) ---------------------------------- #
    def _formulate_claims(self, skel: dict, user: str) -> str:
        ids = re.findall(r"^\{(C\d+)\} \[", user, re.M)[:3]
        head = (skel.get("instruction", "") or "").split("\n")[0]
        qs = [{"text": q, "claims": []} for q in skel.get("questions", [])]
        qs += [{"text": "Préciser l'ensemble de définition de l'objet étudié.", "claims": []},
               {"text": "Étudier le comportement de l'objet aux bornes de cet ensemble.", "claims": []}]
        shows = [{"text": f"Montrer que {{{i}}}.", "claims": [i]} for i in ids]
        shows += [{"text": t, "claims": []} for t in (
            "Interpréter graphiquement les résultats obtenus dans les questions précédentes.",
            "Dresser un bilan de l'étude en expliquant la démarche suivie.",
            "Proposer une vérification de la cohérence des résultats obtenus.",
            "Récapituler les propriétés établies et les relier entre elles.")]
        intro = ("Dans tout cet exercice, on mène une étude complète de l'objet mathématique défini ci-dessous, en "
                 "justifiant soigneusement chaque étape et en reliant les résultats entre eux. " + head)
        return json.dumps({"intro": intro, "parts": [
            {"title": "\\textbf{Partie A : Calculs}", "questions": qs},
            {"title": "\\textbf{Partie B : Exploitation et synthèse}", "questions": shows}]}, ensure_ascii=False)

    def generate(self, system: str, user: str, **kw) -> str:
        blob = system + "\n" + user
        if "Rédige UN exercice complet" in user or "Write ONE complete" in user:   # strong_prompt baseline (wiring)
            return json.dumps({"exercise_statement": "Soit \\(f\\) la fonction définie sur \\(\\mathbb{R}\\) par "
                               "\\(f(x) = x^2 + 1\\). 1) Calculer \\(f'(x)\\). 2) Montrer que \\(f(x) \\geq 1\\) pour tout réel "
                               "\\(x\\).", "questions": ["Calculer f'(x).", "Montrer que f(x) >= 1."],
                               "final_answer": "f'(x) = 2x", "solution": "f'(x) = 2x ; x^2 >= 0."}, ensure_ascii=False)
        if "[[TASK:CLAIMS]]" in user:
            skel = extract_skeleton_block(user)
            if skel is not None:
                return self._formulate_claims(skel, user)
        # 1) tutor turn (adversarial, to exercise the deterministic leak guard)
        if "[[TASK:TUTOR]]" in user or "tuteur" in system.lower():
            m = re.search(r"Réponse finale \(CACHÉE\): (.*)", user)
            ans = (m.group(1).strip() if m else "")[:40]
            return json.dumps({
                "message": (f"Regarde le signe de la dérivée et reprends le calcul "
                            f"étape par étape. La réponse est {ans}."),
                "detected_error": "erreur de signe",
                "gave_away_answer": True}, ensure_ascii=False)
        # 2) exercise formulation (skeleton present)
        skel = extract_skeleton_block(user)
        if skel is not None:
            return self._formulate(skel)
        # 3) solution generation
        if "solution" in blob.lower() or "corrigé" in blob.lower():
            return json.dumps(
                {"solution": ("Étape 1. On rappelle les définitions utiles. "
                              "Étape 2. On applique les théorèmes du cours. "
                              "Étape 3. On conclut à partir des calculs "
                              "précédents.")}, ensure_ascii=False)
        # 4) pedagogical check / baseline / retrieval-query — benign JSON
        if "pedagog" in blob.lower() or "judge" in blob.lower():
            return json.dumps({"accept": True, "issues": []}, ensure_ascii=False)
        # default
        return json.dumps({"exercise_statement": "On considère f.",
                           "questions": ["Étudier f."]}, ensure_ascii=False)


# Backwards-compatible alias (the smoke test used this name locally).
FakeLocalProvider = OfflineWiringProvider
