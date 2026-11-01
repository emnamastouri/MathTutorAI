# -*- coding: utf-8 -*-
r"""
diversify.py: surface-form sampler. Exercises from one template may share structure but not sentences: openings and
question wordings are drawn from paraphrase banks.
"""
from __future__ import annotations

import re
from typing import List

# --------------------------------------------------------------------------- #
#  Protect the mathematics. Only French prose may be rewritten.               #
# --------------------------------------------------------------------------- #
_MATH = re.compile(r"\\\(.*?\\\)|\\\[.*?\\\]", re.DOTALL)


def _protect(text: str):
    spans: List[str] = []

    def keep(m):
        spans.append(m.group(0))
        return f"\x00{len(spans) - 1}\x00"

    return _MATH.sub(keep, text), spans


def _restore(text: str, spans: List[str]) -> str:
    return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], text)


# --------------------------------------------------------------------------- #
#  OPENERS — the leading clause of a statement                                #
# --------------------------------------------------------------------------- #
# NOTE: every alternative below is PROSE ONLY — no LaTeX. A replacement that
# introduced a new math span would break the invariant asserted at the end of
# diversify(), which is what guarantees the mathematics is never rewritten.
OPENERS = [
    (r"^Soit la suite\b", ["On considère la suite", "Soit la suite",
                           "On définit la suite", "On donne la suite"]),
    (r"^Soit la matrice\b", ["On considère la matrice", "Soit la matrice",
                             "On donne la matrice", "On note"]),
    (r"^Soit la fonction\b", ["On considère la fonction", "Soit la fonction",
                              "On définit la fonction"]),
    (r"^On considère le nombre complexe\b",
     ["On considère le nombre complexe", "Soit le nombre complexe",
      "On donne le nombre complexe", "On pose"]),
    (r"^On considère\b", ["On considère", "Soit", "On donne", "On définit"]),
    (r"^Soit\b", ["Soit", "On considère", "On donne"]),
    (r"^Calculer\b", ["Calculer", "Déterminer", "Évaluer"]),
    (r"^Déterminer\b", ["Déterminer", "Calculer", "Trouver"]),
    (r"^Résoudre\b", ["Résoudre", "Résoudre l'équation",
                      "Déterminer l'ensemble des solutions de"]),
]

# --------------------------------------------------------------------------- #
#  VERBS — inside numbered questions. Meaning-preserving only.                #
# --------------------------------------------------------------------------- #
VERBS = [
    (r"\bCalculer\b", ["Calculer", "Déterminer", "Évaluer"]),
    (r"\bDéterminer\b", ["Déterminer", "Calculer", "Trouver", "Préciser"]),
    (r"\bEn déduire\b", ["En déduire", "Déduisez-en", "En déduire alors"]),
    (r"\bMontrer que\b", ["Montrer que", "Démontrer que", "Établir que",
                          "Justifier que"]),
    (r"\bReconnaître la nature\b",
     ["Reconnaître la nature", "Préciser la nature", "Identifier la nature",
      "Quelle est la nature"]),
    (r"\bExprimer\b", ["Exprimer", "Donner l'expression de", "Écrire"]),
    (r"\bRésoudre\b", ["Résoudre", "Déterminer les solutions de"]),
    (r"\bVérifier que\b", ["Vérifier que", "Contrôler que", "S'assurer que"]),
    (r"\bDonner\b", ["Donner", "Préciser", "Indiquer"]),
    (r"\bÉcrire\b", ["Écrire", "Mettre", "Donner"]),
]

# --------------------------------------------------------------------------- #
#  NUMBERING styles                                                           #
# --------------------------------------------------------------------------- #
_NUMBERED = re.compile(r"(?<![\d.])(\d)\)")
_STYLES = [
    lambda i: f"{i})",
    lambda i: f"{chr(96 + i)})",       # a) b) c)
    lambda i: f"{i}.",
    lambda i: f"{i}/",
]

_TAILS = ["", "", "", " Justifier la réponse.", " Détailler les calculs.",
          " On donnera la valeur exacte."]


def diversify(rng, instruction: str, add_tail: bool = True) -> str:
    """Return a surface variant of `instruction`. Mathematics is untouched."""
    if not instruction:
        return instruction

    text, spans = _protect(instruction)

    # 1. opener
    for pat, alts in OPENERS:
        if re.search(pat, text):
            text = re.sub(pat, rng.choice(alts), text, count=1)
            break

    # 2. verbs — each occurrence is resampled independently
    for pat, alts in VERBS:
        text = re.sub(pat, lambda _m: rng.choice(alts), text)

    # 3. numbering style
    style = rng.choice(_STYLES)
    if _NUMBERED.search(text):
        text = _NUMBERED.sub(lambda m: style(int(m.group(1))), text)

    # 4. a neutral closing instruction, sometimes
    if add_tail and not text.rstrip().endswith(("?", ":")):
        text = text.rstrip() + rng.choice(_TAILS)

    out = _restore(text, spans)

    # SAFETY: the mathematics must be bit-identical to what came in.
    assert _MATH.findall(out) == _MATH.findall(instruction), \
        "diversify() altered a LaTeX span — refusing to corrupt the mathematics"
    return out
