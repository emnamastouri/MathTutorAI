"""``strong_prompt`` baseline: the same model writes a complete exercise WITH its answers from one carefully engineered prompt
(official scope, style exemplars, explicit self-verification instructions), with no skeleton and no gates.  The text-level
checks of the system (claims gate, missing-figure reference, length and structure) are run afterwards as an AUDIT only, so the
baseline is evaluated with the same instruments without being filtered by them.
"""
from __future__ import annotations

import time

from .formulate import _parse_json, clean_statement_latex

_SYS = {
    "fr": ("Tu es un professeur de mathématiques expérimenté qui rédige des sujets du Baccalauréat tunisien. Tu vérifies "
           "chaque calcul et chaque affirmation avant de l'écrire. Tu réponds uniquement par un objet JSON valide."),
    "en": ("You are an experienced mathematics teacher who writes Tunisian Baccalaureate papers. You verify every computation "
           "and every assertion before writing it. You answer only with a valid JSON object."),
}

_USER = {
    "fr": """Rédige UN exercice complet du Baccalauréat tunisien, section « {section} », chapitre « {topic} ».

PROGRAMME OFFICIEL À RESPECTER :
{scope}

EXEMPLES DE STYLE (sujets réels, ne pas copier) :
{examples}

EXIGENCES :
- énoncé autonome (toutes les données écrites, aucune figure ni tableau absent), organisé en parties A, B…, 6 à 12 questions
  reliées, niveau Baccalauréat ;
- AVANT d'écrire chaque « Montrer que », vérifie le résultat par un calcul détaillé ; n'écris que des affirmations vraies ;
- n'écris pas les réponses dans l'énoncé ; donne-les dans "final_answer" et un corrigé détaillé dans "solution".

Réponds par UN SEUL objet JSON (double antislash pour le LaTeX) :
{{"exercise_statement": "...", "questions": ["...", "..."], "final_answer": "...", "solution": "..."}}""",
    "en": """Write ONE complete Tunisian Baccalaureate exercise, section "{section}", chapter "{topic}".

OFFICIAL PROGRAMME TO RESPECT:
{scope}

STYLE EXAMPLES (real papers, do not copy):
{examples}

REQUIREMENTS:
- self-contained statement (all data written, no missing figure or table), organised in parts A, B…, 6 to 12 linked
  questions, Baccalaureate level;
- BEFORE writing each "Show that", verify the result with a detailed computation; write only true assertions;
- do not write the answers in the statement; give them in "final_answer" and a detailed solution in "solution".

Answer with ONE JSON object (double backslashes for LaTeX):
{{"exercise_statement": "...", "questions": ["...", "..."], "final_answer": "...", "solution": "..."}}""",
}


def generate_strong(gen, section: str, topic: str, family: str, scope: dict, seed: int, lang: str = "fr") -> dict:
    from ..curriculum.resolver import scope_block_text
    from ..verification.claims import check_claims
    from ..verification.post_llm import _DEICTIC_FIG, gate_bac_structure, gate_length
    t0 = time.time()
    examples = gen.retriever.retrieve(topic, topic=topic, k=gen.cfg.rag_top_k, section=section)
    user = _USER["en" if lang == "en" else "fr"].format(section=section, topic=topic, scope=scope_block_text(scope) or "-",
                                                       examples=gen.retriever.examples_block(examples))
    raw = gen.provider.generate(_SYS["en" if lang == "en" else "fr"], user + f"\n\n(variante {seed})")
    parsed = _parse_json(raw)
    if not parsed or "exercise_statement" not in parsed:
        return {"status": "PARSE_FAILED", "raw": (raw or "")[:400], "family": family, "seconds": round(time.time() - t0, 1)}
    st = clean_statement_latex(str(parsed.get("exercise_statement", "")))
    qs = [clean_statement_latex(str(q)) for q in (parsed.get("questions") or [])]
    cl = check_claims(st, {})
    audit = {"claims_problems": cl["problems"], "claims_checked": cl["checked"],
             "missing_figure_reference": bool(_DEICTIC_FIG.search(st)),
             "length_ok": gate_length(st, qs, "bac_standard")["ok"], "bac_structure_ok": gate_bac_structure(st, qs)["ok"]}
    return {"status": "GENERATED", "tier": None, "family": family, "exercise_statement": st, "questions": qs,
            "ground_truth": str(parsed.get("final_answer", "")), "solution": str(parsed.get("solution", "")),
            "audit": audit, "seconds": round(time.time() - t0, 1)}
