"""Formulation with claims by construction.

The model receives the verified skeleton (answers withheld) and the catalogue of ASSERTABLE verified claims, and returns a
structured JSON exercise in which every "show that" cites claims by placeholder ({C3}).  The renderer substitutes the
canonical, verified wording of each claim, so the asserted mathematics is never written by the model.

    {"intro": "...", "parts": [{"title": "Partie A ...", "questions": [{"text": "Montrer que {C3}.", "claims": ["C3"]}, ...]}]}
"""
from __future__ import annotations

import re
from typing import Dict

from .formulate import _contract_block, _parse_json, _skeleton_block, clean_statement_latex
from .provider import LLMProvider

PLACEHOLDER = re.compile(r"\{\s*(C\d+)\s*\}")
_ID = re.compile(r"C\d+")
SCHEMA = {                                   # sent to the server as a JSON schema (constrained decoding where supported)
    "type": "object", "additionalProperties": False, "required": ["intro", "parts"],
    "properties": {
        "intro": {"type": "string"},
        "parts": {"type": "array", "minItems": 1, "items": {
            "type": "object", "additionalProperties": False, "required": ["title", "questions"],
            "properties": {
                "title": {"type": "string"},
                "questions": {"type": "array", "minItems": 1, "items": {
                    "type": "object", "additionalProperties": False, "required": ["text", "claims"],
                    "properties": {"text": {"type": "string"},
                                   "claims": {"type": "array", "items": {"type": "string", "pattern": "^C[0-9]+$"}}}}}}}}}}
CLAIMS_MAX_TOKENS = 3000


def _cited_ids(v) -> list:
    """'C3', '{C3}', {'id': 'C3'} or a list of them -> ['C3'] (models sometimes cite objects instead of ids)."""
    items = v if isinstance(v, list) else [v]
    out = []
    for it in items:
        s = str(it.get("id", "")) if isinstance(it, dict) else str(it)
        out += _ID.findall(s)
    return out
TASK_MARK = "[[TASK:CLAIMS]]"

_SYS = {
    "fr": ("Tu es professeur de mathématiques et tu rédiges des exercices du Baccalauréat. Tu ne fais QUE formuler : toute "
           "affirmation mathématique (Montrer que, Vérifier que, En déduire que, Justifier que) est un renvoi {Cn} vers une "
           "affirmation déjà vérifiée de la liste fournie ; tu n'écris jamais toi-même un résultat à démontrer. Tu réponds "
           "uniquement par un objet JSON valide."),
    "en": ("You are a mathematics teacher writing Baccalaureate exercises. You ONLY phrase: every mathematical assertion (Show "
           "that, Verify that, Deduce that, Justify that) is a reference {Cn} to an already verified claim from the given list; "
           "you never write a result to be proved yourself. You answer only with a valid JSON object."),
}

_USER = {
    "fr": """{task}
Rédige un exercice de Bac complet et progressif (Partie A, Partie B…) à partir du squelette vérifié ci-dessous.

CONTRAT (immuable) :
{contract}

{scope}

AFFIRMATIONS VÉRIFIÉES QUE TU PEUX FAIRE DÉMONTRER (cite-les UNIQUEMENT par leur renvoi, par exemple « Montrer que {{C3}}. ») :
{claims}

RÈGLES (vérifiées automatiquement ; tout manquement fait rejeter l'exercice) :
- Recopie exactement la définition de l'objet du contrat dans "intro".
- Garde toutes les questions du squelette, sous forme de questions OUVERTES (Calculer, Déterminer, Étudier, Résoudre) ; n'écris
  jamais leurs réponses.
- Chaque « Montrer que / Vérifier que / En déduire que / Justifier que » contient un renvoi {{Cn}} de la liste et RIEN d'autre
  comme résultat : pas de « = », pas de propriété (croissante, asymptote, tangente, maximum…) écrite par toi.
- Toute autre question est ouverte. N'affirme aucun fait hors de la liste. Ne renvoie à aucune figure ni aucun tableau.
- Liste dans "claims" les renvois utilisés par chaque question.

EXEMPLES DE STYLE (ne pas copier) :
{examples}

LONGUEUR : {length}
STRUCTURE : {structure}

Squelette vérifié (réponses masquées) :
{skeleton}

Réponds par UN SEUL objet JSON (double antislash pour le LaTeX, pas de vrai saut de ligne dans une valeur) :
{{"intro": "...", "parts": [{{"title": "Partie A - ...", "questions": [{{"text": "...", "claims": []}}]}}]}}""",
    "en": """{task}
Write a complete, progressive Baccalaureate exercise (Part A, Part B…) from the verified skeleton below.

CONTRACT (immutable):
{contract}

{scope}

VERIFIED CLAIMS YOU MAY ASK STUDENTS TO PROVE (cite them ONLY by their reference, e.g. "Show that {{C3}}."):
{claims}

RULES (checked automatically; any violation rejects the exercise):
- Copy the object's definition from the contract exactly into "intro".
- Keep every question of the skeleton as an OPEN question (Calculate, Determine, Study, Solve); never write their answers.
- Every "Show that / Verify that / Deduce that / Justify that" contains a reference {{Cn}} from the list and NOTHING else as a
  result: no "=", no property (increasing, asymptote, tangent, maximum…) written by you.
- Every other question is open. Assert no fact outside the list. Refer to no figure or table.
- List in "claims" the references used by each question.

STYLE EXAMPLES (do not copy):
{examples}

LENGTH: {length}
STRUCTURE: {structure}

Verified skeleton (answers withheld):
{skeleton}

Answer with ONE JSON object (double backslashes for LaTeX, no raw line break inside a value):
{{"intro": "...", "parts": [{{"title": "Part A - ...", "questions": [{{"text": "...", "claims": []}}]}}]}}""",
}


def claims_block(catalogue: dict, lang: str) -> str:
    rows = [f"{{{c['id']}}} [{c['type']}] : {c['en' if lang == 'en' else 'fr']}"
            for c in catalogue.get("claims", []) if c.get("assertable")]
    return "\n".join(rows) if rows else ("(aucune : toutes les questions sont ouvertes)" if lang != "en"
                                         else "(none: every question is open)")


def _user_prompt(skel, catalogue, examples_block, length_hint, structure_hint, scope_block, lang, feedback=""):
    u = _USER["en" if lang == "en" else "fr"].format(
        task=TASK_MARK, contract=_contract_block(skel), scope=scope_block or "", claims=claims_block(catalogue, lang),
        examples=examples_block, length=length_hint, structure=structure_hint, skeleton=_skeleton_block(skel))
    from ..verification.data_blocks import data_block
    if data_block(skel, lang):
        u += ("\n\nLES DONNÉES (tableau ou arbre) SONT INSÉRÉES AUTOMATIQUEMENT juste après l'introduction : n'écris pas "
              "toi-même les valeurs ni le tableau ; tu peux y renvoyer (« le tableau ci-dessous », « l'arbre ci-dessous »)."
              if lang != "en" else
              "\n\nTHE DATA (table or tree) ARE INSERTED AUTOMATICALLY right after the introduction: do not write the values "
              "or the table yourself; you may refer to it ('the table below', 'the tree below').")
    if feedback:
        u += ("\n\nPROBLÈMES DE LA VERSION PRÉCÉDENTE À CORRIGER :\n" if lang != "en"
              else "\n\nPROBLEMS OF THE PREVIOUS VERSION TO FIX:\n") + feedback
    return u


def render(structured: dict, catalogue: dict, lang: str) -> Dict:
    """Substitute verified claim wording for each placeholder; returns statement, question list and the raw items."""
    by_id = {c["id"]: c for c in catalogue.get("claims", [])}
    key = "en" if lang == "en" else "fr"

    def sub(text):
        return PLACEHOLDER.sub(lambda m: by_id[m.group(1)][key] if m.group(1) in by_id and by_id[m.group(1)].get("assertable")
                               else m.group(0), text)

    intro = clean_statement_latex(str(structured.get("intro", "")).strip())
    lines, questions, items, n = [intro, ""], [], [], 0
    for part in structured.get("parts") or []:
        title = str(part.get("title", "")).strip()
        if title:
            lines += ["", title]
        for q in part.get("questions") or []:
            raw = str(q.get("text", "") if isinstance(q, dict) else q).strip()
            if not raw:
                continue
            n += 1
            txt = clean_statement_latex(sub(raw))
            lines.append(f"{n}) {txt}")
            questions.append(txt)
            cited = sorted(set(PLACEHOLDER.findall(raw)) | set(_cited_ids(q.get("claims") or []) if isinstance(q, dict) else []))
            items.append({"n": n, "raw": raw, "rendered": txt, "claims": cited})
    statement = "\n".join(lines).strip()
    return {"exercise_statement": statement, "questions": questions, "items": items, "intro": intro}


def formulate_with_claims(provider: LLMProvider, skel: dict, catalogue: dict, examples_block: str, length_hint: str,
                          structure_hint: str = "", scope_block: str = "", lang: str = "fr", feedback: str = "",
                          **gen_kw) -> dict:
    user = _user_prompt(skel, catalogue, examples_block, length_hint, structure_hint, scope_block, lang, feedback)
    gen_kw.setdefault("json_schema", SCHEMA)
    gen_kw.setdefault("max_new_tokens", CLAIMS_MAX_TOKENS)
    raw = provider.generate(_SYS["en" if lang == "en" else "fr"], user, **gen_kw)
    parsed = _parse_json(raw)
    if not parsed or "parts" not in parsed:
        return {"parse_ok": False, "raw": raw, "exercise_statement": "", "questions": []}
    out = render(parsed, catalogue, lang)
    out.update(parse_ok=True, raw=raw, structured=parsed)
    return out


def prune(structured: dict, drop: set) -> dict:
    """The structured exercise without the questions numbered in ``drop`` (numbering as in ``render``); empty parts go."""
    parts, n = [], 0
    for part in structured.get("parts") or []:
        keep = []
        for q in part.get("questions") or []:
            if not str(q.get("text", "") if isinstance(q, dict) else q).strip():
                continue
            n += 1
            if n not in drop:
                keep.append(q)
        if keep:
            parts.append(dict(part, questions=keep))
    return dict(structured, parts=parts)
