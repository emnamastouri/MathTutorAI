"""
STEP 5 of the brief (§11): turn a *verified* skeleton into a rich Bac exercise
via the LLM, then generate a solution — both constrained by the immutable
mathematical contract.

Prompts live in ``prompts/`` (§25) and are loaded here.  The exercise prompt
embeds a machine-readable skeleton block *without the final answers*, which:

*   the real LLM reads as its formulation brief, and
*   the deterministic ``MockProvider`` parses to build the same structured
    exercise — so the whole pipeline runs on CPU while exercising every gate.

Withholding the numeric answers from the formulation prompt is deliberate: it
removes the temptation (and the ability) to leak them into the statement (§13
Check 8).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from .provider import LLMProvider, SKELETON_OPEN, SKELETON_CLOSE


# --------------------------------------------------------------------------- #
#  Prompt loading                                                             #
# --------------------------------------------------------------------------- #
def load_prompt(prompts_dir: str, name: str) -> tuple[str, str]:
    """Return (system, user_template) for a prompt file split on SYSTEM:/USER:."""
    text = Path(prompts_dir, name).read_text(encoding="utf-8")
    if "USER:" in text:
        head, user = text.split("USER:", 1)
        system = head.replace("SYSTEM:", "", 1).strip()
        return system, user.strip()
    return "", text.strip()


# --------------------------------------------------------------------------- #
#  Contract rendering (answers withheld)                                      #
# --------------------------------------------------------------------------- #
def _contract_block(skeleton: dict) -> str:
    contract = skeleton.get("mathematical_contract", {})
    objects = contract.get("objects", [])
    lines = [f"- Chapitre : {skeleton.get('topic','')}",
             f"- Famille : {skeleton.get('family','')}",
             f"- Niveau : {skeleton.get('niveau','Bac')}"]
    if objects:
        lines.append("- Objets mathématiques FIGÉS (à conserver tels quels) : "
                     + " ; ".join(objects[:6]))
    lines.append(f"- Nombre de questions vérifiées à réutiliser : "
                 f"{len(skeleton.get('questions', []))}")
    return "\n".join(lines)


def _skeleton_block(skeleton: dict) -> str:
    """Machine-readable block consumed by both the LLM and the offline provider.
    Final answers are intentionally excluded."""
    payload = {
        "family": skeleton.get("family"),
        "topic": skeleton.get("topic"),
        "instruction": skeleton.get("instruction", ""),
        "questions": skeleton.get("questions", []),
    }
    return (SKELETON_OPEN + "\n"
            + json.dumps(payload, ensure_ascii=False)
            + "\n" + SKELETON_CLOSE)


# --------------------------------------------------------------------------- #
#  Exercise formulation                                                       #
# --------------------------------------------------------------------------- #
def formulate_exercise(provider: LLMProvider, prompts_dir: str, skeleton: dict,
                       examples_block: str, length_hint: str,
                       structure_hint: str = "", scope_block: str = "",
                       **gen_kw) -> dict:
    """Call the LLM to produce {"exercise_statement", "questions"}.  Returns a
    dict with those keys plus ``raw`` (the raw provider output) and
    ``parse_ok``.

    ``scope_block`` is the official-programme scope for the (section, topic)
    couple (rendered by ``src.curriculum.scope_block_text``).  It is injected
    verbatim so the LLM keeps the exercise inside the section's official
    programme; it is empty for plain topic-only generation, preserving the
    original behaviour.
    """
    lang = gen_kw.pop("lang", "fr")
    baseline_prompt = gen_kw.pop("baseline_prompt", False)          # ablation: baseline prompt (no verbatim-definition rule)
    name = ("exercise_generation_baseline.txt" if baseline_prompt and lang != "en"
            else "exercise_generation_en.txt" if lang == "en" else "exercise_generation.txt")
    system, user_tpl = load_prompt(prompts_dir, name)
    user = user_tpl.format(
        contract_block=_contract_block(skeleton),
        scope_block=scope_block or "",
        examples_block=examples_block,
        length_hint=length_hint,
        structure_hint=structure_hint,
        skeleton_block=_skeleton_block(skeleton),
    )
    raw = provider.generate(system, user, **gen_kw)
    parsed = _parse_json(raw)
    if not parsed or "exercise_statement" not in parsed:
        return {"parse_ok": False, "raw": raw,
                "exercise_statement": "", "questions": []}
    return {"parse_ok": True, "raw": raw,
            "exercise_statement": clean_statement_latex(
                str(parsed.get("exercise_statement", "")).strip()),
            "questions": [clean_statement_latex(str(q))
                          for q in (parsed.get("questions") or [])],
            "mode": parsed.get("mode")}


# --------------------------------------------------------------------------- #
#  Statement LaTeX cleanup                                                     #
# --------------------------------------------------------------------------- #
_MATH_SPAN = re.compile(r"(?<!\\)\\\(.+?\\\)|(?<!\\)\\\[.+?\\\]|\$\$.+?\$\$|\$.+?\$", re.S)
_MATH_CMD = r"(?:d?frac|sqrt|ln|exp|infty|lim|int|sum|mathbb|vec|times|cdot|leq?|geq?|neq|pi)\b"


def _clean_prose(p: str) -> str:
    # \\[1em] / \\[0.75em] / \\[ 1 em ] used as a vertical space -> newline
    p = re.sub(r"\\\\\s*\[\s*[0-9.]+\s*(?:em|ex|pt|cm|mm|in|\\baselineskip)\s*\]", "\n", p)
    # a bare double-backslash line break (LaTeX row break) left in prose -> newline
    p = re.sub(r"\\\\(?=\s)", "\n", p)
    # "\ne)" is a newline before item e), not \ne; a backslash left at a line end;
    # "\\frac{2}{7}" written outside any math delimiter
    p = re.sub(r"\\n(?=[a-h]\s*\))", "\n", p)
    p = re.sub(r"[ \t]*\\+[ \t]*(?=\n)", "", p)
    p = re.sub(r"\\\\(?=" + _MATH_CMD + ")", r"\\", p)
    return re.sub(r"(\\d?frac\{[^{}]*\}\{[^{}]*\})", r"\\(\1\\)", p)


def clean_statement_latex(text: str) -> str:
    r"""Tidy cosmetic LaTeX artefacts that small models sprinkle into the
    statement, WITHOUT altering any mathematics.

    Only whitespace/spacing macros and formatting noise are touched:

    *   stray inline spacing macros used as line breaks — ``\\[1em]`` /
        ``\\[0.5em]`` / a bare ``\\`` between questions — become a real newline;
    *   doubled blank lines collapse to one;
    *   a leading/trailing run of spaces per line is trimmed.

    Math spans ``\( ... \)``, ``\[ ... \]`` proper, numbers, and commands like
    ``\frac`` are left completely untouched, so this can never change a value or
    fail the symbolic/numeric gates.
    """
    if not text:
        return text
    from ..verification.claims import unescape_newlines
    s = unescape_newlines(text)        # some outputs escape newlines twice ("\n" would be shown literally)
    # line-break repairs run on prose only, so "\\" row separators inside a math array are kept
    out, last = [], 0
    for m in _MATH_SPAN.finditer(s):
        out += [_clean_prose(s[last:m.start()]), m.group(0)]
        last = m.end()
    s = "".join(out + [_clean_prose(s[last:])])
    # collapse 3+ newlines to a paragraph break, trim per-line trailing spaces
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# --------------------------------------------------------------------------- #
#  Solution generation                                                        #
# --------------------------------------------------------------------------- #
def _fmt_point(p: str) -> str:
    s = str(p).strip()
    return {"oo": "+\\infty", "+oo": "+\\infty", "-oo": "-\\infty",
            "inf": "+\\infty", "-inf": "-\\infty"}.get(s, s)


def render_checks_solution(checks, final_answer: str) -> str:
    """Render the skeleton's *verified* symbolic checks into a short worked
    solution (French).  Used as a fallback so the ``solution`` field is never
    empty when the LLM returns nothing usable — the steps are the
    correct-by-construction ground truth, so they are always sound."""
    lines = []
    for c in (checks or []):
        if not isinstance(c, dict):
            continue
        t = str(c.get("type", "")).lower()
        fn = c.get("function") or c.get("expr") or c.get("expression") or ""
        var = c.get("variable", "x")
        pt = _fmt_point(c.get("point", ""))
        claimed = c.get("claimed", c.get("value", ""))
        if t == "limit":
            lines.append(f"On étudie la limite : \\(\\lim_{{{var} \\to {pt}}} {fn} = {claimed}\\).")
        elif t in ("derivative", "diff"):
            lines.append(f"On dérive : la dérivée de \\({fn}\\) est \\({claimed}\\).")
        elif t in ("value", "eval", "evaluate"):
            lines.append(f"On évalue en \\({var} = {pt}\\) : \\({fn} = {claimed}\\).")
        elif t in ("integral", "integrate"):
            lines.append(f"On calcule l'intégrale : \\(\\int {fn}\\, d{var} = {claimed}\\).")
        elif t in ("root", "solve", "equation"):
            lines.append(f"On résout l'équation : la solution est \\({claimed}\\).")
        elif fn or claimed:
            lines.append(f"On obtient \\({fn}{' = ' if fn and claimed else ''}{claimed}\\).")
    fa = str(final_answer).strip()
    if fa:
        lines.append(f"Réponse finale : \\({fa}\\)." if "\\(" not in fa
                     else f"Réponse finale : {fa}.")
    return " ".join(lines).strip()


def generate_solution(provider: LLMProvider, prompts_dir: str,
                      statement: str, final_answer: str,
                      skeleton: Optional[dict] = None, **gen_kw) -> str:
    """Produce a step-by-step corrigé.  Guarantees a non-empty result whenever a
    final answer / verified skeleton is available: if the LLM returns an empty or
    trivially short ``solution`` (some models emit ``{"solution": ""}``), fall
    back to a worked solution rendered from the skeleton's SymPy-verified checks,
    then to the exact ground truth.  ``skeleton`` is optional, so existing
    callers keep working unchanged."""
    lang = gen_kw.pop("lang", "fr")
    system, user_tpl = load_prompt(prompts_dir, "solution_generation_en.txt" if lang == "en" else "solution_generation.txt")
    user = user_tpl.format(final_answer=final_answer, statement=statement)
    raw = provider.generate(system, user, **gen_kw)
    parsed = _parse_json(raw)
    sol = ""
    if parsed and "solution" in parsed:
        sol = str(parsed["solution"]).strip()
    if len(sol) >= 15:
        return sol
    # LLM gave nothing usable -> verified-checks fallback, then ground truth,
    # then a generic method scaffold (proof-type items have no answer/checks).
    checks = (skeleton or {}).get("checks") if isinstance(skeleton, dict) else None
    fallback = render_checks_solution(checks, final_answer)
    if fallback:
        return fallback
    if str(final_answer).strip():
        return f"Réponse finale : {str(final_answer).strip()}."
    if sol:
        return sol
    instr = (skeleton or {}).get("instruction", "") if isinstance(skeleton, dict) else ""
    base = (" " + str(instr).strip()) if instr else ""
    return ("Méthode : identifier la notion en jeu, appliquer le résultat de cours "
            "correspondant étape par étape en justifiant chaque étape, puis conclure." + base).strip()


# --------------------------------------------------------------------------- #
#  Targeted repair of a rejected statement                                    #
# --------------------------------------------------------------------------- #
REPAIRABLE_GATES = {"consistency", "length", "bac_structure", "no_leakage", "self_contained", "closed_world", "solvable",
                    "claims"}

_REPAIR_SYS = {
    "fr": ("Tu corriges un énoncé d'exercice de Bac qui a été rejeté par un vérificateur automatique. Tu ne changes PAS les "
           "mathématiques : tu corriges seulement les points signalés. N'ajoute aucune affirmation nouvelle (« Montrer que… ») "
           "que tu n'as pas vérifiée : si tu dois ajouter des questions, utilise « Calculer », « Déterminer », « Étudier ». "
           "Tu réponds UNIQUEMENT en JSON valide."),
    "en": ("You fix an exam exercise statement that an automatic checker rejected. You do NOT change the mathematics: you only "
           "fix the reported points. Do not add any new assertion ('Show that…') you have not checked: if you must add "
           "questions, use 'Calculate', 'Determine', 'Study'. You answer ONLY with valid JSON."),
}


def _repair_feedback(verdict: dict, skeleton: dict, lang: str) -> str:
    fr = lang != "en"
    gates = verdict.get("gates", {}) or {}
    lines = []
    for name in verdict.get("failed_gates") or []:
        d = (gates.get(name) or {}).get("detail", {}) or {}
        if name == "consistency":
            for a in d.get("missing_anchors", []):
                lines.append((f"- Écris la définition EXACTEMENT ainsi : \\( {a} \\)" if fr
                              else f"- Write the definition EXACTLY as: \\( {a} \\)"))
        elif name == "length":
            lines.append((f"- Il faut au moins {d.get('min_questions')} questions numérotées (il y en a {d.get('n_questions')}) "
                          f"et au moins {d.get('min_words')} mots (il y en a {d.get('n_words')}) : ajoute des sous-questions "
                          f"reliées sur le MÊME objet." if fr else
                          f"- At least {d.get('min_questions')} numbered questions are needed (there are {d.get('n_questions')}) "
                          f"and at least {d.get('min_words')} words (there are {d.get('n_words')}): add linked sub-questions "
                          f"about the SAME object."))
        elif name == "bac_structure":
            lines.append(("- Organise en « Partie A », « Partie B »… et utilise des consignes enchaînées (Montrer que, En déduire, "
                          "Déterminer, Calculer)." if fr else
                          "- Organise it in 'Part A', 'Part B'… and use linked instructions (Show that, Deduce, Determine, "
                          "Calculate)."))
        elif name == "no_leakage":
            vals = ", ".join(map(str, d.get("leaked_numbers", []))) or "?"
            lines.append((f"- Retire de l'énoncé ces valeurs qui sont des réponses : {vals}." if fr
                          else f"- Remove these values, which are answers, from the statement: {vals}."))
        elif name == "self_contained":
            lines.append(("- Supprime toute référence à une figure ou un tableau absent ; écris les données en toutes lettres."
                          if fr else "- Remove any reference to a missing figure or table; write the data out in full."))
        elif name in ("closed_world", "claims"):
            for pb in d.get("problems", [])[:4]:
                lines.append((f"- Affirmation FAUSSE (vérifiée par calcul) : {pb}. Supprime-la, ou remplace « Montrer que » par "
                              f"une question ouverte (« Déterminer… », « Étudier… »)." if fr
                              else f"- FALSE claim (checked by computation): {pb}. Remove it, or replace 'Show that' with an "
                              f"open question ('Determine…', 'Study…')."))
        elif name == "solvable":
            lines.append((f"- Garde toutes les questions du squelette ({d.get('n_skeleton')})." if fr
                          else f"- Keep all the skeleton's questions ({d.get('n_skeleton')})."))
    return "\n".join(lines)


def repair_exercise(provider: LLMProvider, statement: str, questions, verdict: dict, skeleton: dict,
                    lang: str = "fr", **gen_kw) -> dict:
    fb = _repair_feedback(verdict, skeleton, lang)
    if lang == "en":
        user = ("STATEMENT TO FIX:\n" + statement + "\n\nPROBLEMS FOUND BY THE CHECKER:\n" + fb +
                "\n\nMATHEMATICAL CONTRACT (unchanged):\n" + _contract_block(skeleton) +
                '\n\nAnswer with ONE JSON object: {"exercise_statement": "...", "questions": ["...", "..."]} '
                "(double backslashes for LaTeX, no raw line breaks inside values).")
    else:
        user = ("ÉNONCÉ À CORRIGER :\n" + statement + "\n\nPROBLÈMES TROUVÉS PAR LE VÉRIFICATEUR :\n" + fb +
                "\n\nCONTRAT MATHÉMATIQUE (inchangé) :\n" + _contract_block(skeleton) +
                '\n\nRéponds par UN SEUL objet JSON : {"exercise_statement": "...", "questions": ["...", "..."]} '
                "(double antislash pour le LaTeX, pas de vrai saut de ligne dans les valeurs).")
    raw = provider.generate(_REPAIR_SYS.get(lang, _REPAIR_SYS["fr"]), user, **gen_kw)
    parsed = _parse_json(raw)
    if not parsed or "exercise_statement" not in parsed:
        return {"parse_ok": False, "raw": raw, "feedback": fb}
    return {"parse_ok": True, "raw": raw, "feedback": fb,
            "exercise_statement": clean_statement_latex(str(parsed.get("exercise_statement", "")).strip()),
            "questions": [clean_statement_latex(str(q)) for q in (parsed.get("questions") or [])]}


# --------------------------------------------------------------------------- #
#  Robust JSON parsing (reuse the core extractor)                             #
# --------------------------------------------------------------------------- #
def _parse_json(text: str) -> Optional[dict]:
    """Parse the LLM's JSON, tolerant of the ways small models break it.

    Layered strategy, each layer a strict superset of robustness:

    1.  ``mathtutorai_core.extract_json`` (balanced-brace scan + backslash
        hardening) — handles the common LaTeX-escape corruption and code fences.
    2.  If that fails, ``_recover_json`` applies extra LLM-specific repairs
        (strip prose around the object, normalise smart quotes, escape lone
        backslashes and raw newlines *inside* string values, drop trailing
        commas) and retries.
    3.  Last resort: the outermost ``{...}`` slice through the same recovery.

    Real 7B models most often fail on (a) unescaped newlines inside a long
    LaTeX ``exercise_statement`` value, and (b) single-backslash commands that
    survive step 1's global pass but sit next to a valid escape.  ``_recover_json``
    targets both without ever touching a well-formed object.
    """
    if not text:
        return None
    # 1) core extractor
    try:
        from mathtutorai_core import extract_json
        obj = extract_json(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # 2) additional LLM-specific recovery on the whole text
    obj = _recover_json(text)
    if isinstance(obj, dict):
        return obj
    # 3) last resort: outermost {...}, then recover
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        blob = m.group(0)
        try:
            return json.loads(blob)
        except Exception:
            obj = _recover_json(blob)
            if isinstance(obj, dict):
                return obj
    return None


# smart quotes / typographic characters models sometimes emit in JSON
_SMART_QUOTES = {
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2018": "'", "\u2019": "'", "\u00ab": '"', "\u00bb": '"',
}


def _recover_json(text: str) -> Optional[dict]:
    """Best-effort repair + parse for LLM JSON that the core extractor
    could not load.  Returns a dict or None; never raises."""
    if not text:
        return None
    t = text.strip()
    # normalise smart quotes (only the ASCII ones matter for json.loads)
    for bad, good in _SMART_QUOTES.items():
        t = t.replace(bad, good)
    # strip markdown fences and any leading/trailing prose around the object
    t = re.sub(r"```(?:json)?", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    blob = t[start:end + 1]

    for candidate in _json_repair_variants(blob):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _json_repair_variants(blob: str):
    """Yield progressively more aggressive repairs of a JSON-ish blob."""
    # a) as-is
    yield blob
    # b) drop trailing commas before } or ]
    no_trailing = re.sub(r",\s*([}\]])", r"\1", blob)
    yield no_trailing
    # c) escape lone backslashes that are not valid JSON escapes
    #    (\( \frac \theta \left ... -> \\( \\frac ...), keeping \" \\ \/ \uXXXX
    hardened = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", no_trailing)
    yield hardened
    # d) additionally escape raw newlines/tabs that sit *inside* string values
    #    (illegal in JSON) — walk the blob and escape control chars only when
    #    we're inside a double-quoted string.
    yield _escape_ctrl_in_strings(hardened)
    # e) UNIFORM RE-ESCAPE (fixes *mixed* escaping in one value, e.g. a matrix
    #    statement with both \\( and \( for LaTeX).  Blindly doubling every lone
    #    backslash (variant c) over-escapes the already-correct \\( into \\\\(.
    #    Instead: collapse all backslash-runs before a LaTeX/structure char to a
    #    single baseline, then re-double uniformly, then fix inside-string ctrl
    #    chars.  This makes inconsistent model escaping parse cleanly.
    uniform = _uniform_reescape(no_trailing)
    yield uniform
    yield _escape_ctrl_in_strings(uniform)


def _uniform_reescape(blob: str) -> str:
    r"""Normalise inconsistent LaTeX backslash escaping to a single, valid form.

    Small models frequently emit the *same* value with a mix of ``\\(`` (already
    JSON-correct) and ``\(`` (lone).  We collapse any run of backslashes that
    precedes a non-JSON-escape character down to ONE backslash (the single-
    backslash LaTeX baseline), then double every such lone backslash exactly
    once.  Valid JSON escapes (``\"  \\  \/  \b \f \n \r \t  \uXXXX``) are left
    untouched, so a well-formed object is never corrupted.
    """
    if not blob:
        return blob
    # 1) collapse runs of 2+ backslashes that sit before a LaTeX/structure char
    #    (i.e. NOT a valid JSON escape initiator) down to a single backslash.
    blob = re.sub(r'\\{2,}(?!["\\/bfnrtu])', r"\\", blob)
    # 2) now double every lone backslash that is not a valid JSON escape.
    return re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", blob)


def _escape_ctrl_in_strings(blob: str) -> str:
    """Replace raw newlines/tabs/carriage-returns that occur inside JSON string
    literals with their escaped forms, leaving structural whitespace intact."""
    out, in_str, esc = [], False, False
    for ch in blob:
        if in_str:
            if esc:
                out.append(ch)
                esc = False
                continue
            if ch == "\\":
                out.append(ch)
                esc = True
                continue
            if ch == '"':
                in_str = False
                out.append(ch)
                continue
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
            out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_str = True
    return "".join(out)
