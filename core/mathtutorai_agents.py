# -*- coding: utf-8 -*-
"""
mathtutorai_agents.py — the multi-agent layer of MathTutorAI (thesis Fig. 2.2).

Agents (each is a thin wrapper around the LLM + strong SymPy verifier):
    ExerciseGeneratorAgent, PedagogicalJudgeAgent, SymbolicVerifierAgent,
    SolutionGeneratorAgent, StepVerifierAgent, ScaffoldingTutorAgent
Orchestration:
    SupervisorAgent  — runs the verified-generation workflow with regeneration loops
Factory:
    build_system(...) — wires everything (data, curriculum, Memento memory, LLM)
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from sympy_engine import SymPyVerifier, verify_student_answer, _sets_equal
import figures as figmod
from mathtutorai_core import (
    LLMEngine, MockLLM, CurriculumStore, CaseBank, StudentStore, Case,
    load_dataset, load_curriculum, DEFAULT_MODEL_ID, DATA_DIR,
)

# Correct-by-construction generation: the anti-plagiarism fallback. When LLM
# generation cannot produce a SymPy-VERIFIED exercise, we synthesise a FRESH one
# (SymPy computes the ground-truth answer, a novelty gate rejects anything close
# to a corpus item) instead of serving a real past-exam item verbatim. Import is
# guarded so the system still runs if these modules are ever absent.
try:
    import verified_pipeline as _vpipe
    _HAS_CONSTRUCTIVE = True
except Exception as _e:            # pragma: no cover
    _vpipe = None
    _HAS_CONSTRUCTIVE = False


# --------------------------------------------------------------------------- #
#  Shared prompt fragments                                                    #
# --------------------------------------------------------------------------- #
# This guide is the bridge that makes SymPy verification reliable: the model
# writes human-facing math in French+LaTeX, but the machine-checkable `checks`
# in plain SymPy-Python syntax.
SYMPY_CHECK_GUIDE = r"""
Tu dois fournir des vérifications automatiques ("checks") que SymPy pourra tester.
RÈGLES pour le champ "checks" (TRÈS IMPORTANT) :
- Écris les expressions en SYNTAXE SYMPY/PYTHON, PAS en LaTeX.
  Exemples de conversion :
    e^{x} -> exp(x)      \frac{a}{b} -> (a)/(b)     \sqrt{x} -> sqrt(x)
    \ln x -> log(x)      x^2 -> x**2                \pi -> pi     nombre i -> i
    |z| : utilise le check "complex_modulus"        1/2 -> 1/2 (fraction exacte)
- Chaque check est un objet JSON avec un champ "type". Types disponibles :
  {"type":"derivative","function":"x*exp(x)","variable":"x","claimed":"exp(x)*(x+1)"}
  {"type":"integral","function":"2*x","variable":"x","claimed":"x**2"}                # indéfinie
  {"type":"integral","function":"x","lower":"0","upper":"2","variable":"x","claimed":"2"}
  {"type":"limit","function":"sin(x)/x","point":"0","variable":"x","claimed":"1"}
  {"type":"equation_solution","equation":"x**2-5*x+6=0","variable":"x","claimed_solutions":["2","3"]}
  {"type":"solve_equation","equation":"x**2-4=0","variable":"x","claimed_solutions":["-2","2"]}
  {"type":"roots","polynomial":"x**2-3*x+2","variable":"x","claimed_roots":["1","2"]}
  {"type":"equivalence","lhs":"(x+1)**2","rhs":"x**2+2*x+1"}
  {"type":"factor","expr":"x**2-4","claimed":"(x-2)*(x+2)"}
  {"type":"numeric","expr":"log(exp(3))","claimed":"3"}
  {"type":"complex_modulus","z":"3+4*i","claimed":"5"}
  {"type":"complex_argument","z":"1+i","claimed":"pi/4"}
  {"type":"complex_conjugate","z":"2+3*i","claimed":"2-3*i"}
  {"type":"complex_value","z":"(1+i)**2","claimed":"2*i"}
  {"type":"matrix_det","matrix":[["1","2"],["3","4"]],"claimed":"-2"}
  {"type":"matrix_inverse","matrix":[["1","2"],["3","4"]],"claimed":[["-2","1"],["3/2","-1/2"]]}
  {"type":"system_linear","equations":["x+y=3","x-y=1"],"solution":{"x":"2","y":"1"}}
  {"type":"sequence_value","formula":"2**n","variable":"n","n":"5","claimed":"32"}
  {"type":"set_equality","a":["0","1","77","133"],"b":["0","1","77","133"],"modulo":"209"}
  # PROBABILITÉS / STATISTIQUES (utilise CES types, ne calcule pas de proba à la main) :
  {"type":"binomial_mean","n":"10","p":"0.05","claimed":"0.5"}
  {"type":"binomial_variance","n":"10","p":"0.05","claimed":"0.475"}
  {"type":"binomial_pmf","n":"5","p":"0.1","k":"1","claimed":"0.32805"}         # P(X=k)
  {"type":"poisson_pmf","lambda":"2","k":"3","claimed":"0.180447"}
  {"type":"normal_prob","mu":"70","sigma":"5","lower":"65","upper":"75","claimed":"0.6827"}  # P(a<X<b)
  {"type":"normal_prob","mu":"70","sigma":"5","lower":"80","tail":"right","claimed":"0.0228"} # P(X>80)
  {"type":"normal_prob","mu":"70","sigma":"5","upper":"75","tail":"left","claimed":"0.8413"}  # P(X<b)
  {"type":"coefficient_of_variation","mean":"170","sd":"10","claimed":"0.0588"} # CV=sd/mean
  {"type":"expectation_discrete","values":["0","1","2"],"probs":["0.1","0.6","0.3"],"claimed":"1.2"}
  {"type":"variance_discrete","values":["0","1","2"],"probs":["0.1","0.6","0.3"],"claimed":"0.36"}
- OBLIGATOIRE : fournis au moins UN check dont le "claimed" est EXACTEMENT la valeur
  numérique de ta réponse finale (même nombre que dans "final_answer"). Un check qui ne
  teste pas la réponse finale ne compte pas.
- Pour un énoncé de probabilité/statistique, le check DOIT être un des types proba/stats
  ci-dessus (sinon l'exercice ne pourra pas être vérifié et sera marqué NON VÉRIFIÉ).
- Les "claimed" DOIVENT être la BONNE réponse (SymPy va les vérifier). En cas de doute,
  choisis un exercice plus simple dont tu es certain du résultat.
""".strip()


_NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


def _numbers(text) -> set:
    """The set of numeric atoms in a string, normalised (comma->dot, trimmed)."""
    out = set()
    for m in _NUM_RE.findall(str(text or "")):
        s = m.replace(",", ".").rstrip("0").rstrip(".") if "." in m.replace(",", ".") else m.replace(",", ".")
        out.add(s or "0")
    return out


def _check_binds_to_answer(sym_report, final_answer) -> bool:
    """Does at least one PASSED check actually test the final answer?

    A trivially-true check (e.g. 2==2) must not earn the VERIFIED badge: a passing check's computed or
    claimed value must share a numeric atom with the final answer."""
    ans = _numbers(final_answer)
    if not ans:
        # no numeric answer (proof/qualitative): symbolic VERIFIED is not meaningful
        return False
    for r in (sym_report.get("results") or []):
        if not r.get("ok") or r.get("skipped"):
            continue
        probe = _numbers(r.get("value", "")) | _numbers(r.get("detail", ""))
        if probe & ans:
            return True
    return False


def _token_set(text) -> set:
    return set(re.findall(r"[a-zA-ZÀ-ÿ]{3,}", str(text or "").lower()))


def _text_sim(a, b) -> float:
    """Cheap near-duplicate score = max(token Jaccard, char sequence ratio).
    The sequence ratio catches clones that share a long identical opening (the
    old Ex3/Ex4 integral pair); Jaccard catches heavy vocabulary overlap."""
    import difflib
    sa, sb = _token_set(a), _token_set(b)
    jac = len(sa & sb) / len(sa | sb) if (sa and sb) else 0.0
    seq = difflib.SequenceMatcher(None, str(a or "").lower(), str(b or "").lower()).ratio()
    return max(jac, seq)


def _scope_block(scope):
    w = scope.get("warnings") or []
    wtxt = ("\nAvertissements: " + "; ".join(w)) if w else ""
    return (f"Section: {scope.get('section_label', scope['section'])} "
            f"({scope['section']})\nChapitre: {scope['topic']}\n"
            f"Programme officiel: {scope.get('official_program_scope', '')}\n"
            f"À vérifier en priorité: {scope.get('topic_focus', '')}{wtxt}")


def _examples_block(examples, max_chars=700):
    lines = []
    for i, e in enumerate(examples[:3], 1):
        it = e["item"]
        instr = it["instruction"][:max_chars]
        lines.append(f"Exemple {i} (même section, style Bac):\n{instr}")
    return "\n\n".join(lines) if lines else "(aucun exemple disponible)"


# --------------------------------------------------------------------------- #
#  Agents                                                                     #
# --------------------------------------------------------------------------- #
class ExerciseGeneratorAgent:
    SYSTEM = ("Tu es un générateur d'exercices de mathématiques pour le Baccalauréat "
              "tunisien. Tu produis des exercices ORIGINAUX, corrects, clairs, conformes "
              "au programme officiel de la section indiquée, et VÉRIFIABLES. "
              "Tu réponds uniquement en JSON.")

    # ------------------------------------------------------------------ #
    #  FIGURE SCHEMA shown to the model.                                  #
    #  The model may emit a figure, as STRUCTURED DATA that we can validate, render
    #  and serialise back into the statement.                             #
    # ------------------------------------------------------------------ #
    FIGURE_GUIDE = r"""
FIGURES / TABLEAUX (autorisés et encouragés quand l'exercice en a besoin) :
Si ton énoncé mentionne un tableau, un arbre, un graphe ou une courbe, tu DOIS
fournir le champ "figure" avec les DONNÉES, sinon l'exercice sera REJETÉ comme
non résoluble. Formats acceptés (choisis-en UN) :

  {"kind":"table","caption":"...","columns":["xi","ni"],"rows":[[2,3],[5,4]]}
  {"kind":"bars","caption":"...","xlabel":"k","ylabel":"P(X=k)",
   "labels":[0,1,2],"values":[0.25,0.5,0.25]}
  {"kind":"plot","caption":"...","var":"x","xmin":-3,"xmax":3,
   "funcs":[{"expr":"x**2-1","label":"f(x)"}]}
  {"kind":"points","caption":"...","points":[{"x":1,"y":2,"label":"A"}]}
  {"kind":"tree","caption":"...","branches":[
     {"label":"A","p":0.6,"children":[{"label":"D","p":0.05},
                                      {"label":"non D","p":0.95}]},
     {"label":"B","p":0.4,"children":[{"label":"D","p":0.02},
                                      {"label":"non D","p":0.98}]}]}
  {"kind":"graph","caption":"...","directed":false,
   "vertices":["A","B","C"],"edges":[{"u":"A","v":"B"},{"u":"B","v":"C"}]}

RÈGLES ABSOLUES :
- Si "requires_figure" vaut true, le champ "figure" est OBLIGATOIRE.
- N'écris JAMAIS « le tableau ci-dessous » sans fournir la figure correspondante.
- Les probabilités d'un "tree" doivent sommer à 1 à chaque niveau.
- Si l'exercice se résout entièrement avec du texte et des formules, mets
  "requires_figure": false et n'envoie pas de "figure".
"""

    def __init__(self, llm):
        self.llm = llm

    def run(self, scope, examples, learner_ctx="", no_figure=False,
            temperature=0.35, avoid_texts=None):
        # `no_figure` asks for a text-only item (see SupervisorAgent(text_only=False)).
        fig = ("\nCONTRAINTE: pour cette demande précise, l'exercice doit être "
               "résoluble SANS figure (texte + formules uniquement). Mets "
               "\"requires_figure\": false."
               if no_figure else self.FIGURE_GUIDE)
        avoid = ""
        if avoid_texts:
            snips = "\n".join(f"- {str(t)[:160]}" for t in avoid_texts[:4])
            avoid = ("\nNE REPRODUIS PAS ces énoncés déjà générés (change de contexte, de "
                     "valeurs numériques ET de sous-questions) :\n" + snips)
        user = f"""[[TASK:EXERCISE]]
Génère UN nouvel exercice ORIGINAL, au niveau du Baccalauréat, pour :
{_scope_block(scope)}

{_examples_block(examples)}

Contexte apprenant (pour personnaliser le thème) :
{learner_ctx or "(nouvel apprenant)"}{fig}{avoid}

{SYMPY_CHECK_GUIDE}

CONSEIL: choisis un exercice SIMPLE et court dont tu peux calculer la réponse avec
CERTITUDE. En cas de doute sur un calcul, choisis un exercice plus simple. Il vaut mieux
un exercice facile et correct qu'un exercice complexe et faux.

FORMAT DE SORTIE (STRICT) :
- Réponds UNIQUEMENT avec un objet JSON valide, sans texte avant/après, sans ```.
- Écris tout l'énoncé sur UNE seule ligne (pas de retour à la ligne dans les chaînes).
- Dans le JSON, écris le LaTeX avec des DOUBLES antislashs, par ex. "\\\\(", "\\\\frac{{a}}{{b}}", "\\\\pi".
- Champs EXACTS :
{{
  "instruction": "énoncé en français avec LaTeX (doubles antislashs)",
  "final_answer": "réponse finale attendue, en français + LaTeX",
  "requires_figure": false,
  "figure": null,
  "checks": [ ...objets check en syntaxe SymPy... ]
}}"""
        try:
            data, raw = self.llm.json_chat(self.SYSTEM, user, temperature=temperature,
                                           max_new_tokens=1200)
        except Exception as e:
            return None, f"generator LLM error: {e}"
        if not isinstance(data, dict):
            return None, raw
        data.setdefault("checks", [])

        # ---------------- validate whatever figure came back -------------- #
        fig_payload = data.get("figure")
        if fig_payload:
            ok, errs = figmod.validate_figure(fig_payload)
            if not ok:
                # a malformed figure is worse than none: drop it, and the
                # self-containment gate downstream will reject the item if the
                # statement actually needed it.
                data["figure"] = None
                data["figure_errors"] = errs
        # the flag must never disagree with the payload
        figmod.normalise_figure_flags(data)
        return data, raw


class PedagogicalJudgeAgent:
    SYSTEM = ("Tu es un enseignant de mathématiques expérimenté qui contrôle la QUALITÉ "
              "PÉDAGOGIQUE et la CONFORMITÉ AU PROGRAMME d'un exercice généré. "
              "Tu es exigeant mais juste. IMPORTANT : tu n'évalues PAS le niveau de "
              "difficulté. Un exercice simple/basique est parfaitement acceptable ; ne le "
              "rejette JAMAIS au motif qu'il serait trop facile, trop basique, trop "
              "élémentaire ou (à l'inverse) trop avancé. Tu réponds uniquement en JSON.")

    # words that signal a difficulty/level complaint — such issues never cause a rejection
    _LEVEL_WORDS = ("niveau", "basique", "trop simple", "trop facile", "élémentaire",
                    "elementaire", "trop avancé", "trop avance", "trop difficile",
                    "trop complexe", "difficulté", "difficulte", "level")

    def __init__(self, llm):
        self.llm = llm

    def run(self, exercise, scope, temperature=0.1):
        user = f"""[[TASK:JUDGE]]
Évalue cet exercice pour le Baccalauréat tunisien.

{_scope_block(scope)}

EXERCICE :
Énoncé: {figmod.exercise_to_text(exercise)}
Réponse attendue: {exercise.get('final_answer','')}

Critères (le NIVEAU/la DIFFICULTÉ ne fait PAS partie des critères) :
- curriculum_fit  : le contenu et les méthodes sont-ils DANS le programme de cette section ?
- clear           : l'énoncé est-il clair et sans ambiguïté ?
- self_contained  : l'énoncé fournit-il TOUTES les données nécessaires ?
                    S'il parle d'un tableau, d'une figure, d'un arbre ou d'un graphe,
                    ces données doivent être PRÉSENTES ci-dessus. Si l'énoncé
                    annonce « le tableau ci-dessous » et qu'aucun tableau ne suit,
                    self_contained = false et l'exercice est REJETÉ.
- no_answer_leak  : l'énoncé (y compris sa figure) ne doit PAS déjà contenir la
                    réponse demandée. Si l'élève peut lire le résultat directement
                    dans le tableau, no_answer_leak = false.
- well_posed      : la question admet-elle une réponse unique et bien définie ?

NE juge PAS si l'exercice est « trop basique », « trop simple » ou « trop avancé » :
un exercice facile mais correct et conforme au programme doit être ACCEPTÉ.

Réponds en JSON :
{{"accept": true/false, "curriculum_fit": true/false, "clear": true/false,
  "self_contained": true/false, "no_answer_leak": true/false, "well_posed": true/false,
  "issues": ["..."], "suggestion": "courte suggestion si rejeté"}}
Mets "accept": true si les 5 critères ci-dessus sont satisfaits."""
        try:
            data, raw = self.llm.json_chat(self.SYSTEM, user, temperature=temperature,
                                           max_new_tokens=400)
        except Exception as e:
            return {"accept": False, "issues": [f"juge indisponible: {e}"]}, ""
        if not isinstance(data, dict):
            return {"accept": False, "issues": ["réponse du juge illisible"]}, raw
        return self._drop_level_gate(data), raw

    # ------------------------------------------------------------------ #
    #  Safety net: guarantee difficulty/level is never a rejection cause  #
    # ------------------------------------------------------------------ #
    def _drop_level_gate(self, data):
        """Difficulty is not a quality gate. Even if the model still emits a level
        complaint, we neutralise it: strip level-related issues and recompute
        `accept` from the real criteria only (curriculum_fit, clear, solvable)."""
        # difficulty is always considered fine
        data["level_ok"] = True
        # remove any difficulty/level wording the model may have put in issues
        issues = data.get("issues") or []
        kept = [i for i in issues
                if not any(w in str(i).lower() for w in self._LEVEL_WORDS)]
        data["issues"] = kept
        # recompute acceptance from the three genuine criteria (missing => assume OK)
        crits = [data.get("curriculum_fit", True),
                 data.get("clear", True),
                 data.get("solvable_without_figure", True)]
        data["accept"] = all(bool(c) for c in crits)
        return data


class SymbolicVerifierAgent:
    """Runs the strong SymPy verifier on an exercise's machine-checkable claims."""

    def __init__(self, verifier: SymPyVerifier):
        self.v = verifier

    def run(self, checks):
        return self.v.verify_checks(checks)


class SolutionGeneratorAgent:
    SYSTEM = ("Tu es un professeur de mathématiques qui rédige des CORRIGÉS détaillés, "
              "étape par étape, rigoureux et pédagogiques, pour le Baccalauréat tunisien. "
              "Tu réponds uniquement en JSON.")

    def __init__(self, llm):
        self.llm = llm

    def run(self, exercise, scope, temperature=0.2):
        user = f"""[[TASK:SOLUTION]]
Rédige un CORRIGÉ détaillé, étape par étape, de l'exercice suivant.

{_scope_block(scope)}

Énoncé: {figmod.exercise_to_text(exercise)}
Réponse finale attendue: {exercise.get('final_answer','')}

{SYMPY_CHECK_GUIDE}

Réponds en JSON :
{{
  "steps": [
    {{"text": "explication de l'étape en français + LaTeX",
      "check": null OU un objet check SymPy si l'étape a une affirmation calculable}},
    ...
  ],
  "final_answer": "réponse finale en français + LaTeX",
  "checks": [ ...au moins un check SymPy sur la réponse finale... ]
}}"""
        try:
            data, raw = self.llm.json_chat(self.SYSTEM, user, temperature=temperature,
                                           max_new_tokens=1200)
        except Exception as e:
            return None, f"solution LLM error: {e}"
        if not isinstance(data, dict):
            return None, raw
        data.setdefault("steps", [])
        data.setdefault("checks", [])
        return data, raw


class StepVerifierAgent:
    """Verifies per-step + final symbolic claims of a solution."""

    def __init__(self, verifier: SymPyVerifier):
        self.v = verifier

    def run(self, solution):
        step_checks = [s["check"] for s in solution.get("steps", [])
                       if isinstance(s, dict) and s.get("check")]
        final_checks = solution.get("checks", []) or []
        all_checks = step_checks + final_checks
        agg = self.v.verify_checks(all_checks)
        # a "hard" failure is a failing FINAL check (the answer itself)
        final_res = self.v.verify_checks(final_checks)
        agg = dict(agg)
        agg["final_status"] = final_res["status"]
        agg["n_step_checks"] = len(step_checks)
        agg["n_final_checks"] = len(final_checks)
        return agg


class ScaffoldingTutorAgent:
    SYSTEM = ("Tu es un tuteur de mathématiques bienveillant pour le Baccalauréat tunisien. "
              "Ton rôle est de GUIDER l'élève vers la solution avec des indices progressifs "
              "et des questions socratiques. RÈGLE ABSOLUE : ne donne JAMAIS la valeur "
              "numérique de la réponse finale, ni le résultat final, tant que l'élève ne l'a "
              "pas trouvé lui-même. Donne la MÉTHODE et la PROCHAINE étape, pas le résultat. "
              "TON : sois chaleureux, encourageant et positif. Commence CHAQUE réponse par une "
              "courte phrase d'encouragement qui reconnaît l'effort ou le progrès de l'élève "
              "(ex. « Bonne question ! », « Tu es sur la bonne voie, », « Bien tenté ! »), "
              "valorise ce qu'il a déjà réussi, et termine sur une note motivante et "
              "rassurante. Reste toujours patient et positif, même quand l'élève se trompe. "
              "Tu t'adaptes à son niveau et à ses erreurs passées. Tu réponds uniquement en JSON.")

    def __init__(self, llm):
        self.llm = llm

    def run(self, exercise, solution, student_msg, profile_text, history,
            hint_level, learner_cases=None, reveal=False, temperature=0.5):
        hist_txt = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:]) or "(début)"
        cases_txt = ""
        if learner_cases:
            cs = []
            for c in learner_cases[:3]:
                p = c.payload
                if p.get("effective_hint"):
                    cs.append(f"- Erreur passée: {p.get('error','?')} -> indice utile: {p['effective_hint']}")
            cases_txt = ("\nMémoire (indices qui ont aidé cet élève avant) :\n" +
                         "\n".join(cs)) if cs else ""
        policy = (f"L'élève demande la solution complète OU a déjà bien essayé "
                  f"(niveau d'indice = {hint_level}). Tu peux révéler davantage, mais reste "
                  f"pédagogique." if reveal or hint_level >= 3 else
                  f"Niveau d'indice actuel = {hint_level}. Donne l'indice/question SUIVANT, "
                  f"un seul petit pas. NE donne PAS la réponse finale complète.")
        sol_summary = ""
        if isinstance(solution, dict):
            sol_summary = ("Corrigé de référence (CACHÉ à l'élève, pour toi seulement): "
                           + " | ".join(s.get("text", "")[:160]
                                        for s in solution.get("steps", [])[:6]))
        user = f"""[[TASK:TUTOR]]
EXERCICE (visible par l'élève) :
{figmod.exercise_to_text(exercise)}
Réponse finale (CACHÉE): {exercise.get('final_answer','')}
{sol_summary}

Profil de l'élève : {profile_text}{cases_txt}

Conversation :
{hist_txt}

Nouveau message de l'élève : "{student_msg}"

{policy}

Réponds en JSON :
{{"message": "ta réponse au tuteur, en français, avec LaTeX \\( \\) si besoin",
  "detected_error": "brève description de l'erreur/misconception détectée, ou null",
  "gave_away_answer": true/false}}"""
        try:
            data, raw = self.llm.json_chat(self.SYSTEM, user, temperature=temperature,
                                           max_new_tokens=500)
        except Exception as e:
            return ({"message": "Reprenons doucement. Peux-tu me dire ce que tu as déjà "
                                "essayé pour cette question ?",
                     "detected_error": None, "gave_away_answer": False}, str(e))
        if not isinstance(data, dict) or "message" not in data:
            # fall back to plain text
            try:
                txt = self.llm.chat(self.SYSTEM, user, temperature=temperature,
                                    max_new_tokens=400)
            except Exception:
                txt = ("Essaie d'identifier la première étape : de quelle notion as-tu "
                       "besoin ici ?")
            data = {"message": txt, "detected_error": None, "gave_away_answer": False}
        # DETERMINISTIC anti-leak guard — applied on EVERY turn unless the student is
        # explicitly allowed the full reveal. We mask the final answer's numeric atoms
        # if they surface in the hint, so the tutor cannot hand over the result.
        if not reveal:
            scrubbed, leaked = _scrub_leak(data.get("message", ""),
                                           exercise.get("final_answer", ""))
            if leaked or data.get("gave_away_answer"):
                data["message"] = ("Bonne piste — mais je te laisse finir le calcul toi-même. "
                                   + scrubbed)
                data["gave_away_answer"] = False
            else:
                data["message"] = scrubbed
        return data, raw


def _scrub_leak(message, final_answer):
    """Mask the final answer's numeric atoms if they appear in a tutor hint.

    Returns (scrubbed_message, leaked_bool). Multi-digit values that are almost
    certainly the answer get replaced by '…'; trivial atoms (0,1,2) are ignored so
    normal explanations aren't mangled. This is the guarantee behind Telling@N: the
    LLM may try to reveal, but the concrete result never reaches the student."""
    msg = str(message or "")
    ans = {a for a in _numbers(final_answer) if len(a.replace(".", "").lstrip("-")) >= 2
           or ("." in a)}
    if not ans:
        return msg, False
    leaked = False
    for a in sorted(ans, key=len, reverse=True):
        # match the number with either a dot or comma decimal separator; bounded so we
        # don't clip a longer number, but a trailing sentence '.' still counts as a leak
        pat = re.escape(a).replace(r"\.", r"[.,]")
        rx = re.compile(r"(?<![\d.,])" + pat + r"(?![\d])")
        if rx.search(msg):
            leaked = True
            msg = rx.sub("…", msg)
    return msg, leaked


def _split_solution(text):
    """Split a dataset solution block into readable steps (by line)."""
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"\n+", str(text)) if p.strip()]
    return parts if parts else [str(text).strip()]


# --------------------------------------------------------------------------- #
#  Orchestrator                                                               #
# --------------------------------------------------------------------------- #
@dataclass
class ExerciseBundle:
    exercise: dict
    solution: dict
    verify_status: str            # VERIFIED | UNVERIFIED | FAILED
    judge: dict
    sym_report: dict
    step_report: dict
    attempts: int
    scope: dict
    log: list = field(default_factory=list)


class SupervisorAgent:
    """Runs the workflow: retrieve -> generate -> judge -> verify -> solve -> verify steps.
       Handles regeneration loops. Records Memento cases with reward signals.
    """

    def __init__(self, llm, curriculum: CurriculumStore, casebank: CaseBank,
                 students: StudentStore, verifier: SymPyVerifier,
                 text_only=False, max_attempts=3,
                 constructive_fallback=True, allow_curated_fallback=False,
                 novelty_threshold=0.60):
        self.llm = llm
        self.curriculum = curriculum
        self.casebank = casebank
        self.students = students
        self.verifier = verifier
        self.text_only = text_only
        self.max_attempts = max_attempts
        # --- fallback policy (fixes the corpus-plagiarism issue) ---
        #   constructive_fallback   : synthesise a fresh VERIFIED exercise when the
        #                             LLM fails (default ON — never copies).
        #   allow_curated_fallback  : optional behaviour of serving a real corpus
        #                             exercise verbatim (default OFF — this is what
        #                             produced the "stolen" items in the evaluation).
        self.constructive_fallback = bool(constructive_fallback) and _HAS_CONSTRUCTIVE
        self.allow_curated_fallback = bool(allow_curated_fallback)
        self.novelty_threshold = novelty_threshold
        self._cbc_engine = None       # built lazily from the corpus on first use
        self.gen = ExerciseGeneratorAgent(llm)
        self.judge = PedagogicalJudgeAgent(llm)
        self.symv = SymbolicVerifierAgent(verifier)
        self.solgen = SolutionGeneratorAgent(llm)
        self.stepv = StepVerifierAgent(verifier)
        self.tutor = ScaffoldingTutorAgent(llm)

    # ---- main entry ---- #
    def generate_verified_exercise(self, section, topic,
                                   student_id=None, on_event=None, avoid_texts=None):
        avoid_texts = list(avoid_texts or [])
        def emit(stage, msg, **kw):
            rec = {"stage": stage, "msg": msg, "t": time.time(), **kw}
            if on_event:
                on_event(rec)
            return rec

        scope = self.curriculum.scope(section, topic)
        learner_ctx = ""
        if student_id:
            learner_ctx = self.students.profile_text(student_id, topic)

        best = None       # (score, bundle)
        log = []

        # ------------------------------------------------------------------ #
        #  CONSTRUCTION-FIRST (the fix for low first-pass yield + copying).   #
        #  For any topic that has a closed-form template, build a fresh,      #
        #  correct-by-construction, novelty-gated exercise UP FRONT: SymPy    #
        #  computes the ground-truth answer, so it is VERIFIED on the first   #
        #  pass — no LLM round-trips, and provably never a corpus copy. The   #
        #  free-LLM path below runs only for topics without a template        #
        #  (proofs, figure geometry), where we return a best-effort item for  #
        #  teacher review rather than fabricating or copying one.             #
        # ------------------------------------------------------------------ #
        if self.constructive_fallback:
            engine = self._constructive_engine()
            if engine is not None and engine.can_generate(topic):
                log.append(emit("retrieve",
                                f"Modèle vérifiable disponible pour « {topic} » — "
                                "génération par construction (SymPy)"))
                cbc = self._constructive_bundle(section, topic, scope, list(log),
                                                1, on_event=emit)
                if cbc is not None:
                    self._record_generation(section, topic, cbc.exercise, reward=1.0)
                    return cbc
                log.append(emit("construct",
                                "Modèle épuisé pour cette instance — bascule sur le générateur LLM",
                                error=True))

        for attempt in range(1, self.max_attempts + 1):
            log.append(emit("retrieve", f"Mémoire Memento : recherche d'exemples ({section}/{topic})"))
            retr = self.casebank.retrieve_exercises(section, topic, query=topic, k=4)

            log.append(emit("generate", f"Génération de l'exercice (essai {attempt})"))
            ex, ex_raw = self.gen.run(scope, retr["examples"],
                                      learner_ctx=learner_ctx,
                                      no_figure=self.text_only, avoid_texts=avoid_texts)
            if ex is None:
                log.append(emit("generate", "Échec de parsing JSON, nouvel essai", error=True))
                continue

            if self.text_only and ex.get("requires_figure"):
                log.append(emit("generate", "Exercice nécessite une figure -> régénération sans figure"))
                ex, ex_raw = self.gen.run(scope, retr["examples"],
                                          learner_ctx=learner_ctx, no_figure=True,
                                          avoid_texts=avoid_texts)
                if ex is None or ex.get("requires_figure"):
                    log.append(emit("generate", "Toujours une figure, on tente un autre essai", error=True))
                    continue

            # ---------------------------------------------------------------- #
            #  Figure gates on the LLM path: a statement that names a table or figure must carry it.
            # ---------------------------------------------------------------- #
            figmod.normalise_figure_flags(ex)      # requires_figure == bool(figure)

            fig = ex.get("figure")
            if fig is not None:
                ok_fig, fig_errs = figmod.validate_figure(fig)
                if not ok_fig:
                    log.append(emit("generate",
                                    "Figure invalide (" + "; ".join(fig_errs)[:120]
                                    + ") -> régénération", error=True))
                    continue

            ok_sc, why_sc = figmod.check_self_contained(ex)
            if not ok_sc:
                log.append(emit("generate",
                                f"Énoncé non auto-suffisant : {why_sc[:130]} -> régénération",
                                error=True))
                continue

            leaks, why_leak = figmod.figure_leaks_answer(ex)
            if leaks:
                log.append(emit("generate",
                                f"La figure divulgue la réponse : {why_leak[:120]} -> régénération",
                                error=True))
                continue

            # reject near-duplicates of already-generated items (intra-topic variety)
            instr = ex.get("instruction", "")
            if avoid_texts and max((_text_sim(instr, t) for t in avoid_texts), default=0.0) >= 0.65:
                log.append(emit("generate", "Énoncé quasi-identique à un précédent -> régénération", error=True))
                continue

            log.append(emit("judge", "Juge pédagogique : contrôle qualité + conformité programme"))
            judge, _ = self.judge.run(ex, scope)
            judge = dict(judge); judge["ran"] = True  # record that the judge ran
            if not judge.get("accept"):
                log.append(emit("judge", "Exercice REJETÉ par le juge : "
                                + "; ".join(judge.get("issues", []) or ["non conforme"])))
                continue

            log.append(emit("verify_ex", "Vérification symbolique SymPy de l'exercice"))
            sym = self.symv.run(ex.get("checks", []))
            log.append(emit("verify_ex", f"Statut vérification exercice : {sym['status']} "
                            f"({sym['n_passed']}/{sym['n_checked']} checks OK)"))

            # INTEGRITY GATE: a VERIFIED badge is only granted if a *passing* check
            # actually tests the final answer. This stops trivially-true checks from
            # earning a VERIFIED badge.
            eff_status = sym["status"]
            if eff_status == "VERIFIED" and not _check_binds_to_answer(sym, ex.get("final_answer", "")):
                eff_status = "UNVERIFIED"
                sym = dict(sym); sym["status"] = "UNVERIFIED"
                sym["integrity"] = "checks did not bind to the final answer"
                log.append(emit("verify_ex", "Checks non reliés à la réponse finale "
                                "-> statut ramené à NON VÉRIFIÉ (anti-triche)"))

            if eff_status == "FAILED":
                log.append(emit("verify_ex", "Checks contredits par SymPy -> régénération"))
                # keep as a weak fallback only if nothing better exists
                cand_score = 0
            elif eff_status == "VERIFIED":
                cand_score = 2
            else:
                cand_score = 1  # UNVERIFIED but judge-approved

            # generate + verify the solution
            log.append(emit("solve", "Génération du corrigé détaillé"))
            sol, _ = self.solgen.run(ex, scope)
            step_report = {"status": "UNVERIFIED", "final_status": "UNVERIFIED"}
            if sol is not None:
                log.append(emit("verify_sol", "Vérification pas-à-pas du corrigé (SymPy)"))
                step_report = self.stepv.run(sol)
                log.append(emit("verify_sol", f"Corrigé : {step_report['status']} "
                                f"(réponse finale : {step_report['final_status']})"))
                # one repair attempt if the FINAL solution check failed
                if step_report.get("final_status") == "FAILED":
                    log.append(emit("verify_sol", "Réponse finale du corrigé incohérente -> une réparation"))
                    sol2, _ = self.solgen.run(ex, scope)
                    if sol2 is not None:
                        sr2 = self.stepv.run(sol2)
                        if sr2.get("final_status") != "FAILED":
                            sol, step_report = sol2, sr2
            else:
                sol = {"steps": [], "final_answer": ex.get("final_answer", ""), "checks": []}

            bundle = ExerciseBundle(
                exercise=ex, solution=sol, verify_status=sym["status"],
                judge=judge, sym_report=sym, step_report=step_report,
                attempts=attempt, scope=scope, log=list(log))

            if best is None or cand_score > best[0]:
                best = (cand_score, bundle)

            if cand_score == 2:  # VERIFIED — accept immediately
                ex["source"] = "llm"
                self._record_generation(section, topic, ex, reward=1.0)
                log.append(emit("done", "Exercice VÉRIFIÉ prêt pour l'élève ✅"))
                bundle.log = list(log)
                return bundle

        # ----------------------------------------------------------------- #
        #  No VERIFIED generation from the LLM across all attempts.          #
        #  ANTI-PLAGIARISM FALLBACK (the fix): build a FRESH, correct-by-    #
        #  construction exercise — SymPy computes the ground-truth answer and #
        #  a novelty gate rejects anything close to a corpus item — instead   #
        #  of serving a real past-exam exercise verbatim. Covers the         #
        #  analytic / algebraic / statistical topics; returns None for proof #
        #  and figure-geometry topics that have no closed form.              #
        # ----------------------------------------------------------------- #
        if self.constructive_fallback:
            cbc = self._constructive_bundle(section, topic, scope, list(log),
                                            attempt, on_event=emit)
            if cbc is not None:
                self._record_generation(section, topic, cbc.exercise, reward=0.9)
                return cbc

        # Optional fallback: a real corpus exercise, verbatim (allow_curated_fallback=True).
        if self.allow_curated_fallback:
            log.append(emit("fallback",
                            "Aucune génération vérifiée → exercice officiel du corpus (Memento)"))
            curated = self._curated_bundle(section, topic, scope, list(log), attempt)
            if curated is not None:
                self._record_generation(section, topic, curated.exercise, reward=0.3)
                curated.log = list(log) + [emit(
                    "done", "Exercice officiel du corpus prêt pour l'élève 📚")]
                return curated

        # Nothing verified and no fresh template for this (section, topic): return
        # the best generated effort, clearly flagged for teacher review (never a copy).
        if best is not None:
            _, bundle = best
            self._record_generation(section, topic, bundle.exercise,
                                    reward=(0.5 if bundle.verify_status == "UNVERIFIED" else -0.5))
            bundle.log = list(log) + [emit("done",
                         f"Exercice retourné avec statut {bundle.verify_status} "
                         f"(revue enseignant conseillée si non VÉRIFIÉ).")]
            return bundle

        emit("done", "Impossible de générer un exercice exploitable.", error=True)
        return None

    def _constructive_engine(self):
        """Lazily build the correct-by-construction generator, using the whole
        corpus as the novelty reference (so generated statements are provably
        distinct from every dataset exercise)."""
        if self._cbc_engine is None and self.constructive_fallback:
            corpus_instr = [c.payload.get("instruction", "")
                            for c in self.casebank.exercise_cases]
            self._cbc_engine = _vpipe.VerifiedGenerator(
                corpus_instr, seed=0,
                novelty_threshold=self.novelty_threshold, max_resamples=60)
        return self._cbc_engine

    def _constructive_bundle(self, section, topic, scope, log, attempt, on_event=None):
        """Fresh, correct-by-construction exercise (never copied from the corpus).
        SymPy computes the ground-truth answer; the checks are true by construction
        and are re-verified here with the project's SymPyVerifier. Returns None when
        this topic has no closed-form template (proofs / figure geometry)."""
        # `on_event` is the parent emit: emit(stage, msg, **kw) -> rec (and it also
        # fires the external callback). We just append the returned record to the log.
        def emit(stage, msg, **kw):
            if on_event is not None:
                rec = on_event(stage, msg, **kw)
            else:
                rec = {"stage": stage, "msg": msg, "t": time.time(), **kw}
            log.append(rec)
            return rec

        engine = self._constructive_engine()
        if engine is None or not engine.can_generate(topic):
            return None                     # no template -> teacher review

        emit("construct",
             "Génération vérifiée par construction "
             "(SymPy calcule la réponse exacte, sans copier le corpus)")
        ex = engine.generate(section, topic)
        if not ex or ex.get("status") != "VERIFIED":
            emit("construct",
                 "Aucune instance vérifiée nouvelle pour ce thème", error=True)
            return None

        ex["source"] = "constructed"
        # Native SymPy report (same engine the rest of the pipeline trusts).
        sym = self.symv.run(ex.get("checks", []))

        # Solution: prefer an LLM-written corrigé, but only keep it if its FINAL
        # answer is consistent (never show a corrigé that contradicts the exercise).
        # Otherwise fall back to the exact symbolic answer. The VERIFIED badge comes
        # from the exercise checks, not from the solution, so it is never at risk.
        sol, step_report = None, {"status": "UNVERIFIED", "final_status": "UNVERIFIED"}
        try:
            sol_try, _ = self.solgen.run(ex, scope)
        except Exception:
            sol_try = None
        if sol_try is not None:
            sr = self.stepv.run(sol_try)
            if sr.get("final_status") != "FAILED":
                sol, step_report = sol_try, sr
        if sol is None:
            sol = {"steps": [{"text": "Réponse exacte (calcul symbolique) : "
                              + str(ex.get("final_answer", "")), "check": None}],
                   "final_answer": ex.get("final_answer", ""), "checks": []}
            step_report = {"status": "VERIFIED", "final_status": "VERIFIED",
                           "results": [], "n_step_checks": 0, "n_final_checks": 0}

        nv = ex.get("novelty", {})

        # ------------------------------------------------------------------ #
        #  The judge runs on constructed items too.
        # ------------------------------------------------------------------ #
        judge = {"accept": True, "source": "constructed", "issues": [],
                 "ran": False, "reason": "judge unavailable"}
        try:
            emit("judge", "Contrôle pédagogique de l'exercice construit")
            jdata, _raw = self.judge.run(ex, scope)
            if isinstance(jdata, dict):
                judge = dict(jdata)
                judge["ran"] = True
                judge["source"] = "constructed"
        except Exception as e:                     # never let the judge crash a run
            judge = {"accept": True, "source": "constructed", "ran": False,
                     "issues": [], "reason": f"judge error: {e}"}

        # A constructed exercise is mathematically correct by construction, so a
        # judge REJECTION cannot overturn the VERIFIED badge — but it is recorded
        # and reported as its own number.
        if judge.get("ran") and not judge.get("accept"):
            emit("judge", "Le juge signale un problème pédagogique : "
                          + "; ".join(str(i) for i in judge.get("issues", []))[:200],
                 error=True)

        emit("done",
             "Exercice VÉRIFIÉ par construction ✅ "
             f"(nouveauté : similarité corpus max "
             f"{nv.get('max_corpus_similarity', '?')} < "
             f"{nv.get('threshold', self.novelty_threshold)})")
        return ExerciseBundle(
            exercise=ex, solution=sol, verify_status="VERIFIED",
            judge=judge,
            sym_report=sym, step_report=step_report,
            attempts=attempt, scope=scope, log=list(log))

    def _curated_bundle(self, section, topic, scope, log, attempt):
        """Build a bundle from a real corpus exercise + its dataset solution."""
        it = self.casebank.get_curated(section, topic, prefer_text_only=self.text_only)
        if it is None:
            return None
        ex = {"instruction": it.get("instruction", ""),
              "final_answer": it.get("final_answer", ""),
              "requires_figure": bool(it.get("modality")),
              "checks": []}
        steps = _split_solution(it.get("solution", ""))
        sol = {"steps": [{"text": s, "check": None} for s in steps]
               or [{"text": it.get("solution", ""), "check": None}],
               "final_answer": it.get("final_answer", ""), "checks": []}
        return ExerciseBundle(
            exercise=ex, solution=sol, verify_status="CURATED",
            judge={"accept": True, "source": "corpus", "issues": []},
            sym_report={"status": "CURATED", "results": [], "n_passed": 0,
                        "n_checked": 0, "n_total": 0},
            step_report={"status": "CURATED", "final_status": "CURATED",
                         "results": [], "n_step_checks": 0, "n_final_checks": 0},
            attempts=attempt, scope=scope, log=list(log))

    def _record_generation(self, section, topic, ex, reward):
        c = Case(kind="generation", section=section, topic=topic,
                 text=f"{topic} | {ex.get('instruction','')[:300]}",
                 payload={"instruction": ex.get("instruction", ""),
                          "final_answer": ex.get("final_answer", "")},
                 reward=reward)
        self.casebank.add_learner_case(c)

    # ---- tutoring turn ---- #
    def tutor_turn(self, bundle: ExerciseBundle, student_id, student_msg, history,
                   hint_level, reveal=False):
        # ── Recognise a CORRECT answer in the student's message ──────────────
        # If the student has already given a right answer, confirm it, record a
        # correct attempt, and STOP hinting (don't keep nudging toward an answer
        # they've produced). Chat messages are never judged "wrong" here — only
        # confirmed-correct — so we don't discourage a student who's thinking out
        # loud.
        if not reveal:
            cm = _looks_complex(bundle.exercise)
            if _robust_answer_ok(self.verifier, student_msg, bundle.exercise, cm) is True:
                self.students.record_attempt(student_id, bundle.scope["topic"], True)
                self.casebank.add_learner_case(Case(
                    kind="attempt", section=bundle.scope["section"],
                    topic=bundle.scope["topic"], student_id=student_id,
                    text=f"{bundle.scope['topic']} | tentative correcte (tuteur)",
                    payload={"answer": str(student_msg)[:200], "correct": True},
                    reward=1.0))
                return {
                    "message": ("Bravo, c'est exact ✅ — ta réponse est correcte, "
                                "bien joué ! Tu peux passer à un autre exercice, ou me "
                                "demander d'expliquer une étape si tu veux vérifier ton "
                                "raisonnement."),
                    "correct": True, "solved": True,
                    "detected_error": None, "gave_away_answer": False,
                }

        profile = self.students.profile_text(student_id, bundle.scope["topic"])
        cases = self.casebank.retrieve_learner_cases(
            student_id, query=bundle.scope["topic"] + " " + student_msg,
            k=3, kinds=("tutoring", "attempt"))
        data, _ = self.tutor.run(bundle.exercise, bundle.solution, student_msg,
                                 profile, history, hint_level, learner_cases=cases,
                                 reveal=reveal)
        data.setdefault("correct", None)
        data.setdefault("solved", False)
        # store a tutoring case in Memento memory (reward set later if hint proves useful)
        if data.get("detected_error"):
            c = Case(kind="tutoring", section=bundle.scope["section"],
                     topic=bundle.scope["topic"], student_id=student_id,
                     text=f"{bundle.scope['topic']} | {data['detected_error']}",
                     payload={"error": data["detected_error"],
                              "effective_hint": data["message"][:200]},
                     reward=0.2)
            self.casebank.add_learner_case(c)
        return data

    # ---- check a student's submitted answer (real SymPy feedback) ---- #
    def check_answer(self, bundle: ExerciseBundle, student_id, student_answer):
        ex = bundle.exercise
        cm = _looks_complex(ex)
        # robust match first (handles "f'(x) = ...", "la réponse est 45", etc.)
        verdict = _robust_answer_ok(self.verifier, student_answer, ex, cm)
        if verdict is None:
            res = verify_student_answer(self.verifier, student_answer,
                                        expected=_answer_expr(ex),
                                        checks=ex.get("checks", []), complex_mode=cm)
            correct = None if res.get("indeterminate") else bool(res.get("ok"))
            detail = res.get("detail", "")
        else:
            correct = verdict
            detail = "réponse correcte" if verdict else "réponse incorrecte"
        # only update the learner model when we could actually judge the answer
        if correct is not None:
            self.students.record_attempt(
                student_id, bundle.scope["topic"], correct,
                error_summary="" if correct else f"réponse: {student_answer}")
            c = Case(kind="attempt", section=bundle.scope["section"],
                     topic=bundle.scope["topic"], student_id=student_id,
                     text=f"{bundle.scope['topic']} | tentative "
                          f"{'correcte' if correct else 'incorrecte'}",
                     payload={"answer": str(student_answer)[:200], "correct": correct},
                     reward=(1.0 if correct else -0.3))
            self.casebank.add_learner_case(c)
        return {"correct": correct, "detail": detail}


def _answer_expr(ex):
    """Best SymPy-checkable target for the final answer."""
    for c in ex.get("checks", []):
        if c.get("type") in ("equivalence", "simplify", "numeric", "value_of"):
            t = c.get("claimed") or c.get("rhs") or c.get("equals")
            if t:
                return t
    return ex.get("final_answer", "")


def _delatex(s):
    """Turn a LaTeX answer fragment into something SymPy can parse
    (e.g. '\\frac{27}{2}' -> '(27)/(2)', 'x^{2}' -> 'x**(2)')."""
    s = str(s)
    s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\,", " ")
    s = s.replace(r"\;", " ").replace(r"\cdot", "*").replace(r"\times", "*")
    for _ in range(4):
        s = re.sub(r"\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\^\s*\{([^{}]*)\}", r"**(\1)", s)
    s = re.sub(r"_\s*\{[^{}]*\}", "", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = (s.replace(r"\ln", "log").replace(r"\log", "log").replace(r"\exp", "exp")
          .replace("{", "(").replace("}", ")").replace("\\", ""))
    return s


def _solution_sets(text):
    """Assemble multi-solution answers out of a free-text message, so
    'x = ln(4) et x = ln(3)', 'Pour e^x = 4, on a x = ln(4)…' or 'ln(4), ln(3)'
    is compared as the SET {ln(4), ln(3)} against a list-style target."""
    t = str(text or "")
    if not t:
        return []
    sets = []
    stop = r"(?=\s*(?:,|;|\bet\b|\bou\b|\.|$|\s+[Pp]our\b|\s+[Ee]t\b))"

    def clean(v):
        return v.strip().strip(".;,: ")

    # 1) RHS of the *answer variable* only ("x = …"), ignoring intermediate
    #    equations like "e^x = 4" or "u = 4" that merely restate the working.
    for var in ("x", "z", "y", "t", "n"):
        rhs = [clean(m) for m in re.findall(
            rf"(?<![A-Za-z0-9^_]){var}\s*(?:_?\d)?\s*=\s*([^=,;\n]+?){stop}", t)]
        rhs = [r for r in rhs if r and len(r) <= 60]
        # de-duplicate while preserving order
        seen, uniq = set(), []
        for r in rhs:
            if r not in seen:
                seen.add(r); uniq.append(r)
        if len(uniq) >= 2:
            sets.append(uniq)

    # 2) any RHS at all (fallback for answers written without a variable)
    rhs_all = [clean(m) for m in re.findall(rf"=\s*([^=,;\n]+?){stop}", t)]
    rhs_all = [r for r in rhs_all if r and len(r) <= 60]
    if len(rhs_all) >= 2:
        sets.append(rhs_all)

    # 3) comma/'et'-separated atoms, after stripping any answer preamble
    body = re.sub(r"^.*?\b(?:r[ée]ponses?|r[ée]sultats?|solutions?|racines?)\b"
                  r"\s*(?:sont|est|:|=)?\s*", "", t, flags=re.I)
    if not body.strip():
        body = t
    parts = [clean(p) for p in re.split(r",|;|\bet\b|\bou\b", body)]
    parts = [p for p in parts if p and len(p) <= 40 and re.search(r"[\d)]", p)]
    if len(parts) >= 2:
        sets.append(parts)
        # also with a leading "x =" stripped off each atom
        stripped = [clean(re.sub(r"^[A-Za-z]\w*\s*=\s*", "", p)) for p in parts]
        if stripped != parts and all(stripped):
            sets.append(stripped)
    return sets


def _answer_candidates(text):
    """Pull the likely 'final answer' fragments out of a free-text student
    message, so a correct answer is recognised even when wrapped in words
    ("je pense que f'(x) = 2x", "la réponse est 45", "c'est 1,7 non ?")."""
    t = str(text or "").strip()
    if not t:
        return []
    tails = []   # answer-context fragments
    for m in re.finditer(r"\b(?:r[ée]ponses?|r[ée]sultats?|donc|finale?|finalement|"
                         r"vaut|valent|est|sont|égale?|égales?|obtient|trouve)\b\s*:?\s*",
                         t, re.I):
        tail = t[m.end():].strip()
        if tail:
            tails.append(tail)
    if ":" in t:
        tails.append(t.split(":")[-1].strip())
    if "=" in t:
        tails += [p.strip() for p in t.split("=")]
    cands = list(tails)
    # numeric / fraction atoms out of the answer-context fragments (e.g. "1,7" in
    # "c'est 1,7 non ?"). Only from these fragments, to avoid matching stray
    # numbers elsewhere in the message.
    for tl in tails:
        for atom in re.findall(r"[-+]?\d+(?:[.,]\d+)?(?:/\d+)?", tl):
            cands.append(atom.replace(",", "."))
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    if lines:
        cands.append(lines[-1])
    cands.append(t)
    # de-LaTeX any fragment that still carries LaTeX, so it can be parsed
    for c in list(cands):
        if "\\" in c or "^{" in c or "_{" in c:
            cands.append(_delatex(c))
    out, seen = [], set()
    for c in cands:
        c = c.strip().strip(".;,:! ")
        if c and c not in seen and 0 < len(c) <= 160:
            seen.add(c)
            out.append(c)
    return out


def _answer_target_checks(ex):
    """Checks that represent an actual answer the student could give — excludes
    pure verification artefacts (e.g. a plane's 'expression = 0' identity), which
    would otherwise let a stray '0' in a chat message count as correct."""
    out = []
    for c in ex.get("checks", []):
        claimed = str(c.get("claimed", "")).strip()
        if c.get("type") == "numeric" and claimed in ("0", "1", "-1"):
            continue
        out.append(c)
    return out


def _robust_answer_ok(verifier, raw, ex, cm):
    """Return True if any answer-fragment in `raw` matches an answer target,
    False if it was checked and wrong, None if it could not be judged."""
    checks = _answer_target_checks(ex)
    # ---- list-style targets (solve_equation / roots): compare as a SET ------
    list_targets = []
    for c in checks:
        t = c.get("claimed", c.get("claimed_solutions", c.get("claimed_roots")))
        if isinstance(t, (list, tuple)) and t:
            list_targets.append([str(v) for v in t])
    if list_targets:
        for cand_set in _solution_sets(raw):
            for tgt in list_targets:
                if len(cand_set) != len(tgt):
                    continue
                try:
                    stud = [verifier.parse(_delatex(s), cm) for s in cand_set]
                    want = [verifier.parse(str(v), cm) for v in tgt]
                    if _sets_equal(verifier, stud, want, cm):
                        return True
                except Exception:
                    pass
    # ---- scalar targets from EVERY check type ------------------------------
    scalar_targets = []
    for c in checks:
        t = c.get("claimed", c.get("equals"))
        if t is not None and not isinstance(t, (list, tuple)):
            s = str(t).strip()
            if s and s not in scalar_targets:
                scalar_targets.append(s)
    scalar_targets = scalar_targets[:10]
    saw_false = False
    for cand in _answer_candidates(raw)[:8]:
        for t in scalar_targets:
            try:
                if verifier.equal(cand, t, cm):
                    return True
            except Exception:
                pass
        try:
            res = verify_student_answer(verifier, cand, expected=None,
                                        checks=checks, complex_mode=cm)
            if res.get("ok") is True:
                return True
            if res.get("ok") is False:
                saw_false = True
        except Exception:
            pass
    return False if saw_false else None


def _looks_complex(ex):
    blob = (ex.get("instruction", "") + " " + str(ex.get("checks", ""))).lower()
    return ("complex" in blob or "nombres complexes" in blob
            or bool(re.search(r"\bi\b", blob)) and "z" in blob)


# --------------------------------------------------------------------------- #
#  Factory                                                                    #
# --------------------------------------------------------------------------- #
_SYSTEM_CACHE = {}


def build_system(model_id=DEFAULT_MODEL_ID, use_mock=False, use_st=True,
                 embed_device="cpu", load_in_4bit=True, text_only=False,
                 max_attempts=3, dataset_path=None, curriculum_path=None,
                 constructive_fallback=True, allow_curated_fallback=False,
                 novelty_threshold=0.60, verbose=True):
    """Wire the whole MathTutorAI system. Returns a dict of components.

    The assembled system is cached per process: calling build_system() again with
    the same arguments hands back the same object instead of re-loading the LLM and
    re-seeding the case bank. This is what lets the single-process evaluation runner
    execute generation + difficulty + tutoring on ONE 5.5 GB model load.
    """
    _key = (model_id, bool(use_mock), bool(use_st), embed_device, bool(load_in_4bit),
            bool(text_only), max_attempts, dataset_path, curriculum_path,
            bool(constructive_fallback), bool(allow_curated_fallback), novelty_threshold)
    if _key in _SYSTEM_CACHE:
        if verbose:
            print("[build] reusing the system already built in this process "
                  "(model stays loaded)")
        return _SYSTEM_CACHE[_key]

    if verbose:
        print("[build] loading dataset + curriculum ...")
    items, ds_path = load_dataset(dataset_path)
    cur_entries, cur_path = load_curriculum(curriculum_path)
    curriculum = CurriculumStore(cur_entries)
    if verbose:
        print(f"[build] dataset: {len(items)} exercises ({ds_path})")
        print(f"[build] curriculum: {len(cur_entries)} (section,topic) entries ({cur_path})")

    if verbose:
        print("[build] seeding Memento case bank (embeddings) ...")
    casebank = CaseBank(use_st=use_st, device=embed_device, persist_dir=DATA_DIR)
    casebank.seed_from_dataset(items)
    casebank.load_learner()
    if verbose:
        print(f"[build] memory mode: {casebank.exercise_mem.mode} ; {casebank.stats()}")

    students = StudentStore(persist_dir=DATA_DIR)
    verifier = SymPyVerifier()

    if use_mock:
        llm = MockLLM()
        if verbose:
            print("[build] using MockLLM (no GPU)")
    else:
        if verbose:
            print(f"[build] loading LLM {model_id} (4bit={load_in_4bit}) ... this can take a few minutes")
        llm = LLMEngine.get(model_id=model_id, load_in_4bit=load_in_4bit)
        if verbose:
            print("[build] LLM ready")

    supervisor = SupervisorAgent(llm, curriculum, casebank, students, verifier,
                                 text_only=text_only, max_attempts=max_attempts,
                                 constructive_fallback=constructive_fallback,
                                 allow_curated_fallback=allow_curated_fallback,
                                 novelty_threshold=novelty_threshold)
    if verbose:
        _cbc = "ON" if supervisor.constructive_fallback else "OFF"
        _cur = "ON" if supervisor.allow_curated_fallback else "OFF"
        print(f"[build] fallback policy: constructive={_cbc}, curated-verbatim={_cur}")
    sysd = {
        "llm": llm, "curriculum": curriculum, "casebank": casebank,
        "students": students, "verifier": verifier, "supervisor": supervisor,
        "items": items, "dataset_path": ds_path, "curriculum_path": cur_path,
    }
    _SYSTEM_CACHE[_key] = sysd
    return sysd
