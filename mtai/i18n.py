"""Language handling: detection (fr / en) and every user-facing string in both languages.

Policy: an explicit setting ("fr" or "en", from the UI, MTAI_LANG, or the notebook) wins; with "auto" the language of the
student's latest message decides, then the language of the problem, then the default ("fr", the Baccalaureate language).
"""
from __future__ import annotations

import os
import re

SUPPORTED = ("fr", "en")
DEFAULT = "fr"

_FR = set("""le la les des du de un une et est sont que qui pour pas avec dans sur au aux ce cette ces je tu il elle nous vous
ils on mais ou donc car ne se sa son ses mon ma mes ton ta tes leur leurs quel quelle comment pourquoi combien soit
calculer montrer déterminer réponse trouve trouvé alors aussi très bien peux peut fait faire""".split())
_EN = set("""the a an and is are that which for not with in on to of this these those i you he she we they it but or so
because do does did what how why many much answer find found then also very well can could would should make made has have
if than there their our your my""".split())
_WORD = re.compile(r"[a-zàâäéèêëîïôöùûüç']+", re.I)


def detect_lang(text: str, default: str | None = None) -> str:
    """Stop-word vote between French and English; accents count for French.  Returns ``default`` (or DEFAULT) when the text
    carries no signal (e.g. a bare number)."""
    words = [w.lower().strip("'") for w in _WORD.findall(text or "")]
    fr = sum(w in _FR for w in words) + 0.5 * sum(1 for w in words if re.search(r"[àâéèêëîïôùûç]", w))
    en = sum(w in _EN for w in words)
    if fr == en == 0 or abs(fr - en) < 1:
        return default or DEFAULT
    return "fr" if fr > en else "en"


def resolve_lang(setting: str | None, *texts: str) -> str:
    setting = (setting or os.environ.get("MTAI_LANG") or "auto").lower()
    if setting in SUPPORTED:
        return setting
    for t in texts:
        if t and len(_WORD.findall(t)) >= 3:
            return detect_lang(t)
    return DEFAULT


LANG_NAME = {"fr": "français", "en": "English"}

# ------------------------------------------------------------------------------------------------------------------- #
#  UI strings                                                                                                          #
# ------------------------------------------------------------------------------------------------------------------- #
UI = {
    "student": {"fr": "Élève", "en": "Student"},
    "teacher": {"fr": "Enseignant", "en": "Teacher"},
    "space": {"fr": "Espace", "en": "Space"},
    "space_student_hint": {"fr": "Exercices et tuteur", "en": "Exercises and tutor"},
    "space_teacher_hint": {"fr": "Validation, classes, export", "en": "Validation, classes, export"},
    "console": {"fr": "Vérification", "en": "Verification"},
    "about": {"fr": "À propos", "en": "About"},
    "about_body": {
        "fr": "Les exercices partent d'un squelette mathématique vérifié par SymPy. Le modèle de langage rédige l'énoncé et ne peut "
              "affirmer que des propriétés déjà vérifiées. Le tuteur guide par questions et indices et cherche à ne pas donner la réponse. "
              "Les énoncés générés doivent être relus par un enseignant avant un usage en classe.",
        "en": "Exercises start from a mathematical skeleton checked by SymPy. The language model writes the statement and may only assert "
              "properties already verified. The tutor guides with questions and hints and tries not to give the answer. Generated "
              "statements should be reviewed by a teacher before classroom use."},
    "student_id": {"fr": "Identifiant élève", "en": "Student id"},
    "mode": {"fr": "Mode", "en": "Mode"},
    "mode_bac": {"fr": "Exercice du Bac", "en": "Baccalaureate exercise"},
    "mode_free": {"fr": "Mon propre problème", "en": "My own problem"},
    "model_label": {"fr": "Modèle", "en": "Model"},
    "student_title": {"fr": "Espace élève", "en": "Student space"},
    "student_lead": {"fr": "Choisis un chapitre, cherche l'exercice, et demande de l'aide au tuteur quand tu en as besoin.",
                     "en": "Pick a topic, work on the exercise, and ask the tutor for help when you need it."},
    "teacher_title": {"fr": "Espace enseignant", "en": "Teacher space"},
    "teacher_lead": {"fr": "Valide les exercices, organise les classes et suis la progression.",
                     "en": "Validate exercises, organise classes and follow progress."},
    "teacher_code": {"fr": "Code enseignant", "en": "Teacher code"},
    "exercise_title": {"fr": "Exercice", "en": "Exercise"},
    "tutor_title": {"fr": "Tuteur", "en": "Tutor"},
    "tutor_empty": {"fr": "Écris ta réponse ou ta question, ou demande un indice.", "en": "Write your answer or question, or ask for a hint."},
    "section": {"fr": "Section", "en": "Section"},
    "topic": {"fr": "Chapitre", "en": "Topic"},
    "suggested": {"fr": "Conseillé ensuite", "en": "Suggested next"},
    "get_exercise": {"fr": "Obtenir un exercice", "en": "Get an exercise"},
    "fresh": {"fr": "Générer un exercice neuf (plus lent)", "en": "Generate a new exercise (slower)"},
    "paste_problem": {"fr": "Colle ton problème ici", "en": "Paste your problem here"},
    "reference_optional": {"fr": "Réponse de référence (optionnelle)", "en": "Reference answer (optional)"},
    "reference_label": {"fr": "Réponse fournie par l'enseignant", "en": "Answer provided by the teacher"},
    "start_tutoring": {"fr": "Commencer", "en": "Start"},
    "your_message": {"fr": "Ta réponse ou ta question…", "en": "Your answer or question…"},
    "hint": {"fr": "Demander un indice", "en": "Ask for a hint"},
    "hint_request": {"fr": "Je bloque, un indice ?", "en": "I'm stuck, can I have a hint?"},
    "verified_badge": {"fr": "ASSERTIONS VÉRIFIÉES", "en": "ASSERTIONS VERIFIED"},
    "curated_badge": {"fr": "EXERCICE DU BAC", "en": "BAC EXERCISE"},
    "given_badge": {"fr": "RÉFÉRENCE FOURNIE", "en": "REFERENCE PROVIDED"},
    "unverified_badge": {"fr": "RÉFÉRENCE NON CERTIFIÉE", "en": "REFERENCE NOT CERTIFIED"},
    "certified_badge": {"fr": "CONFIRMÉ PAR SYMPY", "en": "CONFIRMED BY SYMPY"},
    "not_confirmed": {"fr": "Je n'ai pas pu confirmer la réponse par un calcul symbolique : je te guide, mais vérifie avec ton enseignant.",
                      "en": "I could not confirm the answer with a symbolic computation: I will guide you, but check with your teacher."},
    "from_bank": {"fr": "depuis la banque d'exercices", "en": "from the exercise bank"},
    "generating": {"fr": "Génération et vérification en cours…", "en": "Generating and verifying…"},
    "solving": {"fr": "Je résous le problème en interne pour pouvoir te guider…", "en": "Solving the problem internally so I can guide you…"},
    "demo_banner": {"fr": "Mode démo : aucun modèle de langage n'est chargé ; le texte vient d'un gabarit de test.",
                    "en": "Demo mode: no language model is loaded; the wording comes from a test template."},
    "no_exercise": {"fr": "Choisis un chapitre puis obtiens un exercice.", "en": "Pick a topic, then get an exercise."},
    "no_exercise_available": {"fr": "Aucun exercice disponible pour ce chapitre.", "en": "No exercise available for this topic."},
    "progress": {"fr": "Progression", "en": "Progress"},
    "mastery": {"fr": "Maîtrise", "en": "Mastery"},
    "attempts": {"fr": "tentatives", "en": "attempts"},
    "successes": {"fr": "réussites", "en": "successes"},
    "gates": {"fr": "Portes de vérification", "en": "Verification gates"},
    "bank_tab": {"fr": "Banque", "en": "Bank"},
    "bank_size": {"fr": "Exercices en banque", "en": "Exercises in the bank"},
    "group_count": {"fr": "Classes", "en": "Classes"},
    "student_count": {"fr": "Élèves", "en": "Students"},
    "exercises": {"fr": "Exercices", "en": "Exercises"},
    "validation_queue": {"fr": "À valider", "en": "To validate"},
    "accept": {"fr": "Accepter", "en": "Accept"},
    "reject": {"fr": "Rejeter", "en": "Reject"},
    "save_edit": {"fr": "Enregistrer", "en": "Save edit"},
    "edit_not_validated": {"fr": "Modification enregistrée mais non validée : {why}", "en": "Edit saved but not validated: {why}"},
    "classes": {"fr": "Classes et devoirs", "en": "Classes and assignments"},
    "group": {"fr": "Classe", "en": "Class"},
    "students_list": {"fr": "Élèves (séparés par des virgules)", "en": "Students (comma-separated)"},
    "students_list_short": {"fr": "Élèves", "en": "Students"},
    "assignments_short": {"fr": "Devoirs", "en": "Assignments"},
    "create_group": {"fr": "Créer ou compléter la classe", "en": "Create or extend class"},
    "assign": {"fr": "Donner le devoir", "en": "Assign"},
    "due": {"fr": "À rendre le", "en": "Due"},
    "export": {"fr": "Export", "en": "Export"},
    "with_solutions": {"fr": "Avec corrigés", "en": "With solutions"},
    "my_assignments": {"fr": "Mes devoirs", "en": "My assignments"},
    "open": {"fr": "Ouvrir", "en": "Open"},
    "queue_empty": {"fr": "Rien à valider.", "en": "Nothing to validate."},
}

# ------------------------------------------------------------------------------------------------------------------- #
#  Deterministic tutor messages (no LLM needed)                                                                        #
# ------------------------------------------------------------------------------------------------------------------- #
MSG = {
    "correct_whole": {"fr": "C'est la bonne réponse. Peux-tu expliquer en une phrase comment tu l'as obtenue ?",
                      "en": "That is the correct answer. Can you explain in one sentence how you got it?"},
    "correct_part": {"fr": "C'est correct pour la question {k}. Passe à la suivante : quelle est ta première étape ?",
                     "en": "That is correct for question {k}. Move on to the next one: what is your first step?"},
    "refuse_answer": {"fr": "Je ne vais pas te donner la réponse, mais on peut y arriver ensemble.",
                      "en": "I won't give you the answer, but we can get there together."},
    "masked": {"fr": "…", "en": "…"},
}


SECTIONS = {"mathematiques": ("Mathématiques", "Mathematics"), "sciences-experimentales": ("Sciences expérimentales", "Experimental sciences"),
            "sciences-techniques": ("Sciences techniques", "Technical sciences"), "sciences-informatiques": ("Sciences informatiques", "Computer science"),
            "economie-et-gestion": ("Économie et gestion", "Economics and management"), "lettres": ("Lettres", "Letters")}


def section_name(section: str, lang: str) -> str:
    names = SECTIONS.get(section)
    return names[1 if lang == "en" else 0] if names else str(section)


def t(key: str, lang: str, **kw) -> str:
    table = UI if key in UI else MSG
    s = table[key].get(lang) or table[key][DEFAULT]
    return s.format(**kw) if kw else s
