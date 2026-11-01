"""MathTutorAI tutoring layer (the verified-generation engine lives in ``src/`` and ``core/``).

  i18n     language detection (fr/en) and all user-facing strings
  mathgrade  answer equivalence (exact -> number -> list -> SymPy)
  answer   answer checker that reads answers inside sentences and matches single parts of multi-part answers
  guard    leak guard that masks answer values but not the givens of the problem
  acts     deterministic dialogue-act classifier (probing / focus / telling / generic)
  tutor    bilingual Socratic tutor with an explicit act policy, word budget and no scripted praise
  solver   reference answer for a free problem by self-consistency (k samples + equivalence vote)
  bank     store of verified exercises so students do not wait for live generation
  service  one object the Streamlit app and the evaluation both use
"""
__version__ = "1.0.0"
