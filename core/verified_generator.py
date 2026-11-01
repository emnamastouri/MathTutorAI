# -*- coding: utf-8 -*-
r"""
verified_generator.py — Correct-by-construction exercise generator for the
Tunisian Baccalauréat.

WHY THIS EXISTS
---------------
The original MathTutorAI pipeline *generated* an exercise with an LLM and then
*tried* to verify it with SymPy. When verification failed (≈50% of the time) it
fell back to serving a REAL past-exam item verbatim (status "CURATED"). That is
plagiarism of the dataset — e.g. the geometry item at corpus index 521.

This module flips the paradigm to CORRECT-BY-CONSTRUCTION:

    sample parameters  ->  SymPy COMPUTES the ground-truth answer
                       ->  build the statement + checks around that answer

Because the answer is *derived by SymPy from the parameters*, the checks are
true by construction. Verification cannot fail, so there is never any reason to
copy a corpus exercise. The corpus is used ONLY as a novelty reference (to
guarantee we did not accidentally reproduce it) and as an optional style prior
for an LLM rephraser — never as served content.

Each generator:
  * takes a seeded RNG (reproducible variety),
  * returns a dict {section, topic, instruction, final_answer, checks,
    difficulty, params, requires_figure} or None if the sampled instance is
    degenerate (then the caller resamples),
  * emits SymPy `checks` in the exact format sympy_engine.SymPyVerifier expects.

No GPU and no LLM are required for the core generator: it runs on CPU.
"""
from __future__ import annotations
from fractions import Fraction
import sympy as sp

x, n = sp.symbols("x n", real=True)

# ----------------------------------------------------------------------------- #
#  LaTeX helpers                                                                 #
# ----------------------------------------------------------------------------- #
def _tex(expr) -> str:
    """SymPy expression -> LaTeX body (no delimiters)."""
    return sp.latex(sp.nsimplify(expr) if expr in (0,) else expr)

def M(body: str) -> str:
    r"""Wrap a LaTeX body in inline math delimiters \( ... \)."""
    return r"\(" + body + r"\)"

# ============================================================================= #
#  ANSWER CANONICALISATION: answers from one template are written in one simplified form.
# ============================================================================= #
def canon(expr):
    """Canonical real/symbolic form: rationalise denominators, then simplify."""
    try:
        e = sp.simplify(sp.expand(expr))
        e = sp.radsimp(e)
        return sp.nsimplify(e)
    except Exception:
        return expr


def canon_complex(z):
    """Canonical a + bi form with rationalised real and imaginary parts."""
    try:
        z = sp.nsimplify(sp.radsimp(sp.simplify(sp.expand(z))))
        re_ = sp.nsimplify(sp.radsimp(sp.simplify(sp.re(z))))
        im_ = sp.nsimplify(sp.radsimp(sp.simplify(sp.im(z))))
        return re_ + im_ * sp.I
    except Exception:
        return z


def has_unrationalised_denominator(expr) -> bool:
    """True when a surd survives in a denominator."""
    try:
        e = sp.together(sp.sympify(expr))
        _, den = sp.fraction(e)
        if den.free_symbols:
            return False
        return bool(den.atoms(sp.Pow) and any(
            p.exp.is_Rational and not p.exp.is_Integer for p in den.atoms(sp.Pow)))
    except Exception:
        return False


# ============================================================================= #
#  DEGENERACY GUARDS: generators assert their own post-conditions.
# ============================================================================= #
class Degenerate(Exception):
    """Raised inside a generator when the sampled instance is unusable."""


# ============================================================================= #
#  NON-VACUOUS CHECKS: a check must recompute its value from the data, so that a wrong value can fail.
# ============================================================================= #
def is_vacuous_check(c: dict) -> bool:
    """True when a check compares an expression to itself.

    Type-aware. For an OPERATOR check the two sides are not the same claim even
    when the strings coincide: "the derivative of exp(x) is exp(x)" is a real
    statement, and SymPy has to differentiate to confirm it. Only DIRECT
    comparisons (numeric / equivalence) are vacuous when both sides match.
    """
    if not isinstance(c, dict):
        return True
    t = str(c.get("type", "")).lower()
    DIRECT = {"numeric", "value", "equivalence", "equiv", "equal", "simplify"}
    if t not in DIRECT:
        return False                 # derivative / integral / limit / binomial_* ...
    lhs = str(c.get("expr", c.get("lhs", ""))).replace(" ", "")
    rhs = str(c.get("claimed", c.get("rhs", c.get("equals", "")))).replace(" ", "")
    if not lhs or not rhs:
        return False
    return lhs == rhs


def nontrivial_checks(checks) -> list:
    """The subset of checks that could actually fail."""
    return [c for c in (checks or []) if not is_vacuous_check(c)]


def assert_nontrivial(checks, minimum: int = 1):
    """Post-condition: an exercise must carry at least one check that can fail."""
    n = len(nontrivial_checks(checks))
    reject_if(n < minimum,
              f"only {n} non-vacuous check(s); a check that compares a value to "
              f"itself proves nothing")
    return checks


def subs_text(expr, val, var: str = "x") -> str:
    r"""Substitute TEXTUALLY, leaving the arithmetic for the verifier to do.

    `.subs()` would make SymPy evaluate immediately, and the check would compare a number with itself.

    subs_text() splices the value in as text:

        finv = (x - 1)/2,  c = 7   ->   expr = "((7) - 1)/2"   claimed = "3"

    Now the verifier has to actually evaluate the expression, and a wrong
    inverse would genuinely be caught.
    """
    import re as _re
    body = sp.sstr(expr)
    return _re.sub(rf"\b{_re.escape(var)}\b", f"({sp.sstr(val)})", body)


def reject_if(cond, why=""):
    if cond:
        raise Degenerate(why)


def is_trivial_function(g) -> bool:
    """A constant weight makes the exercise a one-liner and leaks '(1)' into the text."""
    try:
        return sp.sympify(g).is_constant()
    except Exception:
        return False


# ============================================================================= #
#  DIFFICULTY KNOB: every generator accepts a target on 1..5 and sizes its parameters accordingly.
# ============================================================================= #
DIFFICULTIES = (1, 2, 3, 4, 5)


def pick_difficulty(rng, difficulty=None) -> int:
    if difficulty in DIFFICULTIES:
        return int(difficulty)
    return rng.choice([2, 3, 4])


def scale(difficulty: int, easy, medium, hard):
    """Choose a parameter pool from the requested difficulty band."""
    if difficulty <= 2:
        return easy
    if difficulty == 3:
        return medium
    return hard


# ============================================================================= #
#  SURFACE-FORM SAMPLER (paraphrase bank): templates may share structure, not sentences.
# ============================================================================= #
STEMS = {
    "stats_single": [
        "Le tableau ci-dessous donne la répartition des valeurs d'un caractère "
        "\\(X\\) et leurs effectifs.",
        "Une étude statistique a relevé les valeurs d'un caractère \\(X\\) ; les "
        "effectifs correspondants figurent dans le tableau ci-dessous.",
        "On a mesuré un caractère \\(X\\) sur une population ; les résultats sont "
        "consignés dans le tableau ci-dessous.",
        "Le tableau ci-dessous récapitule les valeurs prises par un caractère "
        "\\(X\\) ainsi que leurs effectifs.",
        "Lors d'un contrôle, on a observé les valeurs d'un caractère \\(X\\) "
        "rassemblées dans le tableau ci-dessous.",
        "On considère la série statistique décrite par le tableau ci-dessous "
        "(valeurs du caractère \\(X\\) et effectifs).",
    ],
    "stats_ask": [
        "1) Calculer la moyenne \\(\\bar X\\). 2) Calculer la variance \\(V(X)\\) "
        "et l'écart-type \\(\\sigma(X)\\).",
        "1) Déterminer la moyenne \\(\\bar X\\) de cette série. "
        "2) En déduire la variance \\(V(X)\\) puis l'écart-type \\(\\sigma(X)\\).",
        "1) Calculer \\(\\bar X\\). 2) Calculer \\(V(X)\\), puis donner "
        "\\(\\sigma(X)\\) sous forme exacte.",
        "1) Quelle est la moyenne \\(\\bar X\\) de la série ? "
        "2) Calculer sa variance \\(V(X)\\) et son écart-type \\(\\sigma(X)\\).",
    ],
    "binomial_ctx": [
        "Une expérience de Bernoulli de paramètre \\(p = {p}\\) est répétée "
        "\\({n}\\) fois de façon indépendante.",
        "On répète \\({n}\\) fois, de manière indépendante, une épreuve dont la "
        "probabilité de succès est \\(p = {p}\\).",
        "Une machine produit des pièces ; chaque pièce est conforme avec la "
        "probabilité \\(p = {p}\\), indépendamment des autres. On en prélève "
        "\\({n}\\) au hasard.",
        "Un joueur tente \\({n}\\) fois de suite une épreuve qu'il réussit avec "
        "la probabilité \\(p = {p}\\), les tentatives étant indépendantes.",
        "On effectue \\({n}\\) tirages indépendants ; à chaque tirage, le succès "
        "survient avec la probabilité \\(p = {p}\\).",
        "Dans un atelier, chaque article présente un défaut avec la probabilité "
        "\\(p = {p}\\). On contrôle \\({n}\\) articles, de façon indépendante.",
    ],
    "binomial_ask": [
        "Soit \\(X\\) le nombre de succès. 1) Donner la loi de \\(X\\). "
        "2) Calculer \\(E(X)\\) et \\(V(X)\\). 3) Calculer \\(P(X = {k})\\).",
        "On note \\(X\\) la variable aléatoire comptant les succès. "
        "1) Préciser la loi suivie par \\(X\\). 2) Déterminer son espérance et sa "
        "variance. 3) Calculer \\(P(X = {k})\\).",
        "\\(X\\) désigne le nombre de succès obtenus. 1) Justifier que \\(X\\) suit "
        "une loi binomiale et préciser ses paramètres. 2) Calculer \\(E(X)\\) puis "
        "\\(V(X)\\). 3) Déterminer \\(P(X = {k})\\).",
        "Soit \\(X\\) le nombre de succès. 1) Quelle est la loi de \\(X\\) ? "
        "2) Donner \\(E(X)\\) et \\(V(X)\\). 3) Calculer la probabilité "
        "\\(P(X = {k})\\).",
    ],
    "integral_seq": [
        "On considère la suite \\((I_n)\\) définie pour \\(n \\in \\mathbb{{N}}\\) "
        "par \\(I_n = \\displaystyle\\int_0^1 x^n {g}\\,dx\\).",
        "Pour tout entier naturel \\(n\\), on pose "
        "\\(I_n = \\displaystyle\\int_0^1 x^n {g}\\,dx\\).",
        "Soit \\((I_n)_{{n \\in \\mathbb{{N}}}} la suite définie par "
        "\\(I_n = \\displaystyle\\int_0^1 x^n {g}\\,dx\\).",
        "On définit, pour \\(n \\in \\mathbb{{N}}\\), l'intégrale "
        "\\(I_n = \\displaystyle\\int_0^1 x^n {g}\\,dx\\).",
    ],
    "conic_ctx": [
        "Le plan est muni d'un repère orthonormé. On considère la conique "
        "\\((C)\\) d'équation réduite {eq}.",
        "Dans le plan rapporté à un repère orthonormé, soit \\((C)\\) la courbe "
        "d'équation {eq}.",
        "On travaille dans un repère orthonormé du plan. \\((C)\\) désigne la "
        "conique d'équation {eq}.",
        "Le plan est rapporté à un repère orthonormé. On donne la conique "
        "\\((C)\\) : {eq}.",
        "Soit \\((C)\\) la conique d'équation réduite {eq}, dans un repère "
        "orthonormé du plan.",
    ],
    "space_ctx": [
        "L'espace est muni d'un repère orthonormé direct "
        "\\((O,\\vec{{i}},\\vec{{j}},\\vec{{k}})\\). On considère les points {pts}.",
        "Dans l'espace rapporté à un repère orthonormé direct, on donne les "
        "points {pts}.",
        "On se place dans l'espace muni d'un repère orthonormé direct. Soient "
        "les points {pts}.",
        "L'espace est rapporté à un repère orthonormé direct. On considère "
        "{pts}.",
        "Soient, dans l'espace muni d'un repère orthonormé direct, les points "
        "{pts}.",
    ],
    "regression_ctx": [
        "Le tableau ci-dessous donne une série statistique double "
        "\\((x_i, y_i)\\).",
        "Une étude a relevé les couples \\((x_i, y_i)\\) rassemblés dans le "
        "tableau ci-dessous.",
        "On a mesuré simultanément deux caractères \\(x\\) et \\(y\\) ; les "
        "résultats figurent dans le tableau ci-dessous.",
        "On donne la série double \\((x_i, y_i)\\) dans le tableau ci-dessous.",
        "Le tableau ci-dessous présente les observations conjointes de \\(x\\) "
        "et de \\(y\\).",
    ],
    "similitude_ctx": [
        "Le plan complexe est muni d'un repère orthonormé direct. On considère la "
        "similitude directe \\(S\\) qui, à tout point \\(M\\) d'affixe \\(z\\), "
        "associe le point \\(M'\\) d'affixe \\(z' = a z + b\\) où \\(a = {a}\\) et "
        "\\(b = {b}\\).",
        "Dans le plan complexe rapporté à un repère orthonormé direct, soit \\(S\\) "
        "la similitude directe d'écriture complexe \\(z' = a z + b\\), avec "
        "\\(a = {a}\\) et \\(b = {b}\\).",
        "On munit le plan complexe d'un repère orthonormé direct. \\(S\\) désigne "
        "la transformation qui au point \\(M(z)\\) associe \\(M'(z')\\) tel que "
        "\\(z' = a z + b\\), où \\(a = {a}\\) et \\(b = {b}\\).",
        "Le plan est rapporté à un repère orthonormé direct. On note \\(S\\) la "
        "similitude directe définie par \\(z' = a z + b\\) avec \\(a = {a}\\), "
        "\\(b = {b}\\).",
    ],
}


def stem(rng, key, **kw):
    """Draw a surface form for a template and fill its slots."""
    pool = STEMS.get(key)
    if not pool:
        return ""
    s = rng.choice(pool)
    return s.format(**kw) if kw else s


def ask_block(rng, slots, shuffle=True):
    r"""Build the QUESTION part of a statement with varied wording AND ordering.

    Varying only the opening sentence is not enough: identical sub-questions keep two exercises nearly identical.

    slots : [(slot_id, [phrasing, phrasing, ...], answer_fragment), ...]
        Each slot supplies several ways of asking the same thing, plus the
        matching fragment of the final answer.

    Returns (questions_text, answer_text) with the SAME order applied to both,
    so the answer always lines up with the question numbering the student sees.
    """
    order = list(range(len(slots)))
    if shuffle:
        rng.shuffle(order)

    qs, ans = [], []
    for pos, i in enumerate(order, start=1):
        _sid, phrasings, ansfrag = slots[i]
        qs.append(f"{pos}) {rng.choice(phrasings)}")
        ans.append(f"{pos})\\ {ansfrag}")
    return "\n".join(qs), ",\\qquad ".join(ans)




# ============================================================================= #
#  FIGURE / TABLE BUILDERS: defined in figures.py and re-exported here. attach_figure() sets `figure` and
#  `requires_figure` together.
# ============================================================================= #
import figures as figmod

_plot_fig = figmod.plot_fig
_table_fig = figmod.table_fig
_bars_fig = figmod.bars_fig
_points_fig = figmod.points_fig
_tree_fig = figmod.tree_fig
_graph_fig = figmod.graph_fig


def attach_figure(ex):
    """Attach a table/plot/bar/scatter/tree/graph `figure` when the topic calls
    for one, and keep `requires_figure` in sync with reality.

    Most generators now build their own figure inline (so the figure is chosen
    with the parameters, not guessed afterwards). This function stays as the
    safety net for topics that do not, and as the single place that normalises
    the requires_figure flag.
    """
    if not ex or not isinstance(ex, dict):
        return ex
    if ex.get("figure"):
        return figmod.normalise_figure_flags(ex)

    topic = ex.get("topic", "")
    p = ex.get("params", {}) or {}
    try:
        if topic == "Statistiques — séries à un caractère":
            from collections import Counter
            c = Counter(p.get("data", []))
            ex["figure"] = _table_fig(["Valeur xi", "Effectif ni"],
                                      [[v, c[v]] for v in sorted(c)],
                                      caption="Série statistique (valeur / effectif)")
        elif topic == "Statistiques — séries à deux caractères, régression et corrélation":
            xs, ys = p.get("xs", []), p.get("ys", [])
            ex["figure"] = _table_fig(["xi", "yi"],
                                      [[a, b] for a, b in zip(xs, ys)],
                                      caption="Série double (xi, yi)")
        elif topic == "Probabilités — loi binomiale et schéma de Bernoulli":
            # DELIBERATELY NO FIGURE.
            # A binomial statement already carries everything the student needs
            # (n and p are in the text). Shipping the probability-mass table as a
            # "figure" would print P(X = k) — the very value question 3 asks for —
            # so the exercise could be solved by reading a row. A figure must
            # supply DATA, never the RESULT. See figures.figure_leaks_answer().
            pass
        elif "f" in p and topic in (
                "Analyse — fonctions, limites, continuité, dérivation et représentation graphique",
                "Analyse — intégrales, primitives, aires et volumes",
                "Analyse — fonction logarithme népérien",
                "Analyse — fonction exponentielle"):
            f = p["f"]
            if "bounds" in p:                       # definite integral -> shade the area
                a, b = p["bounds"]
                ex["figure"] = _plot_fig(f, a - 0.6, b + 0.6, label="f(x)",
                                         caption="Aire sous la courbe de f", shade=[a, b])
            else:
                ex["figure"] = _plot_fig(f, -3.0, 3.0, label="f(x)",
                                         caption="Représentation graphique de f")
    except Exception:
        pass
    return figmod.normalise_figure_flags(ex)


# ============================================================================= #
#  GENERATORS  (one function per topic family)                                  #
#  Every generator is deterministic given `rng` and returns the SAME dict shape.#
# ============================================================================= #

# ---- Analyse — dérivation (compute f'(x)) ---------------------------------- #
def gen_derivative(rng, section):
    """Polynomial / rational / product derivative with SymPy-exact answer."""
    kind = rng.choice(["poly", "product", "rational", "logexp"])
    if kind == "poly":
        a = rng.randint(1, 5); b = rng.randint(-4, 4); c = rng.randint(-5, 5)
        d = rng.randint(-6, 6)
        f = a * x**3 + b * x**2 + c * x + d
    elif kind == "product":
        a = rng.randint(1, 4); b = rng.randint(-3, 3)
        f = (x + a) * (x**2 + b)
    elif kind == "rational":
        a = rng.randint(1, 4); b = rng.randint(1, 5)
        f = (a * x + b) / (x**2 + 1)
    else:  # logexp
        a = rng.randint(1, 4)
        f = rng.choice([x * sp.exp(a * x), sp.log(a * x**2 + 1)])
    fp = sp.simplify(sp.diff(f, x))
    if fp.free_symbols == set():          # constant derivative -> too trivial
        return None
    # multi-part: value at a point + tangent line (all SymPy-exact)
    x0 = rng.choice([-2, -1, 1, 2])
    fp0 = sp.simplify(fp.subs(x, x0))
    f0 = sp.simplify(f.subs(x, x0))
    slope = fp0
    intercept = sp.simplify(f0 - fp0 * x0)
    tangent = sp.simplify(slope * x + intercept)
    return {
        "section": section,
        "topic": "Analyse — fonctions, limites, continuité, dérivation et représentation graphique",
        "instruction": (f"Soit \\(f\\) la fonction définie par \\(f(x) = {sp.latex(f)}\\), "
                        f"et soit \\(\\mathcal{{C}}_f\\) sa courbe représentative.\n\n"
                        f"1) Calculer la fonction dérivée \\(f'(x)\\).\n"
                        f"2) Calculer \\(f'({x0})\\) et \\(f({x0})\\).\n"
                        f"3) En déduire une équation de la tangente \\(T\\) à \\(\\mathcal{{C}}_f\\) "
                        f"au point d'abscisse \\({x0}\\)."),
        "final_answer": M(f"1)\\ f'(x) = {sp.latex(fp)}.\\quad "
                          f"2)\\ f'({x0}) = {sp.latex(fp0)},\\ f({x0}) = {sp.latex(f0)}.\\quad "
                          f"3)\\ T:\\ y = {sp.latex(tangent)}."),
        "checks": [
            {"type": "derivative", "function": str(f), "variable": "x", "claimed": str(fp)},
            # re-derive f'(x0) and the tangent intercept from f itself,
            # instead of comparing an already-computed value with itself.
            {"type": "numeric", "expr": subs_text(fp, x0), "claimed": str(fp0)},
            {"type": "numeric", "expr": f"({subs_text(f, x0)}) - ({subs_text(fp, x0)})*({x0})",
             "claimed": str(intercept)},
        ],
        "difficulty": {"poly": 2, "product": 2, "rational": 3, "logexp": 3}[kind],
        "params": {"kind": kind, "f": str(f)},
        "requires_figure": False,
    }


# ---- Analyse — intégrales / primitives (definite integral) ----------------- #
def gen_integral(rng, section):
    """Definite integral of a polynomial or simple rational; exact value."""
    kind = rng.choice(["poly", "exp", "invlin"])
    a = rng.randint(0, 2); b = a + rng.randint(1, 3)   # bounds a<b
    if kind == "poly":
        p = rng.randint(1, 4); q = rng.randint(-3, 3); r = rng.randint(-4, 4)
        f = p * x**2 + q * x + r
    elif kind == "exp":
        k = rng.choice([1, 2]); f = sp.exp(k * x)
    else:  # invlin  1/(x+c) with positive bounds so it's defined
        c = rng.randint(1, 3); f = 1 / (x + c)
    val = sp.simplify(sp.integrate(f, (x, a, b)))
    if val.free_symbols or val in (sp.oo, -sp.oo, sp.zoo, sp.nan):
        return None
    F = sp.simplify(sp.integrate(f, x))           # a primitive of f
    mean = sp.simplify(val / (b - a))             # average value of f on [a,b]
    return {
        "section": section,
        "topic": "Analyse — intégrales, primitives, aires et volumes",
        "instruction": (f"Soit \\(f\\) la fonction définie par \\(f(x) = {sp.latex(f)}\\).\n\n"
                        f"1) Déterminer une primitive \\(F\\) de \\(f\\).\n"
                        f"2) Calculer l'intégrale \\(I = \\displaystyle\\int_{{{a}}}^{{{b}}} "
                        f"f(x)\\,dx\\).\n"
                        f"3) En déduire la valeur moyenne de \\(f\\) sur "
                        f"\\([{a}, {b}]\\)."),
        "final_answer": M(f"1)\\ F(x) = {sp.latex(F)}\\ (+\\,C).\\quad "
                          f"2)\\ I = {sp.latex(val)}.\\quad "
                          f"3)\\ \\mu = \\dfrac{{I}}{{{b}-{a}}} = {sp.latex(mean)}."),
        "checks": [
            {"type": "integral", "function": str(f), "variable": "x",
             "lower": str(a), "upper": str(b), "claimed": str(val)},
            {"type": "derivative", "function": str(F), "variable": "x", "claimed": str(sp.simplify(f))},
            # mu is re-derived as I/(b-a) from the integral's own value.
            {"type": "numeric", "expr": f"({sp.sstr(val)})/(({b})-({a}))", "claimed": str(mean)},
        ],
        "difficulty": 3 if kind == "poly" else 4,
        "params": {"kind": kind, "bounds": [a, b], "f": str(f)},
        "requires_figure": False,
    }


# ---- Analyse — limites (limit at infinity or a point) ---------------------- #
def gen_limit(rng, section):
    """Limit of a rational function at +∞ or of a removable-singularity form."""
    kind = rng.choice(["ratio_inf", "removable"])
    if kind == "ratio_inf":
        a = rng.randint(1, 5); b = rng.randint(-4, 4)
        c = rng.randint(1, 5); d = rng.randint(-4, 4)
        f = (a * x**2 + b * x) / (c * x**2 + d)
        pt = sp.oo; pt_tex = r"+\infty"
    else:
        # (x^2 - r^2)/(x - r) -> 2r  at x=r  (0/0 removable)
        r = rng.randint(1, 5)
        f = (x**2 - r**2) / (x - r)
        pt = r; pt_tex = str(r)
    L = sp.limit(f, x, pt)
    if L in (sp.oo, -sp.oo, sp.zoo, sp.nan):
        return None
    return {
        "section": section,
        "topic": "Analyse — fonctions, limites, continuité, dérivation et représentation graphique",
        "instruction": (f"Calculer la limite "
                        f"\\(\\displaystyle\\lim_{{x \\to {pt_tex}}} "
                        f"{sp.latex(f)}\\)."),
        "final_answer": M(f"\\lim = {sp.latex(L)}"),
        "checks": [{"type": "limit", "function": str(f), "variable": "x",
                    "point": ("oo" if pt is sp.oo else str(pt)),
                    "claimed": str(L)}],
        "difficulty": 2,
        "params": {"kind": kind, "point": str(pt)},
        "requires_figure": False,
    }


# ---- Analyse — suites définies par une intégrale --------------------------- #
def gen_integral_sequence(rng, section, difficulty=None):
    r"""I_n = ∫_0^1 x^n·g(x) dx family. Asks for I_k with exact values.

    The constant weight is excluded: the exercise would collapse to a one-liner.
    """
    d = pick_difficulty(rng, difficulty)
    pool = scale(
        d,
        [1 + x, 1 - x / 2],                              # easy
        [sp.exp(x), 1 / (1 + x), 1 + x**2],              # medium
        [sp.exp(-x), sp.log(1 + x), x * sp.exp(x)],      # hard
    )
    g = rng.choice(pool)

    # POST-CONDITION : a constant weight is degenerate and prints "(1)".
    reject_if(is_trivial_function(g), "constant integrand -> trivial exercise")

    ks = sorted(rng.sample([0, 1, 2, 3, 4], 3))
    vals = []
    for k in ks:
        v = sp.simplify(sp.integrate(x**k * g, (x, 0, 1)))
        if v.free_symbols or v in (sp.oo, -sp.oo, sp.zoo, sp.nan):
            return None
        vals.append((k, canon(v)))

    # the weight is rendered inside \left( \right) so it never looks like a slot
    gtex = sp.latex(g)
    ans = ", ".join(f"I_{{{k}}} = {sp.latex(v)}" for k, v in vals)
    checks = [{"type": "integral", "function": str(x**k * g), "variable": "x",
               "lower": "0", "upper": "1", "claimed": str(v)} for k, v in vals]

    body = stem(rng, "integral_seq", g=f"\\left({gtex}\\right)")
    ask = ("Calculer " + ", ".join(f"\\(I_{{{k}}}\\)" for k, _ in vals) + ".")

    return {
        "section": section,
        "topic": "Analyse — suites définies par une intégrale",
        "instruction": body + " " + ask,
        "final_answer": M(ans),
        "checks": checks,
        "difficulty": d,
        "params": {"g": str(g), "ks": ks},
        "requires_figure": False,
    }


# ---- Analyse — suites numériques (arithmetic / geometric) ------------------ #
def gen_sequence(rng, section):
    """Arithmetic or geometric sequence: nth term, a partial sum, and a limit."""
    kind = rng.choice(["arith", "geom"])
    u0 = rng.randint(-5, 8)
    if kind == "arith":
        r = rng.choice([-3, -2, -1, 1, 2, 3, 4])
        N = rng.randint(5, 12)
        uN = u0 + r * N
        S = (N + 1) * (u0 + uN) / sp.Integer(2)   # sum u0..uN
        term_tex = f"u_n = {sp.latex(u0 + r*n)}"
        ans = (f"\\(u_{{{N}}} = {uN}\\) ; "
               f"\\(\\sum_{{k=0}}^{{{N}}} u_k = {sp.latex(sp.nsimplify(S))}\\)")
        checks = [
            {"type": "sequence_value", "formula": str(u0 + r * n),
             "variable": "n", "index": N, "claimed": str(uN)},
            # the sum is re-derived term by term from u0 and r.
            {"type": "numeric",
             "expr": "+".join(f"(({u0})+({r})*{k})" for k in range(N + 1)),
             "claimed": str(sp.nsimplify(S))},
        ]
        q_txt = (f"définie par \\(u_0 = {u0}\\) et \\(u_{{n+1}} = u_n + {r}\\)")
        ask = (f"1) Exprimer \\(u_n\\) en fonction de \\(n\\). "
               f"2) Calculer \\(u_{{{N}}}\\). "
               f"3) Calculer la somme \\(\\sum_{{k=0}}^{{{N}}} u_k\\).")
        diff = 2
    else:  # geometric
        q = rng.choice([Fraction(1, 2), Fraction(1, 3), Fraction(2, 3), 2, 3])
        q = sp.Rational(q.numerator, q.denominator) if isinstance(q, Fraction) else sp.Integer(q)
        u0 = rng.randint(1, 6)
        N = rng.randint(3, 7)
        uN = u0 * q**N
        term_tex = f"u_n = {sp.latex(u0)}\\cdot {sp.latex(q)}^{{n}}"
        # limit only well-posed for |q|<1 (->0) or |q|>1 (±∞); ask limit only if |q|<1
        lim_txt = ""
        if abs(q) < 1:
            lim_txt = " 3) Déterminer \\(\\lim_{n\\to+\\infty} u_n\\)."
            ans_lim = " ; \\(\\lim u_n = 0\\)"
        else:
            ans_lim = ""
        ans = (f"\\(u_n = {sp.latex(u0)}\\cdot {sp.latex(q)}^n\\) ; "
               f"\\(u_{{{N}}} = {sp.latex(uN)}\\)" + ans_lim)
        checks = [{"type": "sequence_value", "formula": str(u0 * q**n),
                   "variable": "n", "index": N, "claimed": str(uN)}]
        q_txt = (f"définie par \\(u_0 = {u0}\\) et "
                 f"\\(u_{{n+1}} = {sp.latex(q)}\\,u_n\\)")
        ask = (f"1) Reconnaître la nature de \\((u_n)\\) et exprimer \\(u_n\\). "
               f"2) Calculer \\(u_{{{N}}}\\)." + lim_txt)
        diff = 2 if abs(q) < 1 else 3
    return {
        "section": section,
        "topic": "Analyse — suites numériques",
        "instruction": (f"Soit la suite \\((u_n)\\) {q_txt}. {ask}"),
        "final_answer": ans,
        "checks": checks,
        "difficulty": diff,
        "params": {"kind": kind, "u0": u0},
        "requires_figure": False,
    }


# ---- Géométrie — nombres complexes (THE "geometry" family) ----------------- #
def gen_complex(rng, section):
    r"""Complex-number item: module, argument, algebraic/exponential form and
    a small equation. This is the generative counterpart of the most
    common corpus family ('Géométrie — nombres complexes', 93 items). Everything is SymPy-exact."""
    variant = rng.choice(["mod_arg", "algebraic", "equation"])
    if variant == "mod_arg":
        # z with a CLEAN argument (multiple of π/6, π/4, π/3, π/2, …) so the
        # expected answer is a nice angle, like a real Bac item.
        pool = [(1, 1), (1, -1), (-1, 1), (-1, -1),          # ±π/4 family
                (sp.sqrt(3), 1), (1, sp.sqrt(3)),            # π/6, π/3
                (-sp.sqrt(3), 1), (1, -sp.sqrt(3)),          # 5π/6, -π/3
                (0, 2), (0, -3), (2, 0), (-2, 0)]            # ±π/2, 0, π
        a, b = rng.choice(pool)
        z = a + b * sp.I
        mod = sp.simplify(sp.Abs(z))
        arg = sp.nsimplify(sp.simplify(sp.arg(z)))
        instr = (f"On considère le nombre complexe \\(z = {sp.latex(z)}\\). "
                 f"1) Calculer le module \\(|z|\\). "
                 f"2) Déterminer un argument de \\(z\\).")
        ans = M(f"|z| = {sp.latex(mod)},\\ \\arg(z) = {sp.latex(arg)}")
        checks = [
            {"type": "complex_modulus", "z": str(z), "claimed": str(mod)},
            {"type": "complex_argument", "z": str(z), "claimed": str(arg)},
        ]
        diff = 2
    elif variant == "algebraic":
        # (a+bi)(c+di) or a quotient -> algebraic form; operands must differ
        a, b = rng.randint(-3, 3), rng.randint(-3, 3)
        c, d = rng.randint(-3, 3), rng.randint(1, 3)
        if (a, b) == (0, 0) or (c, d) == (0, 0) or (a, b) == (c, d):
            return None
        op = rng.choice(["prod", "quot"])
        z1 = a + b * sp.I; z2 = c + d * sp.I
        z = sp.simplify(z1 * z2) if op == "prod" else sp.simplify(z1 / z2)
        z = sp.nsimplify(sp.expand_complex(z))
        re, im = sp.re(z), sp.im(z)
        sym = r"\times" if op == "prod" else r"\div"
        instr = (f"Soit \\(z_1 = {sp.latex(z1)}\\) et \\(z_2 = {sp.latex(z2)}\\). "
                 f"Écrire \\(z = z_1 {sym} z_2\\) sous forme algébrique "
                 f"\\(a + i\\,b\\).")
        ans = M(f"z = {sp.latex(z)}")
        # re/im are re-derived from z1 and z2, not compared with themselves.
        _zexpr = (f"(({sp.sstr(z1)})*({sp.sstr(z2)}))" if op == "prod"
                  else f"(({sp.sstr(z1)})/({sp.sstr(z2)}))")
        checks = [{"type": "numeric", "expr": f"re({_zexpr})", "claimed": str(re)},
                  {"type": "numeric", "expr": f"im({_zexpr})", "claimed": str(im)}]
        diff = 2 if op == "prod" else 3
    else:  # equation z^2 = w  or  a z + b = 0
        r = rng.randint(1, 4)
        # z^2 + r^2 = 0  -> z = ± r i  (classic real-coefficient complex roots)
        roots = [sp.I * r, -sp.I * r]
        instr = (f"Résoudre dans \\(\\mathbb{{C}}\\) l'équation "
                 f"\\(z^2 + {r**2} = 0\\).")
        ans = M(f"z = {sp.latex(roots[0])} \\text{{ ou }} z = {sp.latex(roots[1])}")
        checks = [{"type": "roots", "polynomial": f"z**2 + {r**2}",
                   "variable": "z",
                   "claimed": f"[{sp.sstr(roots[0])}, {sp.sstr(roots[1])}]"}]
        diff = 2
    return {
        "section": section,
        "topic": "Géométrie — nombres complexes",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": diff,
        "params": {"variant": variant},
        "requires_figure": False,
    }


# ---- Algèbre — matrices, déterminants -------------------------------------- #
def gen_matrix(rng, section):
    """2x2 determinant + inverse (when invertible), SymPy-exact."""
    while True:
        a, b, c, d = [rng.randint(-4, 4) for _ in range(4)]
        det = a * d - b * c
        if det != 0:
            break
    Mtx = sp.Matrix([[a, b], [c, d]])
    inv = Mtx.inv()
    instr = (f"Soit la matrice "
             f"\\(A = {sp.latex(Mtx)}\\). "
             f"1) Calculer le déterminant \\(\\det(A)\\). "
             f"2) En déduire \\(A^{{-1}}\\).")
    ans = M(f"\\det(A) = {det},\\quad A^{{-1}} = {sp.latex(inv)}")
    # pass matrices as Python list-of-lists; sympy_engine._parse_matrix builds
    # a real Matrix from those (string literals get mis-parsed as plain lists).
    A_list = [[a, b], [c, d]]
    inv_list = [[str(inv[i, j]) for j in range(2)] for i in range(2)]
    checks = [
        {"type": "matrix_det", "matrix": A_list, "claimed": str(det)},
        {"type": "matrix_inverse", "matrix": A_list, "claimed": inv_list},
    ]
    return {
        "section": section,
        "topic": "Algèbre — matrices, déterminants et systèmes linéaires",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": 2,
        "params": {"A": [[a, b], [c, d]], "det": det},
        "requires_figure": False,
    }


# ---- Arithmétique — congruences, PGCD, Bézout ------------------------------ #
def gen_arithmetic(rng, section):
    """gcd + a Bézout identity, or a small congruence — all integer-exact."""
    kind = rng.choice(["gcd_bezout", "congruence"])
    if kind == "gcd_bezout":
        a = rng.randint(12, 90); b = rng.randint(8, 90)
        g = sp.igcd(a, b)
        u, v, gg = sp.gcdex(a, b)     # u*a + v*b = gg (rationals -> ints here)
        u, v = int(u), int(v)
        instr = (f"Soient les entiers \\(a = {a}\\) et \\(b = {b}\\). "
                 f"1) Calculer \\(\\gcd(a,b)\\). "
                 f"2) Déterminer un couple d'entiers \\((u,v)\\) tel que "
                 f"\\(a\\,u + b\\,v = \\gcd(a,b)\\).")
        ans = M(f"\\gcd({a},{b}) = {g},\\ ({a})({u}) + ({b})({v}) = {g}")
        # verify the Bézout identity numerically and the gcd value
        checks = [
            # make the verifier compute the gcd rather than restating it.
            {"type": "numeric", "expr": f"gcd({a}, {b})", "claimed": str(g)},
            {"type": "numeric", "expr": f"{a}*{u} + {b}*{v}", "claimed": str(g)},
        ]
        diff = 2
    else:  # congruence:  find a^k mod m
        a = rng.randint(2, 9); k = rng.randint(3, 12); m = rng.choice([5, 7, 9, 11, 13])
        val = pow(a, k, m)
        instr = (f"Déterminer le reste de la division euclidienne de "
                 f"\\({a}^{{{k}}}\\) par \\({m}\\).")
        ans = M(f"{a}^{{{k}}} \\equiv {val} \\pmod{{{m}}}")
        checks = [{"type": "numeric", "expr": f"Mod({a}**{k}, {m})",
                   "claimed": str(val)}]
        diff = 2
    return {
        "section": section,
        "topic": "Arithmétique — congruences, divisibilité, Bézout et équations diophantiennes",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": diff,
        "params": {"kind": kind},
        "requires_figure": False,
    }


# ---- Probabilités — loi binomiale ------------------------------------------ #
def gen_binomial(rng, section, difficulty=None):
    """Binomial law: E(X), V(X) and one P(X=k) — all closed-form exact.

    Carries an illustrative bar chart of the distribution; n and p are given in the text.
    """
    d = pick_difficulty(rng, difficulty)
    N = rng.randint(*scale(d, (4, 8), (8, 14), (14, 20)))
    p = sp.Rational(rng.randint(1, 9), 10)
    k = rng.randint(1, N - 1)
    E = N * p
    V = N * p * (1 - p)
    pk = canon(sp.binomial(N, k) * p**k * (1 - p)**(N - k))

    reject_if(p == 0 or p == 1, "degenerate Bernoulli parameter")

    instr = (stem(rng, "binomial_ctx", p=sp.latex(p), n=N) + " "
             + stem(rng, "binomial_ask", k=k))
    ans = M(f"X\\sim\\mathcal{{B}}({N},{sp.latex(p)}),\\ "
            f"E(X) = {sp.latex(E)},\\ V(X) = {sp.latex(V)},\\ "
            f"P(X={k}) = {sp.latex(pk)}")
    checks = [
        {"type": "binomial_mean", "n": N, "p": float(p), "claimed": float(E)},
        {"type": "binomial_variance", "n": N, "p": float(p), "claimed": float(V)},
        {"type": "binomial_pmf", "n": N, "p": float(p), "k": k,
         "claimed": float(pk)},
    ]
    # NO FIGURE, deliberately.
    # The statement already gives n and p; the student has everything needed.
    # Shipping the probability-mass table as a "figure" would print P(X = k) —
    # exactly the value the last question asks for — so the exercise could be
    # answered by reading a row off the table. A figure must supply DATA the
    # student reasons FROM, never the RESULT they are asked to produce.
    # Enforced globally by figures.figure_leaks_answer() (GATE 6).
    return {
        "section": section,
        "topic": "Probabilités — loi binomiale et schéma de Bernoulli",
        "instruction": instr,
        "final_answer": ans,
        "figure": None,
        "requires_figure": False,
        "checks": checks,
        "difficulty": d,
        "params": {"n": N, "p": float(p), "k": k},
    }


# ---- Statistiques — série à un caractère ----------------------------------- #
def gen_stats_single(rng, section, difficulty=None):
    """One-variable series: mean, variance, standard deviation.

    The checks recompute mean and variance from the raw data; the data table travels with the exercise.
    """
    d = pick_difficulty(rng, difficulty)
    m = scale(d, rng.randint(4, 6), rng.randint(6, 9), rng.randint(9, 12))
    hi = scale(d, 20, 40, 60)
    data = sorted(rng.randint(2, hi) for _ in range(m))

    # a flat series (all values equal) has zero variance -> degenerate
    reject_if(len(set(data)) < 2, "constant series: variance would be 0")

    N = len(data)
    mean = sp.Rational(sum(data), N)
    var = sp.Rational(sum((sp.Integer(v) - mean) ** 2 for v in data), N)
    reject_if(var == 0, "zero variance")
    std = canon(sp.sqrt(var))

    from collections import Counter
    counts = Counter(data)
    values = sorted(counts)
    figure = _table_fig(["Valeur xi", "Effectif ni"],
                        [[v, counts[v]] for v in values],
                        caption="Série statistique (valeur / effectif)")

    instr = (stem(rng, "stats_single") + " " + stem(rng, "stats_ask"))

    ans = M(f"\\bar X = {sp.latex(mean)},\\ V(X) = {sp.latex(var)},\\ "
            f"\\sigma(X) = {sp.latex(std)} \\approx {float(std):.3f}")

    # REAL checks: rebuild mean and variance from the raw observations so the
    # verifier evaluates an expression it was not handed the answer to.
    sum_expr = "+".join(str(v) for v in data)
    mean_expr = f"({sum_expr})/{N}"
    var_expr = "(" + "+".join(f"({v}-({mean_expr}))**2" for v in data) + f")/{N}"
    checks = [
        {"type": "numeric", "expr": mean_expr, "claimed": str(mean)},
        {"type": "numeric", "expr": var_expr, "claimed": str(var)},
        {"type": "numeric", "expr": f"sqrt({var_expr})", "claimed": str(std)},
    ]
    return {
        "section": section,
        "topic": "Statistiques — séries à un caractère",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": d,
        "params": {"data": data},
        "figure": figure,
        "requires_figure": True,
    }


# ---- Statistiques — série à deux caractères (linear regression) ------------ #
def gen_stats_regression(rng, section):
    """Two-variable series with an exact least-squares line y = a x + b."""
    m = rng.randint(4, 6)
    xs = sorted(rng.sample(range(1, 12), m))
    a_true = rng.choice([1, 2, 3, -1, -2]); b_true = rng.randint(-3, 5)
    ys = [a_true * xv + b_true + rng.randint(-1, 1) for xv in xs]
    xbar = sp.Rational(sum(xs), m); ybar = sp.Rational(sum(ys), m)
    sxy = sum((sp.Integer(xv) - xbar) * (sp.Integer(yv) - ybar)
              for xv, yv in zip(xs, ys))
    sxx = sum((sp.Integer(xv) - xbar) ** 2 for xv in xs)
    if sxx == 0:
        return None
    a = sp.nsimplify(sp.Rational(sxy, sxx))
    b = sp.nsimplify(ybar - a * xbar)
    pts = ",\\ ".join(f"({xv},{yv})" for xv, yv in zip(xs, ys))
    q_text, a_text = ask_block(rng, [
        ("means",
         ["Calculer \\(\\bar x\\) et \\(\\bar y\\).",
          "Déterminer les moyennes \\(\\bar x\\) et \\(\\bar y\\).",
          "Quelles sont les moyennes \\(\\bar x\\) et \\(\\bar y\\) de la série ?",
          "Calculer la moyenne de \\(x\\) puis celle de \\(y\\)."],
         f"\\bar x = {sp.latex(xbar)},\\ \\bar y = {sp.latex(ybar)}"),
        ("line",
         ["Déterminer l'équation de la droite de régression de \\(y\\) en \\(x\\) "
          "par la méthode des moindres carrés : \\(y = a x + b\\).",
          "Donner, par la méthode des moindres carrés, l'équation \\(y = a x + b\\) "
          "de la droite de régression de \\(y\\) en \\(x\\).",
          "Établir l'équation réduite \\(y = a x + b\\) de la droite d'ajustement "
          "affine de \\(y\\) en \\(x\\).",
          "Calculer les coefficients \\(a\\) et \\(b\\) de la droite de régression "
          "de \\(y\\) en \\(x\\)."],
         f"a = {sp.latex(a)},\\ b = {sp.latex(b)}"),
    ])
    instr = stem(rng, "regression_ctx") + " " + q_text
    ans = M(a_text + ".")

    # The checks are written out from the raw (x_i, y_i) data, so a wrong slope or intercept fails.
    _xb = f"(({'+'.join(str(v) for v in xs)})/{len(xs)})"
    _yb = f"(({'+'.join(str(v) for v in ys)})/{len(ys)})"
    _sxy = "+".join(f"(({xv})-{_xb})*(({yv})-{_yb})" for xv, yv in zip(xs, ys))
    _sxx = "+".join(f"(({xv})-{_xb})**2" for xv in xs)
    checks = [
        {"type": "numeric", "expr": _xb, "claimed": str(xbar)},
        {"type": "numeric", "expr": _yb, "claimed": str(ybar)},
        {"type": "numeric", "expr": f"({_sxy})/({_sxx})", "claimed": str(a)},
        {"type": "numeric", "expr": f"{_yb}-(({_sxy})/({_sxx}))*{_xb}", "claimed": str(b)},
    ]
    assert_nontrivial(checks, minimum=3)
    return {
        "section": section,
        "topic": "Statistiques — séries à deux caractères, régression et corrélation",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": 3,
        "params": {"xs": xs, "ys": ys},
        "requires_figure": False,
    }


# ---- Analyse — fonction logarithme népérien -------------------------------- #

def gen_logarithm(rng, section):
    """Dedicated ln exercise: derivative of a ln-composite, a solvable ln
    equation, or a classic ln limit — SymPy gives the exact answer."""
    L = lambda e: sp.latex(e).replace(r"\log", r"\ln")   # French Bac writes ln, not log
    kind = rng.choice(["derivative", "equation", "limit"])
    topic = "Analyse — fonction logarithme népérien"
    if kind == "derivative":
        a = rng.randint(1, 5); b = rng.randint(1, 6)
        f = sp.log(a * x**2 + b)
        fp = sp.simplify(sp.diff(f, x))
        return {
            "section": section, "topic": topic,
            "instruction": (f"Soit \\(f\\) la fonction définie sur \\(\\mathbb{{R}}\\) par "
                            f"\\(f(x) = {L(f)}\\). Calculer \\(f'(x)\\)."),
            "final_answer": M(f"f'(x) = {L(fp)}"),
            "checks": [{"type": "derivative", "function": str(f), "variable": "x",
                        "claimed": str(fp)}],
            "difficulty": 2, "params": {"kind": kind, "f": str(f)},
            "requires_figure": False,
        }
    if kind == "equation":
        # 2*ln(x) = ln(c) -> x = sqrt(c)  (domain x>0)
        c = rng.choice([4, 9, 16, 25, 36, 49])
        sol = sp.sqrt(c)  # positive root (domain x>0)
        return {
            "section": section, "topic": topic,
            "instruction": (f"Résoudre dans \\(]0, +\\infty[\\) l'équation "
                            f"\\(2\\ln(x) = \\ln({c})\\)."),
            "final_answer": M(f"x = {L(sol)}"),
            "checks": [{"type": "solve_equation", "equation": f"2*log(x) - log({c})",
                        "variable": "x", "claimed": [str(sol)]}],
            "difficulty": 2, "params": {"kind": kind, "c": c},
            "requires_figure": False,
        }
    # limit
    form = rng.choice(["ln_over_x", "x_ln_x"])
    if form == "ln_over_x":
        f = sp.log(x) / x; pt = sp.oo; pt_tex = r"+\infty"
    else:
        f = x * sp.log(x); pt = 0; pt_tex = "0^{+}"
    Lim = sp.limit(f, x, pt, dir="+")
    if Lim in (sp.oo, -sp.oo, sp.zoo, sp.nan):
        return None
    return {
        "section": section, "topic": topic,
        "instruction": (f"Calculer la limite \\(\\displaystyle\\lim_{{x \\to {pt_tex}}} "
                        f"{L(f)}\\)."),
        "final_answer": M(f"\\lim = {L(Lim)}"),
        "checks": [{"type": "limit", "function": str(f), "variable": "x",
                    "point": ("oo" if pt is sp.oo else str(pt)), "claimed": str(Lim)}],
        "difficulty": 3, "params": {"kind": kind, "form": form},
        "requires_figure": False,
    }


# ---- Analyse — fonction exponentielle -------------------------------------- #

def gen_exponential(rng, section):
    """Dedicated exp exercise: derivative of an exp-composite, a solvable
    exponential equation, or a classic exp limit — exact via SymPy."""
    kind = rng.choice(["derivative", "equation", "limit"])
    topic = "Analyse — fonction exponentielle"
    if kind == "derivative":
        a = rng.randint(2, 5)
        f = rng.choice([x * sp.exp(a * x), (x**2) * sp.exp(x), sp.exp(a * x) + x**2])
        fp = sp.simplify(sp.diff(f, x))
        return {
            "section": section, "topic": topic,
            "instruction": (f"Soit \\(f\\) la fonction définie sur \\(\\mathbb{{R}}\\) par "
                            f"\\(f(x) = {sp.latex(f)}\\). Calculer \\(f'(x)\\)."),
            "final_answer": M(f"f'(x) = {sp.latex(fp)}"),
            "checks": [{"type": "derivative", "function": str(f), "variable": "x",
                        "claimed": str(fp)}],
            "difficulty": 2, "params": {"kind": kind, "f": str(f)},
            "requires_figure": False,
        }
    if kind == "equation":
        # e^{2x} - (a+b) e^x + a*b = 0  ->  e^x = a or e^x = b  ->  x = ln(a), ln(b)
        # a, b > 1 so BOTH roots are genuine logarithms (a=1 would give the
        # trivial root x = 0 and make half the exercise pointless).
        a, b = sorted(rng.sample([2, 3, 4, 5, 6], 2))
        sols = sorted({sp.log(a), sp.log(b)}, key=lambda s: float(s))
        eq = f"exp(2*x) - {a + b}*exp(x) + {a * b}"
        ans = ", ".join(f"x = {sp.latex(s)}" for s in sols)
        return {
            "section": section, "topic": topic,
            "instruction": (f"Résoudre dans \\(\\mathbb{{R}}\\) l'équation "
                            f"\\(e^{{2x}} - {a + b}\\,e^{{x}} + {a * b} = 0\\)."),
            "final_answer": M(ans),
            "checks": [{"type": "solve_equation", "equation": eq, "variable": "x",
                        "claimed": [str(s) for s in sols]}],
            "difficulty": 3, "params": {"kind": kind, "a": a, "b": b},
            "requires_figure": False,
        }
    # limit
    form = rng.choice(["x_exp_negx", "exp_negx"])
    if form == "x_exp_negx":
        f = x * sp.exp(-x)
    else:
        f = sp.exp(-x)
    L = sp.limit(f, x, sp.oo)
    if L in (sp.oo, -sp.oo, sp.zoo, sp.nan):
        return None
    return {
        "section": section, "topic": topic,
        "instruction": (f"Calculer la limite \\(\\displaystyle\\lim_{{x \\to +\\infty}} "
                        f"{sp.latex(f)}\\)."),
        "final_answer": M(f"\\lim = {sp.latex(L)}"),
        "checks": [{"type": "limit", "function": str(f), "variable": "x",
                    "point": "oo", "claimed": str(L)}],
        "difficulty": 3, "params": {"kind": kind, "form": form},
        "requires_figure": False,
    }


# ---- Probabilités — loi exponentielle -------------------------------------- #

def gen_exponential_law(rng, section):
    """Continuous exponential distribution: P(X<=t), P(X>t), E(X) — closed form."""
    lam = sp.Rational(rng.randint(1, 5), rng.choice([1, 2, 4, 5]))
    t = rng.randint(1, 4)
    cdf = 1 - sp.exp(-lam * t)          # P(X <= t)
    surv = sp.exp(-lam * t)             # P(X > t)
    mean = sp.Rational(1, 1) / lam      # E(X) = 1/lambda
    instr = (f"La durée de vie \\(X\\) (en années) d'un composant suit une loi "
             f"exponentielle de paramètre \\(\\lambda = {sp.latex(lam)}\\). "
             f"1) Calculer \\(P(X \\le {t})\\). "
             f"2) Calculer \\(P(X > {t})\\). "
             f"3) Donner l'espérance \\(E(X)\\).")
    ans = M(f"P(X\\le {t}) = {sp.latex(cdf)},\\ P(X>{t}) = {sp.latex(surv)},\\ "
            f"E(X) = {sp.latex(mean)}")
    checks = [
        {"type": "numeric", "expr": f"1 - exp(-{lam}*{t})", "claimed": str(cdf)},
        # P(X > t) is re-derived as exp(-lambda*t), not restated.
        {"type": "numeric", "expr": f"exp(-({lam})*({t}))", "claimed": str(surv)},
        {"type": "numeric", "expr": f"1/({lam})", "claimed": str(mean)},
    ]
    return {
        "section": section,
        "topic": "Probabilités — loi exponentielle",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": 2,
        "params": {"lambda": float(lam), "t": t},
        "requires_figure": False,
    }


# ---- Géométrie — géométrie dans l'espace ----------------------------------- #
def gen_space_geometry(rng, section):
    """3D analytic geometry with SymPy-exact answers: vectors, scalar & vector
    products, a Cartesian plane equation, a point-to-plane distance and a
    tetrahedron volume. Multi-part; points are chosen non-degenerate so the
    plane, distance and volume are all well defined (no collinear/coplanar bug)."""
    xs, ys, zs = sp.symbols("x y z", real=True)

    def pt():
        return sp.Matrix([rng.randint(-3, 5), rng.randint(-3, 5), rng.randint(-3, 5)])

    A = B = C = D = None
    for _ in range(80):
        A, B, C, D = pt(), pt(), pt(), pt()
        AB, AC, AD = B - A, C - A, D - A
        nrm = AB.cross(AC)                    # normal to plane (ABC)
        triple = AB.dot(AC.cross(AD))         # 6 x signed tetrahedron volume
        if nrm.norm() != 0 and triple != 0 and AB.norm() != 0 and AC.norm() != 0:
            break
    else:
        return None

    dot = AB.dot(AC)
    nx, ny, nz = int(nrm[0]), int(nrm[1]), int(nrm[2])
    d_plane = int(-nrm.dot(A))               # plane: nx*x+ny*y+nz*z+d_plane = 0
    plane_expr = nx * xs + ny * ys + nz * zs + d_plane
    dist = sp.nsimplify(sp.Abs(nrm.dot(D) + d_plane) / nrm.norm())
    vol = sp.nsimplify(sp.Abs(triple) / 6)

    def vtex(v):
        return f"({int(v[0])}\\,;\\,{int(v[1])}\\,;\\,{int(v[2])})"

    _pts = (f"\\(A{vtex(A)}\\), \\(B{vtex(B)}\\), \\(C{vtex(C)}\\) et \\(D{vtex(D)}\\)")
    _q, _a = ask_block(rng, [
        ("vectors",
         ["Déterminer les composantes des vecteurs \\(\\overrightarrow{AB}\\) et "
          "\\(\\overrightarrow{AC}\\).",
          "Donner les coordonnées de \\(\\overrightarrow{AB}\\) et de "
          "\\(\\overrightarrow{AC}\\).",
          "Calculer les composantes des vecteurs \\(\\overrightarrow{AB}\\) et "
          "\\(\\overrightarrow{AC}\\)."],
         f"\\overrightarrow{{AB}} = {vtex(B - A)},\\ \\overrightarrow{{AC}} = {vtex(C - A)}"),
        ("dot",
         ["Calculer le produit scalaire "
          "\\(\\overrightarrow{AB}\\cdot\\overrightarrow{AC}\\).",
          "Déterminer \\(\\overrightarrow{AB}\\cdot\\overrightarrow{AC}\\).",
          "Évaluer le produit scalaire de \\(\\overrightarrow{AB}\\) par "
          "\\(\\overrightarrow{AC}\\)."],
         f"\\overrightarrow{{AB}}\\cdot\\overrightarrow{{AC}} = {int(dot)}"),
        ("cross",
         ["Déterminer les composantes du produit vectoriel "
          "\\(\\overrightarrow{AB}\\wedge\\overrightarrow{AC}\\).",
          "Calculer \\(\\overrightarrow{AB}\\wedge\\overrightarrow{AC}\\).",
          "Donner le produit vectoriel \\(\\overrightarrow{AB}\\wedge"
          "\\overrightarrow{AC}\\)."],
         f"\\overrightarrow{{AB}}\\wedge\\overrightarrow{{AC}} = {vtex(nrm)}"),
        ("plane",
         ["En déduire une équation cartésienne du plan \\((ABC)\\).",
          "Déterminer une équation cartésienne du plan \\((ABC)\\).",
          "Écrire une équation cartésienne du plan \\((ABC)\\)."],
         f"(ABC):\\ {sp.latex(plane_expr)} = 0"),
        ("dist",
         ["Calculer la distance du point \\(D\\) au plan \\((ABC)\\).",
          "Déterminer \\(d(D,(ABC))\\).",
          "Quelle est la distance de \\(D\\) au plan \\((ABC)\\) ?"],
         f"d(D,(ABC)) = {sp.latex(dist)}"),
        ("vol",
         ["Calculer le volume du tétraèdre \\(ABCD\\).",
          "Déterminer le volume du tétraèdre \\(ABCD\\).",
          "Quel est le volume de \\(ABCD\\) ?"],
         f"V(ABCD) = {sp.latex(vol)}"),
    ])
    instr = (
        stem(rng, "space_ctx", pts=_pts) + "\n\n" + _q
    )
    ans = M(_a + ".")
    checks = [
        # The scalar product is re-derived from the point coordinates, so a wrong value fails.
        {"type": "numeric",
         "expr": (f"({int(B[0])}-({int(A[0])}))*({int(C[0])}-({int(A[0])}))"
                  f"+({int(B[1])}-({int(A[1])}))*({int(C[1])}-({int(A[1])}))"
                  f"+({int(B[2])}-({int(A[2])}))*({int(C[2])}-({int(A[2])}))"),
         "claimed": str(int(dot))},
        # the plane must pass through A, B and C (this actually validates n and d)
        {"type": "numeric", "expr": f"{nx}*({int(A[0])})+{ny}*({int(A[1])})+{nz}*({int(A[2])})+({d_plane})", "claimed": "0"},
        {"type": "numeric", "expr": f"{nx}*({int(B[0])})+{ny}*({int(B[1])})+{nz}*({int(B[2])})+({d_plane})", "claimed": "0"},
        {"type": "numeric", "expr": f"{nx}*({int(C[0])})+{ny}*({int(C[1])})+{nz}*({int(C[2])})+({d_plane})", "claimed": "0"},
        # distance and volume re-derived from the coordinates themselves.
        {"type": "numeric",
         "expr": (f"Abs(({nx})*({int(D[0])})+({ny})*({int(D[1])})+({nz})*({int(D[2])})+({d_plane}))"
                  f"/sqrt(({nx})**2+({ny})**2+({nz})**2)"),
         "claimed": str(dist)},
        {"type": "numeric", "expr": f"Abs({int(triple)})/6", "claimed": str(vol)},
    ]
    return {
        "section": section,
        "topic": "Géométrie — géométrie dans l’espace",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": 4,
        "params": {"A": [int(v) for v in A], "B": [int(v) for v in B],
                   "C": [int(v) for v in C], "D": [int(v) for v in D]},
        "requires_figure": False,
    }


# ---- Géométrie — similitudes, isométries et transformations du plan --------- #
def gen_similitude(rng, section, difficulty=None):
    """Plane direct similitude S: z' = a z + b (complex). Image of a point,
    ratio k = |a|, angle theta = arg(a), and centre omega = b/(1-a).

    Complex values go through canon_complex() (radsimp + nsimplify); a post-condition rejects an answer that still has an
    unrationalised denominator.
    """
    d = pick_difficulty(rng, difficulty)
    r = rng.choice(scale(d,
                         [sp.Integer(2), sp.Integer(3)],
                         [sp.Integer(2), sp.Integer(3), sp.Rational(1, 2), sp.Rational(3, 2)],
                         [sp.Rational(1, 2), sp.Rational(3, 2), sp.Rational(2, 3)]))
    ang = rng.choice(scale(d,
                           [sp.pi / 2, sp.pi / 4],
                           [sp.pi / 6, sp.pi / 4, sp.pi / 3, sp.pi / 2],
                           [sp.pi / 6, sp.pi / 3, 2 * sp.pi / 3, 3 * sp.pi / 4]))
    a = sp.simplify(r * (sp.cos(ang) + sp.I * sp.sin(ang)))
    if sp.simplify(a - 1) == 0:
        return None
    b = sp.Integer(rng.randint(-4, 4)) + sp.I * sp.Integer(rng.randint(-4, 4))
    zA = sp.Integer(rng.randint(-3, 3)) + sp.I * sp.Integer(rng.randint(-3, 3))

    zimg = canon_complex(a * zA + b)
    center = canon_complex(b / (1 - a))
    k = canon(sp.Abs(a))

    # POST-CONDITION : no surd may survive in a denominator.
    reject_if(has_unrationalised_denominator(center),
              "omega still has an unrationalised denominator")

    cx = lambda z: sp.latex(canon_complex(z))

    # vary the QUESTIONS and their ORDER, not just the opening sentence.
    q_text, a_text = ask_block(rng, [
        ("image",
         [f"Déterminer l'affixe \\(z'_A\\) de l'image du point \\(A\\) d'affixe \\(z_A = {cx(zA)}\\).",
          f"Calculer l'affixe du point \\(A' = S(A)\\), où \\(A\\) a pour affixe \\(z_A = {cx(zA)}\\).",
          f"Le point \\(A\\) a pour affixe \\(z_A = {cx(zA)}\\). Quelle est l'affixe de son image par \\(S\\) ?",
          f"Donner l'affixe de \\(S(A)\\) sachant que \\(z_A = {cx(zA)}\\)."],
         f"z'_A = {cx(zimg)}"),
        ("ratio_angle",
         ["Déterminer le rapport \\(k\\) et une mesure de l'angle \\(\\theta\\) de \\(S\\).",
          "Préciser le rapport et l'angle de cette similitude.",
          "Quels sont le rapport \\(k\\) et l'angle \\(\\theta\\) de \\(S\\) ?",
          "Donner les éléments caractéristiques de \\(S\\) : son rapport \\(k\\) et son angle \\(\\theta\\)."],
         f"k = {sp.latex(k)},\\ \\theta = {sp.latex(ang)}\\ \\text{{rad}}"),
        ("center",
         ["Déterminer l'affixe \\(\\omega\\) du centre \\(\\Omega\\) de \\(S\\).",
          "Calculer l'affixe du point invariant de \\(S\\).",
          "Montrer que \\(S\\) admet un unique point fixe et déterminer son affixe \\(\\omega\\).",
          "Quelle est l'affixe \\(\\omega\\) du centre de la similitude \\(S\\) ?"],
         f"\\omega = {cx(center)}"),
    ])

    instr = stem(rng, "similitude_ctx", a=sp.latex(a), b=sp.latex(b)) + "\n\n" + q_text
    ans = M(a_text + ".")
    checks = [
        {"type": "numeric", "expr": f"re(({sp.sstr(a)})*({sp.sstr(zA)})+({sp.sstr(b)}))",
         "claimed": str(sp.re(zimg))},
        {"type": "numeric", "expr": f"im(({sp.sstr(a)})*({sp.sstr(zA)})+({sp.sstr(b)}))",
         "claimed": str(sp.im(zimg))},
        {"type": "numeric", "expr": f"Abs({sp.sstr(a)})", "claimed": str(k)},
        {"type": "numeric", "expr": f"re(({sp.sstr(b)})/(1-({sp.sstr(a)})))",
         "claimed": str(sp.re(center))},
        {"type": "numeric", "expr": f"im(({sp.sstr(b)})/(1-({sp.sstr(a)})))",
         "claimed": str(sp.im(center))},
    ]
    return {
        "section": section,
        "topic": "Géométrie — similitudes, isométries et transformations du plan",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": d,
        "params": {"a": sp.sstr(a), "b": sp.sstr(b)},
        "requires_figure": False,
    }


# ---- Géométrie — coniques --------------------------------------------------- #
def gen_conic(rng, section, difficulty=None):
    r"""Ellipse / hyperbola in reduced form: SymPy-exact vertices, foci,
    eccentricity, and (for a hyperbola) the asymptotes.

    Samples from a pool of Pythagorean triples, varies its wording and the order of its sub-questions, and carries a figure.
    """
    d = pick_difficulty(rng, difficulty)
    kind = rng.choice(["ellipse", "hyperbola"])

    # Pythagorean (a, b, c) so foci stay rational. Pool widened: every primitive
    # triple up to 65, in both orientations, plus their multiples.
    prim = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29),
            (9, 40, 41), (12, 35, 37), (11, 60, 61), (28, 45, 53), (33, 56, 65),
            (16, 63, 65), (48, 55, 73), (13, 84, 85), (36, 77, 85)]
    pool = []
    for (u, v, w) in prim:
        for m in scale(d, [1], [1, 2], [1, 2, 3]):
            pool.append((u * m, v * m, w * m))
            pool.append((v * m, u * m, w * m))

    if kind == "ellipse":
        # ellipse: c^2 = a^2 - b^2, so (b, c, a) must be the triple with a largest
        b, c, a = rng.choice(pool)
        reject_if(a <= b, "ellipse needs a > b")
        e = sp.Rational(c, a)
        eq = f"\\dfrac{{x^2}}{{{a**2}}} + \\dfrac{{y^2}}{{{b**2}}} = 1"
        name = "(C)"
        q_text, a_text = ask_block(rng, [
            ("nature",
             [f"Préciser la nature de \\({name}\\) et donner les demi-axes \\(a\\) et \\(b\\).",
              f"Quelle est la nature de \\({name}\\) ? Préciser \\(a\\) et \\(b\\).",
              f"Reconnaître \\({name}\\) et donner ses demi-axes.",
              f"Identifier la conique \\({name}\\) et ses demi-axes \\(a\\) et \\(b\\)."],
             f"ellipse,\\ a = {a},\\ b = {b}"),
            ("vertices",
             [f"Déterminer les sommets de \\({name}\\).",
              f"Donner les coordonnées des sommets de \\({name}\\).",
              f"Quels sont les sommets de \\({name}\\) ?"],
             f"sommets\\ (\\pm {a}\\,;0)\\ et\\ (0\\,;\\pm {b})"),
            ("foci",
             [f"Calculer \\(c\\), puis déterminer les foyers de \\({name}\\).",
              f"Déterminer \\(c\\) et les foyers de \\({name}\\).",
              f"Calculer la distance focale \\(c\\) et donner les foyers."],
             f"c = {c},\\ foyers\\ F(\\pm {c}\\,;0)"),
            ("ecc",
             [f"Calculer l'excentricité \\(e\\) de \\({name}\\).",
              f"Déterminer l'excentricité \\(e\\).",
              f"Quelle est l'excentricité de \\({name}\\) ?"],
             f"e = {sp.latex(e)}"),
        ])
        checks = [
            {"type": "numeric", "expr": f"sqrt({a**2} - {b**2})", "claimed": str(c)},
            # e is re-derived as sqrt(a^2-b^2)/a, not restated as c/a.
            {"type": "numeric", "expr": f"sqrt({a**2} - {b**2})/{a}", "claimed": str(e)},
            {"type": "numeric", "expr": f"{a}**2/{a**2} + 0**2/{b**2}", "claimed": "1"},
        ]
        # the conic itself, drawn — this is data, not the answer
        th = [i * 6.283185307179586 / 120 for i in range(121)]
        import math as _m
        figure = figmod.points_fig(
            [(a * _m.cos(t), b * _m.sin(t), "") for t in th[::10]],
            caption=f"L'ellipse (C) : x²/{a**2} + y²/{b**2} = 1", equal=True)
        params = {"kind": kind, "a": a, "b": b, "c": c}
    else:
        # hyperbola: c^2 = a^2 + b^2
        a, b, c = rng.choice(pool)
        e = sp.Rational(c, a)
        asym = sp.Rational(b, a)
        eq = f"\\dfrac{{x^2}}{{{a**2}}} - \\dfrac{{y^2}}{{{b**2}}} = 1"
        name = "(H)"
        q_text, a_text = ask_block(rng, [
            ("nature",
             [f"Préciser la nature de \\({name}\\) et donner \\(a\\) et \\(b\\).",
              f"Quelle est la nature de \\({name}\\) ? Préciser \\(a\\) et \\(b\\).",
              f"Reconnaître \\({name}\\) et donner \\(a\\) et \\(b\\)."],
             f"hyperbole,\\ a = {a},\\ b = {b}"),
            ("vertices",
             [f"Déterminer les sommets de \\({name}\\).",
              f"Donner les sommets de \\({name}\\).",
              f"Quels sont les sommets de \\({name}\\) ?"],
             f"sommets\\ (\\pm {a}\\,;0)"),
            ("foci",
             [f"Calculer \\(c\\), puis déterminer les foyers de \\({name}\\).",
              f"Déterminer \\(c\\) et les foyers de \\({name}\\).",
              f"Calculer \\(c\\) et donner les foyers."],
             f"c = {c},\\ foyers\\ F(\\pm {c}\\,;0)"),
            ("ecc",
             [f"Calculer l'excentricité \\(e\\) et donner les équations des asymptotes.",
              f"Déterminer \\(e\\) ainsi que les asymptotes de \\({name}\\).",
              f"Quelle est l'excentricité de \\({name}\\) ? Donner ses asymptotes."],
             f"e = {sp.latex(e)},\\ asymptotes\\ y = \\pm {sp.latex(asym)}\\,x"),
        ])
        checks = [
            {"type": "numeric", "expr": f"sqrt({a**2} + {b**2})", "claimed": str(c)},
            # e re-derived as sqrt(a^2+b^2)/a.
            {"type": "numeric", "expr": f"sqrt({a**2} + {b**2})/{a}", "claimed": str(e)},
            # the asymptote slope is re-derived from the focal relation
            # b/a = sqrt(e^2 - 1) = sqrt(c^2/a^2 - 1), so the verifier must work.
            {"type": "numeric", "expr": f"sqrt(({c})**2/({a})**2 - 1)", "claimed": str(asym)},
            {"type": "numeric", "expr": f"{a}**2/{a**2} - 0**2/{b**2}", "claimed": "1"},
        ]
        figure = None
        params = {"kind": kind, "a": a, "b": b, "c": c}

    instr = stem(rng, "conic_ctx", eq=f"\\({eq}\\)") + "\n\n" + q_text
    ans = M(a_text + ".")

    ex = {
        "section": section,
        "topic": "Géométrie — coniques",
        "instruction": instr,
        "final_answer": ans,
        "figure": figure,
        "checks": checks,
        "difficulty": d,
        "params": params,
    }
    return figmod.normalise_figure_flags(ex)


# ============================================================================= #
#  REGISTRY — maps each curriculum topic to the generator(s) that fit it        #
# ============================================================================= #
GENERATORS = {
    "Analyse — fonctions, limites, continuité, dérivation et représentation graphique":
        [gen_derivative, gen_limit],
    "Analyse — intégrales, primitives, aires et volumes": [gen_integral],
    "Analyse — suites définies par une intégrale": [gen_integral_sequence],
    "Analyse — suites numériques": [gen_sequence],
    "Analyse — fonction exponentielle": [gen_exponential],
    "Analyse — fonction logarithme népérien": [gen_logarithm],
    "Probabilités — loi exponentielle": [gen_exponential_law],
    "Géométrie — nombres complexes": [gen_complex],
    "Géométrie — géométrie dans l’espace": [gen_space_geometry],
    "Géométrie — coniques": [gen_conic],
    "Géométrie — similitudes, isométries et transformations du plan": [gen_similitude],
    "Algèbre — matrices, déterminants et systèmes linéaires": [gen_matrix],
    "Arithmétique — congruences, divisibilité, Bézout et équations diophantiennes":
        [gen_arithmetic],
    "Probabilités — loi binomiale et schéma de Bernoulli": [gen_binomial],
    "Statistiques — séries à un caractère": [gen_stats_single],
    "Statistiques — séries à deux caractères, régression et corrélation":
        [gen_stats_regression],
}

# Topics that have no reliable closed-form template (proofs, constructions,
# figure-heavy geometry) are neither generated nor copied from the corpus: the caller reports "no verified template".
UNSUPPORTED_TOPICS_NOTE = (
    "A few topics (conic sections and purely qualitative proof/construction "
    "items) are still left to the human-in-the-loop path: they cannot be made "
    "correct-by-construction with a symbolic engine, and copying them would be "
    "plagiarism. Space geometry and plane similitudes/isométries are now "
    "generated correct-by-construction (see gen_space_geometry, gen_similitude)."
)


# --------------------------------------------------------------------------- #
#  Merge in the templates of generators_extra (imported late: it imports helpers from this module).
# --------------------------------------------------------------------------- #
try:
    from generators_extra import EXTRA_GENERATORS as _EXTRA
    for _topic, _gens in _EXTRA.items():
        GENERATORS.setdefault(_topic, []).extend(_gens)
except Exception as _e:            # never let a bad extra template break the core
    import sys as _sys
    print(f"[verified_generator] extra templates unavailable: {_e}", file=_sys.stderr)

