# -*- coding: utf-8 -*-
r"""
generators_extra.py: correct-by-construction templates for the topics not covered by verified_generator.py.
"""
from __future__ import annotations


import sympy as sp

from verified_generator import (M, canon, pick_difficulty, scale, reject_if,
                                subs_text, assert_nontrivial, stem)
import figures as figmod

x, y, t = sp.symbols("x y t", real=True)


# ============================================================================= #
#  Paraphrase bank for the new templates                                        #
# ============================================================================= #
STEMS = {
    "bijection": [
        "On considère la fonction \\(f\\) définie sur \\({I}\\) par \\(f(x) = {f}\\).",
        "Soit \\(f\\) la fonction définie pour tout \\(x \\in {I}\\) par \\(f(x) = {f}\\).",
        "On note \\(f\\) l'application de \\({I}\\) dans \\(\\mathbb{{R}}\\) telle que "
        "\\(f(x) = {f}\\).",
        "Soit \\(f : {I} \\to \\mathbb{{R}}\\), \\(x \\mapsto {f}\\).",
    ],
    "va_ctx": [
        "Une variable aléatoire \\(X\\) prend ses valeurs dans un ensemble fini. "
        "Sa loi de probabilité est donnée par le tableau ci-dessous.",
        "Le tableau ci-dessous donne la loi de probabilité d'une variable "
        "aléatoire \\(X\\).",
        "Un jeu rapporte un gain \\(X\\) dont la loi de probabilité est décrite "
        "dans le tableau ci-dessous.",
        "On note \\(X\\) le gain algébrique d'un joueur. La loi de \\(X\\) figure "
        "dans le tableau ci-dessous.",
        "La loi de probabilité de la variable aléatoire \\(X\\) est résumée dans "
        "le tableau ci-dessous.",
    ],
    "va_ask": [
        "1) Vérifier que la somme des probabilités vaut 1. 2) Calculer "
        "l'espérance \\(E(X)\\). 3) Calculer la variance \\(V(X)\\) et "
        "l'écart-type \\(\\sigma(X)\\).",
        "1) Justifier qu'il s'agit bien d'une loi de probabilité. 2) Déterminer "
        "\\(E(X)\\). 3) En déduire \\(V(X)\\) puis \\(\\sigma(X)\\).",
        "1) Calculer \\(E(X)\\). 2) Calculer \\(V(X)\\). 3) Donner l'écart-type "
        "\\(\\sigma(X)\\).",
    ],
    "bayes_ctx": [
        "Une usine fabrique des pièces sur deux chaînes. La chaîne \\({A}\\) en "
        "produit une proportion \\({pa}\\), le reste venant de la chaîne "
        "\\({B}\\). L'arbre de probabilité ci-dessous donne la probabilité qu'une "
        "pièce soit défectueuse selon sa chaîne d'origine.",
        "Dans une population, une proportion \\({pa}\\) des individus appartient au "
        "groupe \\({A}\\), les autres au groupe \\({B}\\). L'arbre ci-dessous donne "
        "la probabilité de présenter le caractère \\({D}\\) selon le groupe.",
        "Un test de dépistage est appliqué à une population. L'arbre de "
        "probabilité ci-dessous résume les données de l'énoncé.",
        "Deux fournisseurs \\({A}\\) et \\({B}\\) approvisionnent un magasin. "
        "L'arbre ci-dessous décrit la situation.",
    ],
    "graph_ctx": [
        "On considère le graphe ci-dessous, dont la matrice d'adjacence est "
        "notée \\(M\\) (les sommets sont pris dans l'ordre indiqué).",
        "Le graphe ci-dessous modélise un réseau. On note \\(M\\) sa matrice "
        "d'adjacence, les sommets étant rangés dans l'ordre donné.",
        "Soit \\(G\\) le graphe représenté ci-dessous et \\(M\\) sa matrice "
        "d'adjacence.",
        "On étudie le graphe ci-dessous ; \\(M\\) désigne sa matrice d'adjacence.",
    ],
    "counting_ctx": [
        "Une urne contient \\({n}\\) jetons numérotés, tous distincts.",
        "Un club compte \\({n}\\) membres, tous distincts.",
        "On dispose de \\({n}\\) objets deux à deux distincts.",
        "Une classe compte \\({n}\\) élèves.",
        "Un sac contient \\({n}\\) boules distinctes.",
    ],
    "ode_ctx": [
        "On considère l'équation différentielle \\((E) : {eq}\\).",
        "Soit \\((E)\\) l'équation différentielle \\({eq}\\).",
        "On s'intéresse à l'équation différentielle \\((E) : {eq}\\), d'inconnue "
        "la fonction \\(y\\) de la variable \\(x\\).",
        "On note \\((E)\\) l'équation différentielle \\({eq}\\).",
    ],
}


def stem(rng, key, **kw):
    pool = STEMS.get(key) or []
    if not pool:
        return ""
    s = rng.choice(pool)
    return s.format(**kw) if kw else s


# ============================================================================= #
#  1. Analyse — fonctions réciproques et bijection                              #
# ============================================================================= #
def gen_bijection(rng, section, difficulty=None):
    r"""f is strictly monotone on an interval I -> it is a bijection onto f(I).
    Ask for f(I), for f^{-1}(c), and verify f(f^{-1}(c)) = c symbolically.
    """
    d = pick_difficulty(rng, difficulty)

    a = rng.randint(1, 4)
    b = rng.randint(-3, 3)
    family = rng.choice(scale(
        d,
        ["affine", "square"],
        ["square", "exp", "sqrt"],
        ["exp", "log", "cube"],
    ))

    if family == "affine":
        reject_if(a == 0, "affine with a=0 is not injective")
        f = a * x + b
        I_tex, dom = r"\mathbb{R}", sp.Interval(-sp.oo, sp.oo)
        finv = (x - b) / a
    elif family == "square":
        f = a * x**2 + b
        I_tex, dom = r"[0\,;\,+\infty[", sp.Interval(0, sp.oo)
        finv = sp.sqrt((x - b) / a)
    elif family == "cube":
        f = a * x**3 + b
        I_tex, dom = r"\mathbb{R}", sp.Interval(-sp.oo, sp.oo)
        finv = sp.cbrt((x - b) / a)
    elif family == "sqrt":
        f = a * sp.sqrt(x) + b
        I_tex, dom = r"[0\,;\,+\infty[", sp.Interval(0, sp.oo)
        finv = ((x - b) / a) ** 2
    elif family == "exp":
        f = a * sp.exp(x) + b
        I_tex, dom = r"\mathbb{R}", sp.Interval(-sp.oo, sp.oo)
        finv = sp.log((x - b) / a)
    else:  # log
        f = a * sp.log(x) + b
        I_tex, dom = r"]0\,;\,+\infty[", sp.Interval(0, sp.oo, left_open=True)
        finv = sp.exp((x - b) / a)

    # POST-CONDITION: f must actually be strictly monotone on I (else no bijection)
    fp = sp.diff(f, x)
    test_pts = [sp.Rational(1, 2), sp.Integer(1), sp.Integer(2), sp.Integer(3)]
    signs = set()
    for p in test_pts:
        if p in dom:
            try:
                s = sp.sign(fp.subs(x, p))
                if s.is_number:
                    signs.add(int(s))
            except Exception:
                pass
    reject_if(len(signs) != 1 or 0 in signs, "f is not strictly monotone on I")

    # pick several points INSIDE the image J so the round trip is testable.
    # NOTE: the identity f(f^-1(u)) = u holds on J, NOT on all of R — for the
    # square family SymPy correctly returns Abs(x-b)+b, which differs from x
    # below b. So we verify the round trip by EVALUATION at points of J, which
    # is both correct and a genuinely independent check.
    x0s = [p for p in (sp.Rational(1, 2), sp.Integer(1), sp.Integer(2),
                       sp.Integer(3), sp.Integer(4)) if p in dom]
    reject_if(len(x0s) < 3, "not enough sample points in the domain")
    x0 = rng.choice(x0s)
    c = canon(f.subs(x, x0))
    reject_if(not c.is_number, "c is not numeric")

    inv_at_c = canon(finv.subs(x, c))
    # the round trip MUST close, or the template is wrong (never ship it)
    reject_if(sp.simplify(f.subs(x, inv_at_c) - c) != 0, "f(f^-1(c)) != c")

    instr = (stem(rng, "bijection", I=I_tex, f=sp.latex(f)) + " "
             f"1) Montrer que \\(f\\) réalise une bijection de \\({I_tex}\\) sur un "
             f"intervalle \\(J\\) que l'on précisera. "
             f"2) Déterminer l'expression de \\(f^{{-1}}(x)\\). "
             f"3) Calculer \\(f^{{-1}}({sp.latex(c)})\\).")

    ans = M(f"f^{{-1}}(x) = {sp.latex(finv)},\\qquad "
            f"f^{{-1}}({sp.latex(c)}) = {sp.latex(inv_at_c)}")

    # substitute TEXTUALLY so the verifier must do the arithmetic. Writing
    # str(finv.subs(x, c)) made SymPy collapse the expression to the very number
    # it was about to be compared with — "3" == "3", a check that cannot fail.
    checks = [
        {"type": "numeric", "expr": subs_text(finv, c), "claimed": str(inv_at_c)},
        {"type": "numeric", "expr": subs_text(f, inv_at_c), "claimed": str(c)},
    ]
    # round-trip f(f^-1(y)) = y at three further points of J
    for xi in x0s[:3]:
        ci = canon(f.subs(x, xi))
        checks.append({"type": "numeric",
                       "expr": subs_text(f, sp.sympify(subs_text(finv, ci))),
                       "claimed": str(ci)})
    assert_nontrivial(checks, minimum=3)
    return {
        "section": section,
        "topic": "Analyse — fonctions réciproques et bijection",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": d,
        "params": {"f": str(f), "finv": str(finv), "family": family},
        "requires_figure": False,
    }


# ============================================================================= #
#  2. Probabilités — variables aléatoires, espérance et variance                #
#     (the law of X is a TABLE — the statement cannot be read without it)        #
# ============================================================================= #
def gen_random_variable(rng, section, difficulty=None):
    d = pick_difficulty(rng, difficulty)
    k = scale(d, 3, 4, 5)

    # build a genuine probability law with rational weights summing to 1
    denom = rng.choice([8, 10, 12, 16, 20])
    while True:
        parts = [rng.randint(1, denom - k + 1) for _ in range(k)]
        if sum(parts) == denom and all(p > 0 for p in parts):
            break
        # renormalise by construction instead of rejection-sampling forever
        parts = [1] * k
        rest = denom - k
        for _ in range(rest):
            parts[rng.randrange(k)] += 1
        break

    probs = [sp.Rational(p, denom) for p in parts]
    reject_if(sum(probs) != 1, "probabilities do not sum to 1")

    lo, hi = scale(d, (-2, 5), (-5, 10), (-10, 20))
    values = sorted(rng.sample(range(lo, hi + 1), k))

    E = canon(sum(sp.Integer(v) * p for v, p in zip(values, probs)))
    E2 = sum(sp.Integer(v) ** 2 * p for v, p in zip(values, probs))
    V = canon(E2 - E**2)
    reject_if(V == 0, "degenerate: zero variance")
    S = canon(sp.sqrt(V))

    figure = figmod.table_fig(
        ["xi"] + [str(v) for v in values],
        [["P(X = xi)"] + [sp.latex(p) for p in probs]],
        caption="Loi de probabilité de X",
    )

    instr = stem(rng, "va_ctx") + " " + stem(rng, "va_ask")
    ans = M(f"E(X) = {sp.latex(E)},\\ V(X) = {sp.latex(V)},\\ "
            f"\\sigma(X) = {sp.latex(S)} \\approx {float(S):.3f}")

    vals_s = ",".join(str(v) for v in values)
    probs_s = ",".join(str(p) for p in probs)
    checks = [
        {"type": "expectation_discrete", "values": vals_s, "probs": probs_s,
         "claimed": str(E)},
        {"type": "variance_discrete", "values": vals_s, "probs": probs_s,
         "claimed": str(V)},
        {"type": "numeric", "expr": "+".join(str(p) for p in probs), "claimed": "1"},
    ]
    return {
        "section": section,
        "topic": "Probabilités — variables aléatoires, espérance et variance",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": d,
        "params": {"values": values, "probs": [str(p) for p in probs]},
        "figure": figure,
        "requires_figure": True,
    }


# ============================================================================= #
#  3. Probabilités — conditionnement, probabilités totales et Bayes             #
#     (the data live in a PROBABILITY TREE)                                      #
# ============================================================================= #
def gen_bayes(rng, section, difficulty=None):
    d = pick_difficulty(rng, difficulty)

    A, B, D = "A", "B", "D"
    pa = sp.Rational(rng.randint(2, 8), 10)
    pb = 1 - pa
    reject_if(pa in (0, 1), "degenerate prior")

    dens = scale(d, [10, 20], [20, 25, 50], [50, 100])
    pd_a = sp.Rational(rng.randint(1, 9), rng.choice(dens))
    pd_b = sp.Rational(rng.randint(1, 9), rng.choice(dens))
    reject_if(pd_a == pd_b, "identical conditionals make Bayes trivial")
    reject_if(pd_a >= 1 or pd_b >= 1, "conditional probability >= 1")

    # law of total probability, then Bayes — both derived by SymPy
    pD = canon(pa * pd_a + pb * pd_b)
    reject_if(pD == 0, "P(D) = 0")
    p_a_given_D = canon(pa * pd_a / pD)

    figure = figmod.tree_fig([
        {"label": A, "p": float(pa),
         "children": [{"label": D, "p": float(pd_a)},
                      {"label": "non " + D, "p": float(1 - pd_a)}]},
        {"label": B, "p": float(pb),
         "children": [{"label": D, "p": float(pd_b)},
                      {"label": "non " + D, "p": float(1 - pd_b)}]},
    ], caption="Arbre de probabilité")

    instr = (stem(rng, "bayes_ctx", A=A, B=B, D=D, pa=sp.latex(pa)) + " "
             f"1) Calculer \\(P({A} \\cap {D})\\). "
             f"2) Calculer \\(P({D})\\) à l'aide de la formule des probabilités totales. "
             f"3) Une pièce prélevée au hasard présente le caractère \\({D}\\). "
             f"Calculer la probabilité qu'elle provienne de \\({A}\\), "
             f"c'est-à-dire \\(P({A} \\mid {D})\\).")

    inter = canon(pa * pd_a)
    ans = M(f"P({A} \\cap {D}) = {sp.latex(inter)},\\quad "
            f"P({D}) = {sp.latex(pD)},\\quad "
            f"P({A} \\mid {D}) = {sp.latex(p_a_given_D)} \\approx "
            f"{float(p_a_given_D):.4f}")

    checks = [
        {"type": "numeric", "expr": f"({pa})*({pd_a})", "claimed": str(inter)},
        {"type": "numeric", "expr": f"({pa})*({pd_a})+({pb})*({pd_b})",
         "claimed": str(pD)},
        {"type": "numeric",
         "expr": f"(({pa})*({pd_a}))/(({pa})*({pd_a})+({pb})*({pd_b}))",
         "claimed": str(p_a_given_D)},
    ]
    return {
        "section": section,
        "topic": "Probabilités — conditionnement, probabilités totales et Bayes",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": d,
        "params": {"pa": str(pa), "pd_a": str(pd_a), "pd_b": str(pd_b)},
        "figure": figure,
        "requires_figure": True,
    }


# ============================================================================= #
#  4. Graphes — théorie des graphes et graphes probabilistes                    #
#     (the GRAPH itself is the statement)                                       #
# ============================================================================= #
def gen_graph_theory(rng, section, difficulty=None):
    d = pick_difficulty(rng, difficulty)
    nv = scale(d, 4, 5, 6)
    V = [chr(ord("A") + i) for i in range(nv)]

    # sample a connected simple graph
    edges = set()
    for i in range(1, nv):                       # spanning tree -> connected
        j = rng.randrange(i)
        edges.add(tuple(sorted((V[i], V[j]))))
    extra = scale(d, 1, 2, 4)
    tries = 0
    while len(edges) < nv - 1 + extra and tries < 60:
        u, v = rng.sample(V, 2)
        edges.add(tuple(sorted((u, v))))
        tries += 1
    E = sorted(edges)
    reject_if(len(E) < nv - 1, "graph not connected")

    idx = {v: i for i, v in enumerate(V)}
    Mx = sp.zeros(nv, nv)
    for u, v in E:
        Mx[idx[u], idx[v]] = 1
        Mx[idx[v], idx[u]] = 1

    # degrees + number of walks of length p between two vertices = (M^p)[i][j]
    degrees = [int(sum(Mx.row(i))) for i in range(nv)]
    p = scale(d, 2, 2, 3)
    Mp = Mx ** p
    u, w = rng.sample(V, 2)
    nwalks = int(Mp[idx[u], idx[w]])

    figure = figmod.graph_fig(V, [(a, b) for a, b in E], caption="Graphe G")

    instr = (stem(rng, "graph_ctx") + " "
             f"1) Donner le degré de chaque sommet et vérifier la relation "
             f"\\(\\sum \\deg(v) = 2\\,|E|\\). "
             f"2) Écrire la matrice d'adjacence \\(M\\). "
             f"3) Déterminer le nombre de chaînes de longueur \\({p}\\) reliant "
             f"\\({u}\\) à \\({w}\\), en utilisant \\(M^{{{p}}}\\).")

    ans = M(f"\\deg = ({', '.join(str(g) for g in degrees)}),\\quad "
            f"\\sum \\deg(v) = {sum(degrees)} = 2 \\times {len(E)},\\quad "
            f"(M^{{{p}}})_{{{u}{w}}} = {nwalks}")

    Ms = f"Matrix({Mx.tolist()})"
    Mp_prev = Mx ** (p - 1)
    Mps = f"Matrix({(Mx ** p).tolist()})"

    # The walk count is the (u,w) entry of M^p. Written out as an explicit sum
    # over intermediate vertices, it is arithmetic the verifier must actually
    # perform, not a value handed back to it.
    i, j = idx[u], idx[w]
    if p == 2:
        terms = [f"{int(Mx[i, a])}*{int(Mx[a, j])}" for a in range(nv)]
    else:  # p == 3
        terms = [f"{int(Mx[i, a])}*{int(Mx[a, b])}*{int(Mx[b, j])}"
                 for a in range(nv) for b in range(nv)]
    walk_expr = "+".join(terms)

    checks = [
        {"type": "numeric", "expr": "+".join(str(g) for g in degrees),
         "claimed": str(2 * len(E))},
        # real matrix multiplication: M * M^(p-1) must equal M^p
        {"type": "matrix_product", "A": Ms, "B": f"Matrix({Mp_prev.tolist()})",
         "claimed": Mps},
        {"type": "numeric", "expr": walk_expr, "claimed": str(nwalks)},
    ]
    return {
        "section": section,
        "topic": "Graphes — théorie des graphes et graphes probabilistes",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": d,
        "params": {"vertices": V, "edges": [list(e) for e in E], "p": p},
        "figure": figure,
        "requires_figure": True,
    }


# ============================================================================= #
#  5. Probabilités — dénombrement et équiprobabilité                            #
# ============================================================================= #
def gen_counting(rng, section, difficulty=None):
    d = pick_difficulty(rng, difficulty)
    n = rng.randint(*scale(d, (5, 8), (8, 12), (12, 18)))
    k = rng.randint(2, max(2, min(4, n - 1)))
    reject_if(k >= n, "k must be < n")

    kind = rng.choice(scale(d, ["combination"], ["combination", "arrangement"],
                            ["combination", "arrangement", "mixed"]))

    if kind == "combination":
        total = sp.binomial(n, k)
        ask = (f"On tire simultanément \\({k}\\) objets parmi les \\({n}\\). "
               f"1) Combien de tirages différents peut-on obtenir ? ")
        expr = f"binomial({n},{k})"
    elif kind == "arrangement":
        total = sp.factorial(n) / sp.factorial(n - k)
        ask = (f"On tire successivement et SANS remise \\({k}\\) objets parmi les "
               f"\\({n}\\). 1) Combien de tirages ordonnés différents peut-on "
               f"obtenir ? ")
        expr = f"factorial({n})/factorial({n-k})"
    else:
        total = sp.binomial(n, k)
        ask = (f"On choisit au hasard \\({k}\\) objets parmi les \\({n}\\). "
               f"1) Dénombrer les choix possibles. ")
        expr = f"binomial({n},{k})"

    # a favourable sub-count: r of the n objects are "marked"
    r = rng.randint(1, max(1, min(k, n - k)))
    fav = sp.binomial(r, 1) * sp.binomial(n - r, k - 1) if kind != "arrangement" \
        else sp.binomial(r, 1) * sp.factorial(n - 1) / sp.factorial(n - k)
    fav = sp.nsimplify(fav)
    reject_if(total == 0, "empty sample space")
    prob = canon(sp.Rational(fav, total))
    reject_if(prob > 1, "probability > 1")

    instr = (stem(rng, "counting_ctx", n=n) + " " + ask
             + f"2) Parmi ces \\({n}\\) objets, \\({r}\\) sont marqués. "
               f"En situation d'équiprobabilité, calculer la probabilité "
               f"d'obtenir EXACTEMENT un objet marqué.")

    ans = M(f"\\text{{total}} = {sp.latex(total)},\\quad "
            f"\\text{{favorables}} = {sp.latex(fav)},\\quad "
            f"p = {sp.latex(prob)} \\approx {float(prob):.4f}")

    checks = [
        {"type": "numeric", "expr": expr, "claimed": str(total)},
        {"type": "numeric", "expr": f"({fav})/({total})", "claimed": str(prob)},
    ]
    return {
        "section": section,
        "topic": "Probabilités — dénombrement et équiprobabilité",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": d,
        "params": {"n": n, "k": k, "r": r, "kind": kind},
        "requires_figure": False,
    }


# ============================================================================= #
#  6. Analyse — équations différentielles                                       #
# ============================================================================= #
def gen_diff_equation(rng, section, difficulty=None):
    d = pick_difficulty(rng, difficulty)
    sp.Function("y")

    kind = rng.choice(scale(d, ["linear1"], ["linear1", "linear1_const"],
                            ["linear1_const", "harmonic"]))

    if kind == "linear1":
        # y' = a y ,  y(0) = y0
        a = rng.choice([-3, -2, -1, 1, 2, 3])
        y0 = rng.randint(1, 5)
        eq_tex = f"y' = {a}y"
        sol = y0 * sp.exp(a * x)
        cond = f"y(0) = {y0}"
        resid = sp.diff(sol, x) - a * sol
        resid_expr = f"diff({sp.sstr(sol)}, x) - ({a})*({sp.sstr(sol)})"

    elif kind == "linear1_const":
        # y' = a y + b ,  y(0) = y0
        a = rng.choice([-3, -2, -1, 1, 2, 3])
        b = rng.choice([-4, -2, 2, 3, 4])
        y0 = rng.randint(0, 4)
        reject_if(a == 0, "a = 0 makes it not a first-order linear ODE")
        eq_tex = f"y' = {a}y {'+' if b >= 0 else '-'} {abs(b)}"
        part = sp.Rational(-b, a)
        sol = (y0 - part) * sp.exp(a * x) + part
        cond = f"y(0) = {y0}"
        resid = sp.diff(sol, x) - (a * sol + b)
        resid_expr = f"diff({sp.sstr(sol)}, x) - (({a})*({sp.sstr(sol)}) + ({b}))"

    else:
        # y'' + w^2 y = 0 ,  y(0)=A, y'(0)=0
        w = rng.randint(1, 4)
        Amp = rng.randint(1, 5)
        eq_tex = f"y'' + {w**2}y = 0"
        sol = Amp * sp.cos(w * x)
        cond = f"y(0) = {Amp},\\ y'(0) = 0"
        resid = sp.diff(sol, x, 2) + w**2 * sol
        resid_expr = f"diff({sp.sstr(sol)}, x, 2) + ({w})**2*({sp.sstr(sol)})"

    sol = canon(sol)
    # POST-CONDITION: the claimed solution must actually satisfy (E). If SymPy
    # cannot drive the residual to zero, the template is wrong — reject, never ship.
    reject_if(sp.simplify(resid) != 0, "claimed solution does not satisfy the ODE")

    instr = (stem(rng, "ode_ctx", eq=eq_tex) + " "
             f"1) Résoudre \\((E)\\) sur \\(\\mathbb{{R}}\\). "
             f"2) Déterminer la solution particulière vérifiant \\({cond}\\). "
             f"3) Calculer \\(y(1)\\) pour cette solution.")

    y_at_1 = canon(sol.subs(x, 1))
    ans = M(f"y(x) = {sp.latex(sol)},\\qquad y(1) = {sp.latex(y_at_1)} "
            f"\\approx {float(y_at_1):.4f}")

    # The residual is handed over unevaluated: the verifier differentiates the claimed solution and substitutes it into (E).
    checks = [
        {"type": "equivalence", "lhs": resid_expr, "rhs": "0"},
        {"type": "numeric", "expr": subs_text(sol, 1), "claimed": str(y_at_1)},
    ]
    assert_nontrivial(checks, minimum=2)
    return {
        "section": section,
        "topic": "Analyse — équations différentielles",
        "instruction": instr,
        "final_answer": ans,
        "checks": checks,
        "difficulty": d,
        "params": {"kind": kind, "sol": str(sol)},
        "requires_figure": False,
    }


# ============================================================================= #
#  Registry contribution — merged into verified_generator.GENERATORS            #
# ============================================================================= #
EXTRA_GENERATORS = {
    "Analyse — fonctions réciproques et bijection": [gen_bijection],
    "Probabilités — variables aléatoires, espérance et variance": [gen_random_variable],
    "Probabilités — conditionnement, probabilités totales et Bayes": [gen_bayes],
    "Graphes — théorie des graphes et graphes probabilistes": [gen_graph_theory],
    "Probabilités — dénombrement et équiprobabilité": [gen_counting],
    "Analyse — équations différentielles": [gen_diff_equation],
}
