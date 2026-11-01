"""Build the free-problem set (deterministic).  Gold answers come from the construction parameters (roots chosen first,
functions chosen first), not from the certifier's parser, so a misread problem shows up as a wrong certification.
Kinds: equation (quadratic with chosen rational roots, linear, exponential), derivative, definite integral, limit, value, and
two forms the certifier does not recognise (inequality, system) that must stay uncertified.  French and English wording.
Splits: dev (seed 0) and test (seed 1).   Output: evaluation/data/free_problems.jsonl
"""
import json
import random
from pathlib import Path

import sympy as sp

ROOT = Path(__file__).resolve().parents[2]
x = sp.Symbol("x")
N_PER_KIND = {"dev": 5, "test": 10}


def tex(e):
    return sp.latex(e).replace("\\log", "\\ln")


def build(split, seed):
    rng = random.Random(seed)
    out = []

    def add(kind, lang, problem, gold):
        out.append({"id": f"{split}-{len(out) + 1:03d}", "split": split, "kind": kind, "lang": lang, "problem": problem,
                    "gold": gold})

    for i in range(N_PER_KIND[split]):
        lang = "fr" if i % 3 else "en"
        r1, r2 = rng.choice([-5, -3, -2, -1, 1, 2, 3, 4, 6]), sp.Rational(rng.choice([-7, -1, 1, 3, 5, 9]), rng.choice([1, 2]))
        a = rng.choice([1, 2, 3])
        poly = sp.expand(a * (x - r1) * (x - r2))
        p = (f"Résoudre dans \\(\\mathbb{{R}}\\) l'équation \\({tex(poly)} = 0\\)." if lang == "fr"
             else f"Solve the equation \\({tex(poly)} = 0\\) over the reals.")
        add("equation", lang, p, ", ".join(tex(v) for v in sorted({r1, r2})))
        k, b, c = rng.choice([2, 3, 5, 7]), rng.randint(-9, 9), rng.randint(10, 40)
        add("equation_linear", lang, (f"Résoudre \\({k}x + {b} = {c}\\)." if lang == "fr" else f"Solve \\({k}x + {b} = {c}\\).")
            .replace("+ -", "- "), tex(sp.Rational(c - b, k)))
        m = rng.choice([2, 3, 5])
        add("equation_exp", lang, f"Résoudre dans \\(\\mathbb{{R}}\\) : \\(e^{{2x}} = {m}\\)." if lang == "fr" else
            f"Solve \\(e^{{2x}} = {m}\\) for real x.", tex(sp.log(m) / 2))
        f = rng.choice([x ** 2 * sp.exp(x), sp.log(x) / x, (x ** 2 + 1) / (x - 2), x * sp.sqrt(x + 1), sp.exp(-x) * (x + rng.randint(1, 4))])
        add("derivative", lang, (f"Calculer la dérivée de la fonction \\(f(x) = {tex(f)}\\)." if lang == "fr"
                                 else f"Find the derivative of \\(f(x) = {tex(f)}\\)."), tex(sp.simplify(sp.diff(f, x))))
        lo, hi = rng.randint(0, 2), rng.randint(3, 5)
        g = rng.choice([rng.randint(1, 4) * x ** 2 + rng.randint(-3, 3), 1 / x, sp.exp(x), 2 * x + 1])
        add("integral", lang, (f"Calculer \\(\\int_{{{max(lo, 1) if g == 1 / x else lo}}}^{{{hi}}} {tex(g)} \\, dx\\)." if lang == "fr"
                               else f"Compute \\(\\int_{{{max(lo, 1) if g == 1 / x else lo}}}^{{{hi}}} {tex(g)} \\, dx\\)."),
            tex(sp.integrate(g, (x, max(lo, 1) if g == 1 / x else lo, hi))))
        p1, q1 = rng.randint(1, 6), rng.randint(1, 6)
        h = (p1 * x ** 2 + rng.randint(-5, 5) * x + 1) / (q1 * x ** 2 + rng.randint(1, 5))
        add("limit", lang, (f"Calculer \\(\\lim_{{x \\to +\\infty}} {tex(h)}\\)." if lang == "fr"
                            else f"Compute \\(\\lim_{{x \\to +\\infty}} {tex(h)}\\)."), tex(sp.Rational(p1, q1)))
        u, v, w = rng.randint(1, 9), rng.randint(2, 9), rng.randint(2, 9)
        add("value", lang, (f"Calculer \\(\\frac{{{u}}}{{{v}}} + \\frac{{{w}}}{{{v + 1}}}\\)." if lang == "fr"
                            else f"Compute \\(\\frac{{{u}}}{{{v}}} + \\frac{{{w}}}{{{v + 1}}}\\)."),
            tex(sp.Rational(u, v) + sp.Rational(w, v + 1)))
        s1 = rng.randint(1, 6)
        add("inequality", lang, (f"Résoudre dans \\(\\mathbb{{R}}\\) l'inéquation \\(x^2 - {s1 * s1} < 0\\)." if lang == "fr"
                                 else f"Solve the inequality \\(x^2 - {s1 * s1} < 0\\)."), f"]-{s1}; {s1}[")
        xs, ys = rng.randint(-4, 4), rng.randint(-4, 4)
        add("system", lang, (f"Résoudre le système \\(x + y = {xs + ys}\\) et \\(x - y = {xs - ys}\\)." if lang == "fr"
                             else f"Solve the system \\(x + y = {xs + ys}\\), \\(x - y = {xs - ys}\\)."), f"({xs}, {ys})")
    return out


def main():
    rows = build("dev", 0) + build("test", 1)
    path = ROOT / "evaluation" / "data" / "free_problems.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} problems -> {path}")


if __name__ == "__main__":
    main()
