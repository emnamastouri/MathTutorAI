"""Step-level checking of a student's work against the hidden reference derivation.

``check_steps(message, task)`` parses the student's steps (lines or ``=`` chains such as ``f'(x) = A = B``), checks each one
with SymPy (random-point equivalence) and, at the first wrong step, names the error type:

  sign            the result is the negative of the expected one, or one additive term has the wrong sign
  missing_rule    a differentiation rule was skipped (product, quotient or chain rule)
  wrong_formula   a basic derivative formula was misapplied (power, exp, ln, sqrt, 1/x)
  arithmetic      same structure, a numeric slip (a coefficient or a constant term is off)
  domain          a solution outside the domain of definition was kept (e.g. log of a negative number)
  unknown         the step is wrong but matches none of the above

``task`` describes the hidden reference: {"kind": "derivative", "function": "x**2*exp(x)"} or {"kind": "equation",
"equation": "log(x) + log(x - 2) = log(3)", "domain": "x > 2"} or {"kind": "value", "expr": "(1+2+7+9)/4"}.
``hint(diag, lang)`` returns an error-specific hint that never states the expected result.
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                        standard_transformations)

X = sp.Symbol("x")
_T = standard_transformations + (implicit_multiplication_application, convert_xor)
_LOCAL = {"x": X, "e": sp.E, "ln": sp.log, "log": sp.log, "exp": sp.exp, "sqrt": sp.sqrt, "pi": sp.pi}


# ------------------------------------------------------------------------------------------------ parsing
def parse_math(s: str) -> Optional[sp.Expr]:
    s = (s or "").strip().strip(".;,")
    if not s:
        return None
    if "\\" in s or "{" in s:
        try:
            from src.verification.claims import tex2sympy
            e = tex2sympy(s)
            if e is not None:
                return e.subs({sym: X for sym in e.free_symbols if str(sym) == "x"})
        except Exception:
            pass
    s = s.replace("×", "*").replace("·", "*").replace("−", "-").replace("÷", "/")
    s = re.sub(r"\be\^\s*\(([^()]+)\)", r"exp(\1)", s)          # e^(2x)
    s = re.sub(r"\be\^\s*\{([^{}]+)\}", r"exp(\1)", s)          # e^{2x}
    s = re.sub(r"\be\^\s*([\w.]+)", r"exp(\1)", s)              # e^x
    try:
        return parse_expr(s, local_dict=dict(_LOCAL), transformations=_T)
    except Exception:
        return None


_LHS = re.compile(r"^\s*(?:[a-zA-Z]\s*'?\s*\(\s*x\s*\)|y'?|[a-zA-Z]'|\\bar\s*\{?[xyXY]\}?|\\overline\{[xyXY]\}|[A-Za-z_]+)\s*$")


def split_steps(message: str) -> List[Dict]:
    """[{'lhs': 'f'(x)' | None, 'rhs': [expr strings...], 'raw': line}] from lines and = chains (LaTeX delimiters removed)."""
    msg = re.sub(r"\\\(|\\\)|\\\[|\\\]|\$", " ", message or "")
    lines = [l.strip() for l in re.split(r"\n|;|⇒|=>|\bdonc\b|\bso\b|\bthen\b|\balors\b", msg) if l.strip()]
    steps = []
    for line in lines:
        if "=" not in line:
            continue
        parts = [p.strip() for p in line.split("=")]
        lhs = parts[0]
        lhs_word = re.sub(r"^.*?(?:est|is|:)\s*", "", lhs) if re.search(r"\b(est|is)\b|:", lhs) else lhs
        rhs = parts[1:]
        if _LHS.match(lhs_word or ""):
            steps.append({"lhs": lhs_word.strip(), "rhs": rhs, "raw": line})
        else:
            steps.append({"lhs": None, "rhs": [lhs_word] + rhs, "raw": line})
    return steps


# ------------------------------------------------------------------------------------------------ equivalence
def same(a: sp.Expr, b: sp.Expr, n: int = 8, rng=None) -> Optional[bool]:
    """Random-point equivalence on points where both are defined (None if undecidable)."""
    rng = rng or random.Random(5)
    try:
        d = sp.simplify(a - b)
        if d == 0:
            return True
    except Exception:
        pass
    fa, fb = sp.lambdify(X, a, "mpmath"), sp.lambdify(X, b, "mpmath")
    ok = 0
    for _ in range(40):
        x0 = rng.uniform(0.3, 3.7)
        try:
            va, vb = complex(fa(x0)), complex(fb(x0))
        except Exception:
            continue
        if abs(va.imag) > 1e-9 or abs(vb.imag) > 1e-9:
            continue
        if abs(va - vb) > 1e-7 * max(1.0, abs(va)):
            return False
        ok += 1
        if ok >= n:
            return True
    return None


# ------------------------------------------------------------------------------------------------ derivative error model
def _terms(e):
    return sp.Add.make_args(sp.expand(e))


def _partial(f: sp.Expr, node: sp.Expr) -> sp.Expr:
    """d f / d node, treating the sub-expression ``node`` as a variable."""
    if node == f:
        return sp.Integer(1)
    u = sp.Dummy("u")
    g = f.xreplace({node: u})
    return sp.diff(g, u).xreplace({u: node}) if g.has(u) else sp.Integer(0)


def _derivative_mutants(f: sp.Expr) -> Dict[str, List[sp.Expr]]:
    """Expressions a student would write after a typical mistake (computed from the structure of f)."""
    out = {"missing_rule": [], "wrong_formula": []}
    d = sp.diff(f, X)
    # product rule skipped: u'v' ; u'v ; u v'
    for t in sp.Add.make_args(f):
        if isinstance(t, sp.Mul):
            fac = [a for a in t.args if a.has(X)]
            if len(fac) >= 2:
                u, v = fac[0], sp.Mul(*fac[1:])
                c = sp.Mul(*[a for a in t.args if not a.has(X)])
                rest = sp.diff(f - t, X)
                out["missing_rule"] += [rest + c * sp.diff(u, X) * sp.diff(v, X), rest + c * sp.diff(u, X) * v,
                                        rest + c * u * sp.diff(v, X)]
    # quotient rule as u'/v' or (u'v + uv')/v^2
    num, den = sp.fraction(sp.together(f))
    if den.has(X):
        out["missing_rule"] += [sp.diff(num, X) / sp.diff(den, X),
                                (sp.diff(num, X) * den + num * sp.diff(den, X)) / den ** 2]
    # chain rule skipped: g'(h(x)) written without the factor h'(x)
    for node in sp.preorder_traversal(f):
        if isinstance(node, (sp.exp, sp.log, sp.sin, sp.cos)) or (isinstance(node, sp.Pow) and node.exp.is_number
                                                                     and node.base != X and node.base.has(X)):
            inner = node.args[0] if not isinstance(node, sp.Pow) else node.base
            if inner != X and inner.has(X):
                h = sp.diff(inner, X)
                if h != 0:
                    contrib = _partial(f, node) * sp.diff(node, X)
                    out["missing_rule"].append(d - contrib + contrib / h)
    # wrong elementary formulas
    for node in sp.preorder_traversal(f):
        coeff = _partial(f, node)
        if isinstance(node, sp.exp):                       # (e^u)' written as e^u
            out["wrong_formula"].append(d - coeff * sp.diff(node, X) + coeff * node)
        if isinstance(node, sp.log):                        # (ln u)' written as 1/u^2 or ln(u)
            u = node.args[0]
            out["wrong_formula"] += [d - coeff * sp.diff(node, X) + coeff * sp.diff(u, X) / u ** 2,
                                     d - coeff * sp.diff(node, X) + coeff * sp.diff(u, X) * node]
        if isinstance(node, sp.Pow) and node.base == X and node.exp.is_number and node.exp != 1:
            n = node.exp                                   # (x^n)' written as n x^n or x^(n-1)
            out["wrong_formula"] += [d - coeff * n * X ** (n - 1) + coeff * n * X ** n,
                                     d - coeff * n * X ** (n - 1) + coeff * X ** (n - 1)]
    return out


def classify_derivative(student: sp.Expr, f: sp.Expr) -> str:
    d = sp.diff(f, X)
    if same(student, -d):
        return "sign"
    terms = _terms(d)
    if len(terms) > 1:
        for t in terms:
            if same(student, d - 2 * t):
                return "sign"
    muts = _derivative_mutants(f)
    for kind in ("missing_rule", "wrong_formula"):
        for m in muts[kind]:
            try:
                if same(student, m):
                    return kind
            except Exception:
                continue
    diff = sp.simplify(student - d)
    if diff.is_number:                                        # off by a constant term
        return "arithmetic"
    ratio = sp.simplify(student / d) if d != 0 else None
    if ratio is not None and ratio.is_number and ratio not in (0, -1):
        return "arithmetic"                                   # a global coefficient slip
    st, dt = _terms(student), _terms(d)
    if len(st) == len(dt):                                    # same structure, one term's coefficient off
        bad = [(a, b) for a, b in zip(sorted(st, key=sp.default_sort_key), sorted(dt, key=sp.default_sort_key))
               if not same(a, b)]
        if len(bad) == 1:
            r = sp.simplify(bad[0][0] / bad[0][1])
            if r.is_number:
                return "sign" if r == -1 else "arithmetic"
    return "unknown"


# ------------------------------------------------------------------------------------------------ main entry
def check_steps(message: str, task: Dict) -> Dict:
    """{'n_steps', 'first_error': {'step', 'raw', 'type'} | None, 'all_correct': bool | None}"""
    steps = split_steps(message)
    kind = task.get("kind")
    res = {"n_steps": len(steps), "first_error": None, "all_correct": None}
    if not steps:
        return res
    if kind == "derivative":
        f = parse_math(task["function"])
        ref = sp.diff(f, X)
        prev = None
        for i, s in enumerate(steps, 1):
            for j, r in enumerate(s["rhs"]):
                e = parse_math(r)
                if e is None:
                    continue
                target = ref if prev is None else prev
                ok = same(e, target)
                if ok is False:
                    if prev is None:                       # the first expression of the derivative: diagnose against f'
                        typ = classify_derivative(e, f)
                    else:                                  # a correct line rewritten wrongly: an algebra slip
                        typ = "sign" if same(e, -prev) else "arithmetic"
                    res["first_error"] = {"step": i, "raw": s["raw"], "type": typ}
                    res["all_correct"] = False
                    return res
                prev = e
        res["all_correct"] = prev is not None
        return res
    if kind == "equation":
        lhs, rhs = task["equation"].split("=", 1)
        eq = parse_math(lhs) - parse_math(rhs)
        dom = parse_domain(task.get("domain"))
        true_sol = solutions(eq, dom)
        for i, s in enumerate(steps, 1):
            if s["lhs"] and s["lhs"].strip() == "x":           # "x = 3" / "x = 3 ou x = -1": proposed solutions
                vals = [parse_math(v) for v in re.findall(r"(?:^|\s)x\s*=\s*(.+?)(?=\s+(?:ou|or)\s+x\s*=|\s*$)", s["raw"])]
                vals = [v for v in vals if v is not None]
                if not vals:
                    continue
                outside = [v for v in vals if dom is not None and not dom(v)]
                if outside and all(any(sp.simplify(v - t) == 0 for t in solutions(eq, None)) for v in outside):
                    res["first_error"] = {"step": i, "raw": s["raw"], "type": "domain"}
                    res["all_correct"] = False
                    return res
                wrong = [v for v in vals if not any(sp.simplify(v - t) == 0 for t in true_sol)]
                if wrong:
                    neg = [v for v in wrong if any(sp.simplify(v + t) == 0 for t in true_sol)]
                    res["first_error"] = {"step": i, "raw": s["raw"], "type": "sign" if neg else "arithmetic"}
                    res["all_correct"] = False
                    return res
        res["all_correct"] = True
        return res
    if kind == "value":
        ref = parse_math(task["expr"])
        for i, s in enumerate(steps, 1):
            vals = [parse_math(r) for r in s["rhs"]]
            for j, v in enumerate(vals):
                if v is None or v.free_symbols:
                    continue
                if abs(complex(sp.N(v)) - complex(sp.N(ref))) > 1e-9 * max(1, abs(complex(sp.N(ref)))):
                    typ = "sign" if abs(complex(sp.N(v)) + complex(sp.N(ref))) < 1e-9 else "arithmetic"
                    if j > 0 and vals[j - 1] is not None and not vals[j - 1].free_symbols and \
                            abs(complex(sp.N(vals[j - 1])) - complex(sp.N(ref))) < 1e-9:
                        typ = "arithmetic"
                    elif j == 0 and len(vals) > 1:
                        continue                              # an intermediate expression, the value comes later
                    res["first_error"] = {"step": i, "raw": s["raw"], "type": typ}
                    res["all_correct"] = False
                    return res
        res["all_correct"] = True
        return res
    return res


def parse_domain(spec):
    if not spec:
        return None
    m = re.match(r"\s*x\s*(>=|>|<=|<)\s*(.+)$", spec)
    if not m:
        return None
    b = parse_math(m.group(2))
    op = m.group(1)
    return lambda v: bool({">": v > b, ">=": v >= b, "<": v < b, "<=": v <= b}[op])


def solutions(eq, dom):
    s = sp.solveset(eq, X, sp.S.Reals)
    vals = list(s) if isinstance(s, sp.FiniteSet) else []
    return [v for v in vals if dom is None or dom(v)]


# ------------------------------------------------------------------------------------------------ hints
_HINTS = {
    "fr": {
        "sign": "Regarde le signe à l'étape {step} : vérifie terme par terme le signe de chaque dérivée ou de chaque opération.",
        "missing_rule": "À l'étape {step}, l'expression est un produit, un quotient ou une composée : quelle règle de "
                        "dérivation correspond à cette forme ?",
        "wrong_formula": "À l'étape {step}, relis la formule de dérivée que tu as utilisée pour la fonction usuelle "
                         "(puissance, exponentielle, logarithme) : est-ce bien celle du cours ?",
        "arithmetic": "La méthode de l'étape {step} est bonne ; refais le calcul numérique (coefficients, constantes).",
        "domain": "À l'étape {step}, une des solutions trouvées n'est pas dans l'ensemble de définition : lequel est-il ?",
        "unknown": "Reprends l'étape {step} : qu'as-tu appliqué pour passer à cette ligne ?",
    },
    "en": {
        "sign": "Look at the sign in step {step}: check the sign of each derivative or operation, term by term.",
        "missing_rule": "In step {step} the expression is a product, a quotient or a composition: which differentiation "
                        "rule matches that form?",
        "wrong_formula": "In step {step}, re-read the derivative formula you used for the standard function (power, "
                         "exponential, logarithm): is it the one from the course?",
        "arithmetic": "The method in step {step} is right; redo the arithmetic (coefficients, constants).",
        "domain": "In step {step}, one of the solutions is outside the domain of definition: which one?",
        "unknown": "Go back to step {step}: what did you apply to get this line?",
    },
}


def hint(diag: Dict, lang: str = "fr") -> Optional[str]:
    e = (diag or {}).get("first_error")
    if not e:
        return None
    return _HINTS["en" if lang == "en" else "fr"][e["type"]].format(step=e["step"])
