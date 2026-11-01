# -*- coding: utf-8 -*-
r"""
sympy_engine.py  —  The "strong" symbolic verification engine of MathTutorAI.

This module is deliberately self-contained (only needs sympy + numpy) so it can be
unit-tested without a GPU / LLM. It provides:

  * Robust LaTeX / French-math -> SymPy parsing (\frac, \sqrt, ^, e^{}, \pi, |x|, ...)
  * A symbolic-then-numeric equality test (never trusts a single method)
  * ~20 verification "check" types covering the whole Tunisian Bac program:
        equivalence, simplify, numeric, value_of,
        equation_solution, solve_equation, roots,
        derivative, integral, limit,
        factor, expand,
        system_linear,
        matrix_det, matrix_inverse, matrix_product, matrix_equal,
        complex_value, complex_modulus, complex_argument, complex_conjugate,
        sequence_value, set_equality
  * Best-effort timeouts so a pathological expression can't hang the app.

The generator LLM is prompted to emit `checks` in *SymPy syntax* (not LaTeX), which
is what makes automated verification reliable. This file is what turns "the model
said so" into "SymPy proved it".
"""
from __future__ import annotations

import re
import math
import random
import warnings
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FTimeout

warnings.filterwarnings("ignore", message=".*ErrorListener module is not installed.*")
warnings.filterwarnings("ignore", category=SyntaxWarning)

import sympy as sp
from sympy import (
    Symbol, simplify, together, diff, integrate, limit, Matrix, I,
    pi, E, oo, Rational, Abs, conjugate, re as sp_re, im as sp_im, arg as sp_arg, sqrt, exp,
    log, sin, cos, tan, Integer, S,
)
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations,
    implicit_multiplication_application, convert_xor,
)

# LaTeX parsing is optional (needs antlr4). We try it, but always fall back.
try:
    from sympy.parsing.latex import parse_latex as _sympy_parse_latex
    _HAS_LATEX = True
except Exception:  # pragma: no cover
    _sympy_parse_latex = None
    _HAS_LATEX = False


_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application, convert_xor,
)

# Names the parser is allowed to recognise as functions / constants.
_LOCALS = {
    "exp": exp, "ln": log, "log": log, "sqrt": sqrt,
    "sin": sin, "cos": cos, "tan": tan,
    "cot": sp.cot, "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "atan2": sp.atan2,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "Abs": Abs, "abs": Abs, "floor": sp.floor, "ceiling": sp.ceiling,
    "factorial": sp.factorial, "binomial": sp.binomial,
    "conjugate": conjugate, "re": sp_re, "im": sp_im, "arg": sp_arg,
    "Rational": Rational, "Matrix": Matrix,
    "pi": pi, "E": E, "oo": oo, "I": I, "Integer": Integer,
    "GCD": sp.gcd, "gcd": sp.gcd, "lcm": sp.lcm,
}

_SAFE_SYMBOL_RE = re.compile(r"^[A-Za-z_]\w*$")


class VResult(dict):
    """A tiny dict subclass so results are both attribute- and key-accessible."""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:  # pragma: no cover
            raise AttributeError(k) from e


# --------------------------------------------------------------------------- #
#  LaTeX / French  ->  SymPy-parseable string                                 #
# --------------------------------------------------------------------------- #
def clean_latex(s: str) -> str:
    """Convert a LaTeX / loose-math string into something parse_expr can read.

    This is intentionally forgiving. It is *not* a full LaTeX parser; it handles
    the constructs that actually appear in Tunisian Bac exercises.
    """
    if s is None:
        return ""
    s = str(s).strip()

    # repair JSON-escape corruption of LaTeX commands (\frac -> \x0c rac / "\rac").
    # \f (form-feed) and \b (backspace) are valid JSON escapes, so a single-backslash
    # \frac / \binom emitted by an LLM can arrive with its leading letter eaten.
    s = s.replace("\x0c", "\\f").replace("\x08", "\\b")
    s = re.sub(r"\\rac\b", r"\\frac", s)
    s = re.sub(r"\\inom\b", r"\\binom", s)

    # strip math delimiters
    for d in [r"\(", r"\)", r"\[", r"\]", "$$", "$"]:
        s = s.replace(d, " ")
    s = s.replace(r"\displaystyle", " ").replace(r"\left", " ").replace(r"\right", " ")
    s = s.replace(r"\!", "").replace(r"\,", " ").replace(r"\;", " ").replace(r"\:", " ")
    s = s.replace(r"\quad", " ").replace(r"\qquad", " ")

    # blackboard / text -> drop (can't be an expression)
    s = re.sub(r"\\mathbb\{[^}]*\}", " ", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\text\{[^}]*\}", " ", s)
    s = re.sub(r"\\operatorname\{([^}]*)\}", r"\1", s)

    # operators
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    s = s.replace(r"\pm", "+").replace(r"\ast", "*")

    # greek / constants / infinity
    greek = ["alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "theta",
             "vartheta", "lambda", "mu", "nu", "xi", "rho", "sigma", "tau", "phi",
             "varphi", "chi", "psi", "omega", "Omega", "Delta", "Gamma", "Lambda",
             "Sigma", "Phi", "Theta"]
    for g in greek:
        s = s.replace("\\" + g, g)
    s = s.replace(r"\pi", "pi").replace(r"\infty", "oo")

    # functions
    s = s.replace(r"\ln", "log").replace(r"\log", "log").replace(r"\exp", "exp")
    for fn in ["sin", "cos", "tan", "cot", "sec", "csc",
               "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
               "sqrt", "gcd", "lcm", "min", "max"]:
        s = s.replace("\\" + fn, fn)

    # \frac{a}{b}, \dfrac, \tfrac  (iterate to catch nesting)
    frac_re = re.compile(r"\\[dt]?frac\s*\{")
    for _ in range(12):
        m = frac_re.search(s)
        if not m:
            break
        s = _replace_frac(s, m.start())

    # \sqrt[n]{a} and \sqrt{a}
    s = re.sub(r"\\sqrt\s*\[\s*([^\]]+?)\s*\]\s*\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
    for _ in range(8):
        new = re.sub(r"sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s)
        if new == s:
            break
        s = new

    # exponents:  ^{...} -> **(...) ;  ^x -> **x
    for _ in range(8):
        new = re.sub(r"\^\s*\{([^{}]*)\}", r"**(\1)", s)
        if new == s:
            break
        s = new
    s = re.sub(r"\^\s*([A-Za-z0-9\.]+)", r"**\1", s)

    # e^{...} handled by ^ above becomes e**(...); map bare e -> E later.
    # subscripts z_{1} -> z1 ,  z_1 -> z1  (make valid symbol names)
    for _ in range(8):
        new = re.sub(r"([A-Za-z])_\{([A-Za-z0-9]+)\}", r"\1\2", s)
        if new == s:
            break
        s = new
    s = re.sub(r"([A-Za-z])_([A-Za-z0-9])", r"\1\2", s)

    # absolute value  \left| .. \right|  and simple |..|
    s = re.sub(r"\|([^|]+)\|", r"Abs(\1)", s)

    # \overline{z} -> conjugate(z)
    s = re.sub(r"\\overline\s*\{([^{}]*)\}", r"conjugate(\1)", s)
    s = re.sub(r"\\bar\s*\{([^{}]*)\}", r"conjugate(\1)", s)

    # French decimal 3,14 -> 3.14  (only between two digits)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)

    # bare Euler number e -> E  (word-boundary, not part of a name/exp)
    s = re.sub(r"(?<![A-Za-z0-9_])e(?![A-Za-z0-9_])", "E", s)

    # tidy remaining backslashes / braces
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"\\[A-Za-z]+", " ", s)   # drop unknown latex commands
    s = s.replace("\\", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _replace_frac(s: str, start: int) -> str:
    """Replace one \\frac{A}{B} occurrence starting at `start` with ((A)/(B))."""
    i = s.index("{", start)
    a, j = _match_brace(s, i)
    # skip whitespace, expect second {
    k = j
    while k < len(s) and s[k] == " ":
        k += 1
    if k >= len(s) or s[k] != "{":
        # malformed; just drop the command token
        return s[:start] + " " + s[j:]
    b, m = _match_brace(s, k)
    return s[:start] + "((" + a + ")/(" + b + "))" + s[m:]


def _match_brace(s: str, i: int):
    """Given s[i]=='{', return (inner_content, index_after_closing_brace)."""
    assert s[i] == "{"
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)   # unbalanced -> take the rest


# --------------------------------------------------------------------------- #
#  Core verifier                                                              #
# --------------------------------------------------------------------------- #
class SymPyVerifier:
    """Strong symbolic verifier. Every public method returns a VResult dict."""

    def __init__(self, timeout: float = 6.0, numeric_samples: int = 14,
                 numeric_tol: float = 1e-6, seed: int = 12345):
        self.timeout = timeout
        self.numeric_samples = numeric_samples
        self.tol = numeric_tol
        self._rng = random.Random(seed)

    # ---- timeout helper (best effort) ------------------------------------ #
    def _run(self, fn, *a, **k):
        ex = ThreadPoolExecutor(max_workers=1)
        try:
            fut = ex.submit(fn, *a, **k)
            return fut.result(timeout=self.timeout)
        except _FTimeout:
            raise TimeoutError("sympy op timed out")
        finally:
            ex.shutdown(wait=False)

    # ---- parsing --------------------------------------------------------- #
    def parse(self, s, complex_mode: bool = False):
        """Parse a math string to a sympy expression. Tries LaTeX then cleaned."""
        if isinstance(s, (sp.Basic, int, float)):
            return sp.sympify(s)
        raw = str(s).strip()
        if raw == "":
            raise ValueError("empty expression")

        candidates = []
        cleaned = clean_latex(raw)
        latexish = any(ch in raw for ch in ["\\", "{", "}"]) or raw.count("^") > 0
        # For LaTeX-looking input, try the cleaned form first (raw would fail noisily).
        if latexish and cleaned and cleaned != raw:
            candidates = [cleaned, raw]
        else:
            candidates = [raw]
            if cleaned and cleaned != raw:
                candidates.append(cleaned)

        loc = dict(_LOCALS)
        if complex_mode:
            loc["i"] = I  # French complex 'i'
            loc["j"] = I

        last_err = None
        # try LaTeX engine first only if it clearly looks like latex
        if _HAS_LATEX and ("\\" in raw or "^" in raw or "_" in raw):
            try:
                e = self._run(_sympy_parse_latex, raw)
                if complex_mode:
                    e = e.subs(Symbol("i"), I)
                return sp.sympify(e)
            except Exception as err:
                last_err = err

        for cand in candidates:
            try:
                e = parse_expr(cand, transformations=_TRANSFORMS,
                               local_dict=loc, evaluate=True)
                return e
            except Exception as err:
                last_err = err
        raise ValueError(f"could not parse {raw!r}: {last_err}")

    def parse_equation(self, s, complex_mode=False):
        """Return (lhs, rhs) from 'lhs = rhs' or (expr, 0)."""
        txt = str(s)
        # strip latex delimiters that may hold '='
        if "=" in txt and "==" not in txt and "<=" not in txt and ">=" not in txt:
            parts = txt.split("=")
            if len(parts) == 2:
                return (self.parse(parts[0], complex_mode),
                        self.parse(parts[1], complex_mode))
        return (self.parse(txt, complex_mode), S.Zero)

    def _free(self, *exprs):
        syms = set()
        for e in exprs:
            for sy in e.free_symbols:
                if sy not in (pi, E, I, oo):
                    syms.add(sy)
        return sorted(syms, key=lambda x: x.name)

    # ---- the fundamental equality test ----------------------------------- #
    def equal(self, a, b, complex_mode=False):
        """True iff a == b, using symbolic simplification then numeric sampling."""
        A = a if isinstance(a, sp.Basic) else self.parse(a, complex_mode)
        B = b if isinstance(b, sp.Basic) else self.parse(b, complex_mode)

        # quick structural check
        if A == B:
            return True
        # clearly different at several valid points -> no symbolic op can prove equality; skipping them avoids
        # runaway SymPy threads (a timed-out thread cannot be killed and starves the process)
        try:
            if self._run(lambda: self._clearly_different(A, B)):
                return False
        except Exception:
            pass
        diffexpr = A - B
        # symbolic
        try:
            z = self._run(lambda: simplify(together(diffexpr)))
            if z == 0:
                return True
            if z.is_number and z.is_zero is True:
                return True
        except Exception:
            pass
        try:
            z2 = self._run(lambda: sp.expand_complex(sp.expand(diffexpr)))
            if z2 == 0:
                return True
        except Exception:
            pass
        # trigonometric identities (e.g. sin^2+cos^2-1): plain simplify() can
        # leave these un-reduced on some SymPy versions, so try several strong
        # trig reducers explicitly (trigsimp, Fu, expand_trig, exp-rewrite).
        def _try(fn):
            try:
                r = self._run(fn)
                return r == 0 or (getattr(r, "is_zero", None) is True)
            except Exception:
                return False
        if any(_try(fn) for fn in (
                lambda: sp.trigsimp(diffexpr),
                lambda: sp.trigsimp(diffexpr, method="fu"),
                lambda: sp.simplify(sp.expand_trig(diffexpr)),
                lambda: sp.simplify(diffexpr.rewrite(sp.exp)),
                lambda: sp.simplify(sp.trigsimp(sp.expand(diffexpr))))):
            return True
        # numeric fallback
        try:
            return self._numeric_equal(A, B, complex_mode=complex_mode)
        except Exception:
            return False

    def _clearly_different(self, A, B):
        """True only if A - B is non-zero at every valid probe point (>= 4 points, or 1 for pure numbers).
        Own RNG so the sample points of ``_numeric_equal`` are unchanged."""
        syms = self._free(A, B)
        rng = random.Random(97)
        valid = differ = 0
        for _ in range(12 if syms else 1):
            subs = {sy: rng.uniform(0.3, 2.3) for sy in syms}
            try:
                va = complex(A.subs(subs).evalf())
                vb = complex(B.subs(subs).evalf())
            except Exception:
                continue
            if _isbad(va) or _isbad(vb):
                continue
            valid += 1
            differ += abs(va - vb) > self.tol * max(1.0, abs(va), abs(vb)) + 1e-9
            if valid >= 4:
                break
        return valid >= (4 if syms else 1) and differ == valid

    def _numeric_equal(self, A, B, complex_mode=False):
        syms = self._free(A, B)
        # pure numbers
        if not syms:
            try:
                va = complex(A.evalf())
                vb = complex(B.evalf())
            except Exception:
                return False
            if _isbad(va) or _isbad(vb):
                return False
            denom = max(1.0, abs(va), abs(vb))
            return abs(va - vb) <= self.tol * denom + 1e-9

        ok = 0
        tried = 0
        for _ in range(self.numeric_samples * 3):
            if ok >= self.numeric_samples:
                break
            subs = {}
            for sy in syms:
                val = self._rng.uniform(-2.5, 2.5)
                if complex_mode and self._rng.random() < 0.4:
                    val = complex(val, self._rng.uniform(-2.0, 2.0))
                subs[sy] = val
            tried += 1
            try:
                va = complex(A.subs(subs).evalf())
                vb = complex(B.subs(subs).evalf())
            except Exception:
                continue
            if _isbad(va) or _isbad(vb):
                continue
            denom = max(1.0, abs(va), abs(vb))
            if abs(va - vb) > self.tol * denom + 1e-9:
                return False
            ok += 1
        return ok >= max(3, self.numeric_samples // 2)

    # ================================================================== #
    #  Individual check implementations                                   #
    #  Each returns VResult(ok=bool, detail=str, ...)                      #
    # ================================================================== #
    def check(self, spec: dict) -> VResult:
        """Dispatch a single check spec {type, ...} to its handler."""
        if not isinstance(spec, dict):
            return VResult(ok=False, type="?", detail="check spec is not an object")
        ctype = str(spec.get("type", "")).strip().lower()
        cm = bool(spec.get("complex", False)) or ctype.startswith("complex")
        handler = _DISPATCH.get(ctype)
        if handler is None:
            return VResult(ok=False, type=ctype or "?", skipped=True,
                           detail=f"unknown check type '{ctype}'")
        try:
            r = handler(self, spec, cm)
            r.setdefault("type", ctype)
            return r
        except TimeoutError:
            return VResult(ok=False, type=ctype, detail="timeout", error=True)
        except Exception as e:
            return VResult(ok=False, type=ctype, detail=f"error: {e}", error=True)

    def verify_checks(self, checks):
        """Run a list of checks. Returns aggregate VResult with per-check results."""
        results = []
        for c in (checks or []):
            results.append(self.check(c))
        real = [r for r in results if not r.get("skipped")]
        passed = [r for r in real if r.get("ok")]
        failed = [r for r in real if not r.get("ok")]
        if not real:
            status = "UNVERIFIED"
        elif not failed:
            status = "VERIFIED"
        else:
            status = "FAILED"
        return VResult(status=status, n_total=len(results), n_checked=len(real),
                       n_passed=len(passed), n_failed=len(failed),
                       all_ok=(len(real) > 0 and len(failed) == 0),
                       results=results)

    # --- helpers used by handlers ---------------------------------------- #
    def _sym(self, spec, default="x"):
        v = spec.get("variable") or spec.get("var") or default
        v = str(v).strip()
        if not _SAFE_SYMBOL_RE.match(v):
            v = default
        return Symbol(v)

    def _as_list(self, v):
        if v is None:
            return []
        if isinstance(v, (list, tuple)):
            return list(v)
        # a string like "{0, 1, 77, 133}" or "0,1,77,133" or "1;2"
        t = str(v).strip().strip("{}[]() ")
        if t == "":
            return []
        parts = re.split(r"[;,]", t)
        return [p.strip() for p in parts if p.strip() != ""]


# --------------------------------------------------------------------------- #
#  Handlers (module-level functions bound via _DISPATCH)                      #
# --------------------------------------------------------------------------- #
def _isbad(x) -> bool:
    try:
        if isinstance(x, complex):
            return (math.isnan(x.real) or math.isnan(x.imag)
                    or math.isinf(x.real) or math.isinf(x.imag))
        return math.isnan(x) or math.isinf(x)
    except Exception:
        return True


def _h_equivalence(v: SymPyVerifier, spec, cm):
    a = spec.get("lhs", spec.get("a", spec.get("expr", spec.get("expression"))))
    b = spec.get("rhs", spec.get("b", spec.get("claimed", spec.get("equals"))))
    ok = v.equal(a, b, cm)
    return VResult(ok=ok, detail=f"{a}  ?=  {b}")


def _h_simplify(v, spec, cm):
    a = spec.get("expr", spec.get("expression", spec.get("lhs")))
    b = spec.get("claimed", spec.get("rhs", spec.get("equals")))
    ok = v.equal(a, b, cm)
    return VResult(ok=ok, detail=f"simplify({a}) ?= {b}")


def _h_numeric(v, spec, cm):
    a = spec.get("expr", spec.get("expression", spec.get("lhs")))
    claimed = spec.get("claimed", spec.get("value", spec.get("equals")))
    # Tight default tolerance: a legitimately rounded decimal (e.g. 1.41421356
    # for sqrt(2), gap ~2e-9) must pass, but a too-coarse one (3.14159 for pi,
    # gap ~3e-6) must fail. 1e-7 (relative) sits cleanly between the two.
    tol = float(spec.get("tol", spec.get("tolerance", 1e-7)))
    A = v.parse(a, cm)
    C = v.parse(claimed, cm)
    try:
        d = sp.simplify(A - C)
        # exact match (rationals, integer powers, identical radicals) -> pass
        if d == 0 or (getattr(d, "is_zero", None) is True):
            return VResult(ok=True, detail=f"{a} = {claimed} (exact)", value=str(claimed))
        # provably different numbers -> accept only within the TIGHT tolerance
        # (this both allows rounded decimals and rejects too-coarse ones).
        if getattr(d, "is_number", False) and d.is_zero is False:
            va = complex(A.evalf()); vc = complex(C.evalf())
            ok = (not _isbad(va) and not _isbad(vc)
                  and abs(va - vc) <= tol * max(1.0, abs(vc)))
            return VResult(ok=ok, detail=f"{a} = {va:.9g} ?= {claimed}", value=str(va))
    except Exception:
        pass
    # symbols present / couldn't reduce -> numeric compare with the tight tolerance
    va = complex(A.evalf()); vc = complex(C.evalf())
    ok = (not _isbad(va) and not _isbad(vc)
          and abs(va - vc) <= tol * max(1.0, abs(vc)) + 1e-12)
    return VResult(ok=ok, detail=f"{a} = {va:.9g} ?= {claimed}", value=str(va))


_h_value_of = _h_numeric


def _h_equation_solution(v, spec, cm):
    """Check that each claimed solution satisfies the equation."""
    eq = spec.get("equation", spec.get("expr", spec.get("lhs")))
    lhs, rhs = v.parse_equation(eq, cm)
    F = lhs - rhs
    sym = v._sym(spec)
    claimed = v._as_list(spec.get("claimed_solutions",
                                  spec.get("solutions", spec.get("claimed"))))
    if not claimed:
        return VResult(ok=False, detail="no claimed solutions given")
    details = []
    all_ok = True
    for c in claimed:
        cv = v.parse(c, cm)
        val = F.subs(sym, cv)
        ok = v.equal(val, 0, cm)
        details.append(f"{sym}={c} -> {'ok' if ok else 'NO'}")
        all_ok = all_ok and ok
    return VResult(ok=all_ok, detail="; ".join(details))


def _h_solve_equation(v, spec, cm):
    """Solve the equation and compare the solution SET to the claimed set."""
    eq = spec.get("equation", spec.get("expr", spec.get("lhs")))
    lhs, rhs = v.parse_equation(eq, cm)
    sym = v._sym(spec)
    claimed = [v.parse(c, cm) for c in
               v._as_list(spec.get("claimed_solutions",
                                   spec.get("solutions", spec.get("claimed"))))]
    sols = v._run(lambda: sp.solve(sp.Eq(lhs, rhs), sym, dict=False))
    sols = list(sols) if isinstance(sols, (list, tuple)) else [sols]
    ok = _sets_equal(v, sols, claimed, cm)
    return VResult(ok=ok, detail=f"solved={sols} claimed={claimed}")


def _h_roots(v, spec, cm):
    poly = spec.get("polynomial", spec.get("expr", spec.get("expression")))
    lhs, rhs = v.parse_equation(poly, cm)
    F = lhs - rhs
    sym = v._sym(spec)
    claimed = [v.parse(c, cm) for c in
               v._as_list(spec.get("claimed_roots",
                                   spec.get("roots", spec.get("claimed"))))]
    # membership: each claimed root nullifies F
    memb = all(v.equal(F.subs(sym, c), 0, cm) for c in claimed) if claimed else False
    # completeness (best effort)
    try:
        real_roots = v._run(lambda: sp.solve(sp.Eq(F, 0), sym))
        complete = _sets_equal(v, real_roots, claimed, cm)
    except Exception:
        complete = None
    ok = memb and (complete is not False)
    return VResult(ok=ok, membership=memb, complete=complete,
                   detail=f"claimed roots {claimed} membership={memb} complete={complete}")


def _h_derivative(v, spec, cm):
    f = spec.get("function", spec.get("expr", spec.get("f")))
    claimed = spec.get("claimed", spec.get("derivative", spec.get("equals")))
    sym = v._sym(spec)
    order = int(spec.get("order", 1))
    F = v.parse(f, cm)
    D = v._run(lambda: diff(F, sym, order))
    ok = v.equal(D, claimed, cm)
    return VResult(ok=ok, detail=f"d^{order}/d{sym}^{order}({f}) = {D} ?= {claimed}")


def _h_integral(v, spec, cm):
    f = spec.get("function", spec.get("expr", spec.get("f")))
    claimed = spec.get("claimed", spec.get("antiderivative", spec.get("equals")))
    sym = v._sym(spec)
    F = v.parse(f, cm)
    a = spec.get("lower", spec.get("a"))
    b = spec.get("upper", spec.get("b"))
    if a is not None and b is not None:  # definite
        A = v.parse(a, cm); B = v.parse(b, cm)
        val = v._run(lambda: integrate(F, (sym, A, B)))
        ok = v.equal(val, claimed, cm)
        return VResult(ok=ok, detail=f"∫_{a}^{b} {f} d{sym} = {val} ?= {claimed}")
    # indefinite: verify by differentiating the claimed antiderivative
    C = v.parse(claimed, cm)
    ok = v.equal(v._run(lambda: diff(C, sym)), F, cm)
    return VResult(ok=ok, detail=f"d/d{sym}({claimed}) ?= {f}")


def _h_limit(v, spec, cm):
    f = spec.get("function", spec.get("expr", spec.get("f")))
    point = spec.get("point", spec.get("to", spec.get("at", 0)))
    claimed = spec.get("claimed", spec.get("value", spec.get("equals")))
    sym = v._sym(spec)
    F = v.parse(f, cm)
    P = oo if str(point).strip() in ("oo", "+oo", "inf", "+inf", "infty") else \
        (-oo if str(point).strip() in ("-oo", "-inf", "-infty") else v.parse(point, cm))
    direction = spec.get("dir", "+")
    if P in (oo, -oo):
        L = v._run(lambda: limit(F, sym, P))
    else:
        L = v._run(lambda: limit(F, sym, P, direction if direction in ("+", "-") else "+"))
    ok = v.equal(L, claimed, cm)
    return VResult(ok=ok, detail=f"lim_{sym}->{point} {f} = {L} ?= {claimed}")


def _h_factor(v, spec, cm):
    orig = spec.get("expr", spec.get("expression", spec.get("original")))
    claimed = spec.get("claimed", spec.get("factored", spec.get("equals")))
    ok = v.equal(orig, claimed, cm)
    return VResult(ok=ok, detail=f"{orig} ?= {claimed} (factored)")


_h_expand = _h_factor


def _h_system_linear(v, spec, cm):
    eqs = spec.get("equations", spec.get("system", []))
    if isinstance(eqs, str):
        eqs = [eqs]
    sol = spec.get("solution", spec.get("claimed", {}))
    subs = {}
    if isinstance(sol, dict):
        for k, val in sol.items():
            subs[Symbol(str(k))] = v.parse(val, cm)
    else:  # list aligned with variables
        vars_ = v._as_list(spec.get("variables", []))
        vals = v._as_list(sol)
        for k, val in zip(vars_, vals):
            subs[Symbol(k)] = v.parse(val, cm)
    all_ok, details = True, []
    for e in eqs:
        lhs, rhs = v.parse_equation(e, cm)
        ok = v.equal((lhs - rhs).subs(subs), 0, cm)
        details.append(f"{e}: {'ok' if ok else 'NO'}")
        all_ok = all_ok and ok
    return VResult(ok=all_ok, detail="; ".join(details))


def _parse_matrix(v, val, cm):
    if isinstance(val, Matrix):
        return val
    if isinstance(val, (list, tuple)):
        return Matrix([[v.parse(x, cm) for x in row] for row in val])
    # string: try direct sympy Matrix(...) then a bracketed literal
    txt = str(val).strip()
    try:
        return v.parse(txt, cm)  # handles "Matrix([[1,2],[3,4]])"
    except Exception:
        rows = re.findall(r"\[([^\[\]]+)\]", txt)
        if rows:
            return Matrix([[v.parse(x, cm) for x in re.split(r"[;,]", r) if x.strip()]
                           for r in rows])
        raise ValueError(f"cannot parse matrix {val!r}")


def _h_matrix_det(v, spec, cm):
    M = _parse_matrix(v, spec.get("matrix", spec.get("A")), cm)
    claimed = spec.get("claimed", spec.get("det", spec.get("equals")))
    d = v._run(lambda: M.det())
    ok = v.equal(d, claimed, cm)
    return VResult(ok=ok, detail=f"det = {d} ?= {claimed}")


def _h_matrix_inverse(v, spec, cm):
    M = _parse_matrix(v, spec.get("matrix", spec.get("A")), cm)
    C = _parse_matrix(v, spec.get("claimed", spec.get("inverse")), cm)
    prod = v._run(lambda: sp.simplify(M * C))
    ok = (prod == sp.eye(M.shape[0]))
    if not ok:  # numeric fallback element-wise
        ok = all(v.equal(prod[i, j], (1 if i == j else 0), cm)
                 for i in range(M.shape[0]) for j in range(M.shape[1]))
    return VResult(ok=ok, detail=f"M * claimed ?= I  -> {ok}")


def _h_matrix_product(v, spec, cm):
    A = _parse_matrix(v, spec.get("A", spec.get("a")), cm)
    B = _parse_matrix(v, spec.get("B", spec.get("b")), cm)
    C = _parse_matrix(v, spec.get("claimed", spec.get("product", spec.get("equals"))), cm)
    P = v._run(lambda: A * B)
    ok = (sp.simplify(P - C) == sp.zeros(*P.shape))
    return VResult(ok=ok, detail=f"A*B ?= claimed -> {ok}")


def _h_matrix_equal(v, spec, cm):
    A = _parse_matrix(v, spec.get("A", spec.get("matrix", spec.get("lhs"))), cm)
    B = _parse_matrix(v, spec.get("claimed", spec.get("B", spec.get("rhs"))), cm)
    ok = (sp.simplify(A - B) == sp.zeros(*A.shape))
    return VResult(ok=ok, detail=f"A ?= B -> {ok}")


def _z(v, spec, cm):
    return v.parse(spec.get("z", spec.get("expr", spec.get("expression"))), complex_mode=True)


def _h_complex_value(v, spec, cm):
    Z = _z(v, spec, True)
    claimed = v.parse(spec.get("claimed", spec.get("equals")), complex_mode=True)
    ok = v.equal(Z, claimed, complex_mode=True)
    return VResult(ok=ok, detail=f"{Z} ?= {claimed}")


def _h_complex_modulus(v, spec, cm):
    Z = _z(v, spec, True)
    claimed = spec.get("claimed", spec.get("modulus", spec.get("equals")))
    m = v._run(lambda: sp.Abs(Z))
    ok = v.equal(m, claimed, complex_mode=True)
    return VResult(ok=ok, detail=f"|z| = {sp.simplify(m)} ?= {claimed}")


def _h_complex_argument(v, spec, cm):
    Z = _z(v, spec, True)
    claimed = v.parse(spec.get("claimed", spec.get("argument", spec.get("equals"))),
                      complex_mode=True)
    a = v._run(lambda: sp.arg(Z))
    # equal modulo 2*pi
    diffa = sp.simplify(a - claimed)
    ok = v.equal(diffa, 0, complex_mode=True)
    if not ok:
        try:
            ratio = complex((diffa / (2 * pi)).evalf())
            ok = abs(ratio.imag) < 1e-6 and abs(ratio.real - round(ratio.real)) < 1e-6
        except Exception:
            ok = False
    return VResult(ok=ok, detail=f"arg(z) = {sp.simplify(a)} ?= {claimed} (mod 2π)")


def _h_complex_conjugate(v, spec, cm):
    Z = _z(v, spec, True)
    claimed = v.parse(spec.get("claimed", spec.get("conjugate", spec.get("equals"))),
                      complex_mode=True)
    c = v._run(lambda: sp.conjugate(Z))
    ok = v.equal(c, claimed, complex_mode=True)
    return VResult(ok=ok, detail=f"conj(z) = {sp.simplify(c)} ?= {claimed}")


def _h_sequence_value(v, spec, cm):
    """Closed-form u(n): check u(n0) == claimed."""
    expr = spec.get("formula", spec.get("expr", spec.get("u")))
    sym = v._sym(spec, default="n")
    n0 = spec.get("n", spec.get("index"))
    claimed = spec.get("claimed", spec.get("value", spec.get("equals")))
    U = v.parse(expr, cm)
    val = U.subs(sym, v.parse(n0, cm))
    ok = v.equal(val, claimed, cm)
    return VResult(ok=ok, detail=f"u({n0}) = {sp.simplify(val)} ?= {claimed}")


def _h_set_equality(v, spec, cm):
    modulo = spec.get("modulo", spec.get("mod"))
    A = [v.parse(x, cm) for x in v._as_list(spec.get("a", spec.get("set_a", spec.get("lhs"))))]
    B = [v.parse(x, cm) for x in v._as_list(spec.get("b", spec.get("set_b",
                                             spec.get("claimed", spec.get("rhs")))))]
    if modulo is not None:
        m = v.parse(modulo, cm)
        A = [sp.Mod(x, m) for x in A]
        B = [sp.Mod(x, m) for x in B]
    ok = _sets_equal(v, A, B, cm)
    return VResult(ok=ok, detail=f"{A} ?= {B}" + (f" (mod {modulo})" if modulo else ""))


def _sets_equal(v: SymPyVerifier, A, B, cm):
    A = list(A); B = list(B)
    if len(A) != len(B):
        # allow set-wise (dedupe) comparison
        def dedupe(lst):
            out = []
            for x in lst:
                if not any(v.equal(x, y, cm) for y in out):
                    out.append(x)
            return out
        A, B = dedupe(A), dedupe(B)
        if len(A) != len(B):
            return False
    usedB = [False] * len(B)
    for x in A:
        found = False
        for j, y in enumerate(B):
            if not usedB[j] and v.equal(x, y, cm):
                usedB[j] = True
                found = True
                break
        if not found:
            return False
    return all(usedB)


# --------------------------------------------------------------------------- #
#  Probability and statistics handlers: binomial, normal law, discrete expectation and variance,
#  coefficient of variation.
# --------------------------------------------------------------------------- #
def _num(v: SymPyVerifier, x, cm=False, default=None):
    """Parse `x` to a python float (accepts SymPy syntax, fractions, %, commas)."""
    if x is None:
        return default
    s = str(x).strip().replace("%", "").replace(",", ".")
    try:
        val = complex(v.parse(s, cm).evalf())
        f = val.real if abs(val.imag) < 1e-12 else float("nan")
        return None if _isbad(f) else f
    except Exception:
        try:
            return float(s)
        except Exception:
            return default


def _close(a, b, tol=2e-3):
    """Absolute-or-relative closeness, tolerant of 3–4 dp rounding in answers."""
    if a is None or b is None:
        return False
    return abs(a - b) <= max(tol, 1e-3 * abs(b))


def _phi(z):
    """Standard-normal CDF via erf."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _claimed_prob(v, spec, cm):
    """A probability the model claims can be given as a plain number OR '15,87%'."""
    raw = spec.get("claimed", spec.get("value", spec.get("probability")))
    f = _num(v, raw, cm)
    if f is None:
        return None
    # tolerate answers written as a percentage (e.g. 15.87 meaning 0.1587)
    if f > 1.0 and "%" in str(raw):
        f = f / 100.0
    return f


def _h_binomial_mean(v, spec, cm):
    n = _num(v, spec.get("n")); p = _num(v, spec.get("p"))
    claimed = _num(v, spec.get("claimed", spec.get("mean", spec.get("value"))), cm)
    if None in (n, p, claimed):
        return VResult(ok=False, detail="binomial_mean: missing n/p/claimed")
    true = n * p
    return VResult(ok=_close(claimed, true), detail=f"E(X)=n*p={true:.6g} ?= {claimed:.6g}",
                   value=str(true))


def _h_binomial_variance(v, spec, cm):
    n = _num(v, spec.get("n")); p = _num(v, spec.get("p"))
    claimed = _num(v, spec.get("claimed", spec.get("variance", spec.get("value"))), cm)
    if None in (n, p, claimed):
        return VResult(ok=False, detail="binomial_variance: missing n/p/claimed")
    true = n * p * (1 - p)
    return VResult(ok=_close(claimed, true), detail=f"Var(X)=n*p*(1-p)={true:.6g} ?= {claimed:.6g}",
                   value=str(true))


def _h_binomial_pmf(v, spec, cm):
    n = _num(v, spec.get("n")); p = _num(v, spec.get("p")); k = _num(v, spec.get("k"))
    claimed = _claimed_prob(v, spec, cm)
    if None in (n, p, k, claimed):
        return VResult(ok=False, detail="binomial_pmf: missing n/p/k/claimed")
    n_i, k_i = int(round(n)), int(round(k))
    if not (0 <= k_i <= n_i):
        return VResult(ok=False, detail=f"binomial_pmf: k={k_i} out of range 0..{n_i}")
    true = math.comb(n_i, k_i) * (p ** k_i) * ((1 - p) ** (n_i - k_i))
    return VResult(ok=_close(claimed, true), detail=f"P(X={k_i})={true:.6g} ?= {claimed:.6g}",
                   value=str(true))


def _h_poisson_pmf(v, spec, cm):
    lam = _num(v, spec.get("lambda", spec.get("lam", spec.get("mu"))))
    k = _num(v, spec.get("k")); claimed = _claimed_prob(v, spec, cm)
    if None in (lam, k, claimed):
        return VResult(ok=False, detail="poisson_pmf: missing lambda/k/claimed")
    k_i = int(round(k))
    true = math.exp(-lam) * lam ** k_i / math.factorial(k_i)
    return VResult(ok=_close(claimed, true), detail=f"P(X={k_i})={true:.6g} ?= {claimed:.6g}",
                   value=str(true))


def _h_normal_prob(v, spec, cm):
    """P over a normal law N(mu, sigma). Give lower/upper (interval), or one bound
    with tail='left'/'right'. sigma is the standard deviation."""
    mu = _num(v, spec.get("mu", spec.get("mean")))
    sigma = _num(v, spec.get("sigma", spec.get("sd", spec.get("std", spec.get("ecart_type")))))
    claimed = _claimed_prob(v, spec, cm)
    if None in (mu, sigma, claimed) or sigma <= 0:
        return VResult(ok=False, detail="normal_prob: need mu, sigma>0, claimed")
    lo = _num(v, spec.get("lower", spec.get("a", spec.get("low"))))
    hi = _num(v, spec.get("upper", spec.get("b", spec.get("high"))))
    tail = str(spec.get("tail", "")).strip().lower()
    if lo is not None and hi is not None:
        true = _phi((hi - mu) / sigma) - _phi((lo - mu) / sigma)
        what = f"P({lo}<X<{hi})"
    elif hi is not None and (tail in ("left", "less", "<") or lo is None):
        true = _phi((hi - mu) / sigma)
        what = f"P(X<{hi})"
    elif lo is not None:  # right tail
        true = 1.0 - _phi((lo - mu) / sigma)
        what = f"P(X>{lo})"
    else:
        return VResult(ok=False, detail="normal_prob: give lower and/or upper bound")
    return VResult(ok=_close(claimed, true), detail=f"{what}={true:.6g} ?= {claimed:.6g}",
                   value=str(true))


def _h_coefficient_of_variation(v, spec, cm):
    """CV = sigma/mean. Accepts the answer as a fraction (0.0588) or percent (5.88)."""
    mean = _num(v, spec.get("mean", spec.get("moyenne", spec.get("mu"))))
    sd = _num(v, spec.get("sd", spec.get("std", spec.get("sigma", spec.get("ecart_type")))))
    claimed = _num(v, spec.get("claimed", spec.get("value", spec.get("cv"))), cm)
    if None in (mean, sd, claimed) or mean == 0:
        return VResult(ok=False, detail="coefficient_of_variation: need mean!=0, sd, claimed")
    true = sd / mean
    ok = _close(claimed, true) or _close(claimed, true * 100.0, tol=2e-2)
    return VResult(ok=ok, detail=f"CV=sd/mean={true:.6g} (={true*100:.4g}%) ?= {claimed:.6g}",
                   value=str(true))


def _h_expectation_discrete(v, spec, cm):
    """E(X)=sum(x_i*p_i) for a finite law. Give values=[...] and probs=[...]."""
    xs = v._as_list(spec.get("values", spec.get("x", spec.get("outcomes"))))
    ps = v._as_list(spec.get("probs", spec.get("p", spec.get("probabilities"))))
    claimed = _num(v, spec.get("claimed", spec.get("mean", spec.get("value"))), cm)
    xv = [_num(v, x, cm) for x in xs]; pv = [_num(v, p, cm) for p in ps]
    if (not xv or len(xv) != len(pv) or None in xv or None in pv or claimed is None):
        return VResult(ok=False, detail="expectation_discrete: need equal-length values/probs")
    true = sum(a * b for a, b in zip(xv, pv))
    return VResult(ok=_close(claimed, true), detail=f"E(X)={true:.6g} ?= {claimed:.6g}",
                   value=str(true))


def _h_variance_discrete(v, spec, cm):
    xs = v._as_list(spec.get("values", spec.get("x", spec.get("outcomes"))))
    ps = v._as_list(spec.get("probs", spec.get("p", spec.get("probabilities"))))
    claimed = _num(v, spec.get("claimed", spec.get("variance", spec.get("value"))), cm)
    xv = [_num(v, x, cm) for x in xs]; pv = [_num(v, p, cm) for p in ps]
    if (not xv or len(xv) != len(pv) or None in xv or None in pv or claimed is None):
        return VResult(ok=False, detail="variance_discrete: need equal-length values/probs")
    ex = sum(a * b for a, b in zip(xv, pv))
    ex2 = sum((a * a) * b for a, b in zip(xv, pv))
    true = ex2 - ex * ex
    return VResult(ok=_close(claimed, true), detail=f"Var(X)={true:.6g} ?= {claimed:.6g}",
                   value=str(true))


_DISPATCH = {
    "equivalence": _h_equivalence, "equiv": _h_equivalence, "equal": _h_equivalence,
    # probability / statistics
    "binomial_mean": _h_binomial_mean, "binomial_expectation": _h_binomial_mean,
    "binomial_variance": _h_binomial_variance,
    "binomial_pmf": _h_binomial_pmf, "binomial_probability": _h_binomial_pmf,
    "poisson_pmf": _h_poisson_pmf, "poisson_probability": _h_poisson_pmf,
    "normal_prob": _h_normal_prob, "normal_probability": _h_normal_prob, "gaussian_prob": _h_normal_prob,
    "coefficient_of_variation": _h_coefficient_of_variation, "cv": _h_coefficient_of_variation,
    "coefficient_variation": _h_coefficient_of_variation,
    "expectation_discrete": _h_expectation_discrete, "expected_value": _h_expectation_discrete,
    "variance_discrete": _h_variance_discrete,
    "simplify": _h_simplify,
    "numeric": _h_numeric, "value": _h_numeric, "value_of": _h_value_of,
    "equation_solution": _h_equation_solution, "check_solution": _h_equation_solution,
    "solve_equation": _h_solve_equation, "solve": _h_solve_equation,
    "roots": _h_roots, "polynomial_roots": _h_roots,
    "derivative": _h_derivative, "diff": _h_derivative,
    "integral": _h_integral, "integrate": _h_integral, "antiderivative": _h_integral,
    "limit": _h_limit,
    "factor": _h_factor, "factorization": _h_factor,
    "expand": _h_expand,
    "system_linear": _h_system_linear, "linear_system": _h_system_linear, "system": _h_system_linear,
    "matrix_det": _h_matrix_det, "determinant": _h_matrix_det,
    "matrix_inverse": _h_matrix_inverse, "inverse": _h_matrix_inverse,
    "matrix_product": _h_matrix_product, "matrix_mul": _h_matrix_product,
    "matrix_equal": _h_matrix_equal,
    "complex_value": _h_complex_value, "complex": _h_complex_value,
    "complex_modulus": _h_complex_modulus, "modulus": _h_complex_modulus,
    "complex_argument": _h_complex_argument, "argument": _h_complex_argument,
    "complex_conjugate": _h_complex_conjugate, "conjugate": _h_complex_conjugate,
    "sequence_value": _h_sequence_value, "sequence": _h_sequence_value,
    "set_equality": _h_set_equality, "set_equal": _h_set_equality,
}


# Convenience: verify a free-form student answer against an expected answer/checks.
def verify_student_answer(verifier: SymPyVerifier, student, expected=None,
                          checks=None, complex_mode=False):
    """Compare a student's answer to expected/checks.
    Returns VResult where:
      ok is True  -> correct
      ok is False -> checked and wrong
      ok is None  -> could not be verified automatically (indeterminate)
    """
    checks = checks or []
    checked_any = False

    # 1) Most reliable: match against clean-syntax answer targets from `checks`.
    answer_types = ("equivalence", "simplify", "numeric", "value_of", "derivative",
                    "integral", "factor", "complex_value", "complex_modulus",
                    "complex_conjugate", "sequence_value", "solve_equation", "roots")
    for c in checks:
        if c.get("type") not in answer_types:
            continue
        target = (c.get("claimed") or c.get("equals")
                  or c.get("claimed_solutions") or c.get("claimed_roots"))
        if not target:
            continue
        # list-style targets (solutions/roots): compare as a set
        if isinstance(target, (list, tuple)):
            try:
                stud = verifier._as_list(student)
                if _sets_equal(verifier,
                               [verifier.parse(s, complex_mode) for s in stud],
                               [verifier.parse(t, complex_mode) for t in target],
                               complex_mode):
                    return VResult(ok=True, matched=c.get("type"), detail="réponse correcte")
                checked_any = True
            except Exception:
                pass
            continue
        try:
            checked_any = True
            if verifier.equal(student, target, complex_mode):
                return VResult(ok=True, matched=c.get("type"), detail="réponse correcte")
        except Exception:
            pass

    # 2) Fall back to the expected final answer, but only if it is machine-parseable.
    if expected not in (None, ""):
        parseable = True
        try:
            verifier.parse(expected, complex_mode)
        except Exception:
            parseable = False
        if parseable:
            checked_any = True
            try:
                if verifier.equal(student, expected, complex_mode):
                    return VResult(ok=True, matched="expected", detail="réponse correcte")
            except Exception:
                pass

    if checked_any:
        return VResult(ok=False, detail="réponse non équivalente à la réponse attendue")
    return VResult(ok=None, indeterminate=True,
                   detail="réponse non vérifiable automatiquement")
