"""
Steps 6 & 8 — Symbolic verifier instrument validation.
Feeds the project's real SymPyVerifier a labeled suite of CORRECT (should pass)
and WRONG (should fail) checks across handler types, then reports accuracy and,
crucially for a gate, the false-accept rate (wrong answer wrongly passed) and
false-reject rate (correct answer wrongly blocked). Runs fully offline.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sympy_engine import SymPyVerifier

# (spec, expected_ok, note)
CASES = [
    # --- equivalence ---
    ({"type":"equivalence","lhs":"(x+1)^2","rhs":"x^2+2*x+1"}, True, "binomial"),
    ({"type":"equivalence","lhs":"sin(x)^2+cos(x)^2","rhs":"1"}, True, "pythag id"),
    ({"type":"equivalence","lhs":"(a-b)*(a+b)","rhs":"a^2-b^2"}, True, "diff sq"),
    ({"type":"equivalence","lhs":"(x+1)^2","rhs":"x^2+1"}, False, "wrong expand"),
    ({"type":"equivalence","lhs":"2*(x+3)","rhs":"2*x+3"}, False, "distributivity err"),
    # --- solve_equation (set equality) ---
    ({"type":"solve_equation","equation":"x^2-5*x+6=0","variable":"x","claimed_solutions":["2","3"]}, True, "quadratic"),
    ({"type":"solve_equation","equation":"x^2-5*x+6=0","variable":"x","claimed_solutions":["2","4"]}, False, "wrong root"),
    ({"type":"solve_equation","equation":"x^2-1=0","variable":"x","claimed_solutions":["1","-1"]}, True, "pm1"),
    ({"type":"solve_equation","equation":"x^2-1=0","variable":"x","claimed_solutions":["1"]}, False, "incomplete set"),
    # --- equation_solution (membership) ---
    ({"type":"equation_solution","equation":"x^2-5*x+6=0","variable":"x","claimed_solutions":["2"]}, True, "2 satisfies"),
    ({"type":"equation_solution","equation":"x^2-5*x+6=0","variable":"x","claimed_solutions":["5"]}, False, "5 fails"),
    # --- roots ---
    ({"type":"roots","polynomial":"x^2-4","variable":"x","claimed_roots":["2","-2"]}, True, "both roots"),
    ({"type":"roots","polynomial":"x^2-4","variable":"x","claimed_roots":["2"]}, False, "missing root"),
    # --- derivative ---
    ({"type":"derivative","function":"x^3","variable":"x","claimed":"3*x^2"}, True, "power"),
    ({"type":"derivative","function":"sin(x)","variable":"x","claimed":"cos(x)"}, True, "sin'"),
    ({"type":"derivative","function":"ln(x)","variable":"x","claimed":"1/x"}, True, "log'"),
    ({"type":"derivative","function":"exp(2*x)","variable":"x","claimed":"2*exp(2*x)"}, True, "chain"),
    ({"type":"derivative","function":"x^3","variable":"x","claimed":"3*x"}, False, "wrong deriv"),
    ({"type":"derivative","function":"exp(2*x)","variable":"x","claimed":"exp(2*x)"}, False, "missing factor"),
    # --- integral (indefinite verified by differentiation) ---
    ({"type":"integral","function":"2*x","variable":"x","claimed":"x^2"}, True, "antideriv"),
    ({"type":"integral","function":"2*x","variable":"x","claimed":"x^2+1"}, True, "antideriv +C"),
    ({"type":"integral","function":"2*x","variable":"x","claimed":"x^3"}, False, "wrong antideriv"),
    # --- integral (definite) ---
    ({"type":"integral","function":"x","variable":"x","lower":"0","upper":"1","claimed":"1/2"}, True, "def int"),
    ({"type":"integral","function":"x","variable":"x","lower":"0","upper":"1","claimed":"1"}, False, "wrong def int"),
    ({"type":"integral","function":"cos(x)","variable":"x","lower":"0","upper":"pi/2","claimed":"1"}, True, "cos int"),
    # --- limit ---
    ({"type":"limit","function":"sin(x)/x","point":"0","claimed":"1"}, True, "classic"),
    ({"type":"limit","function":"1/x","point":"oo","claimed":"0"}, True, "to inf"),
    ({"type":"limit","function":"(1+1/n)^n","point":"oo","variable":"n","claimed":"E"}, True, "euler"),
    ({"type":"limit","function":"sin(x)/x","point":"0","claimed":"0"}, False, "wrong limit"),
    # --- numeric ---
    ({"type":"numeric","expr":"sqrt(2)","claimed":"1.41421356"}, True, "sqrt2"),
    ({"type":"numeric","expr":"2^10","claimed":"1024"}, True, "pow"),
    ({"type":"numeric","expr":"pi","claimed":"3.14159"}, False, "too coarse"),
    # --- complex modulus / argument / conjugate ---
    ({"type":"complex_modulus","z":"3+4*I","claimed":"5"}, True, "|3+4i|"),
    ({"type":"complex_modulus","z":"1+I","claimed":"sqrt(2)"}, True, "|1+i|"),
    ({"type":"complex_modulus","z":"3+4*I","claimed":"6"}, False, "wrong mod"),
    ({"type":"complex_argument","z":"1+I","claimed":"pi/4"}, True, "arg 1+i"),
    ({"type":"complex_argument","z":"I","claimed":"pi/2"}, True, "arg i"),
    ({"type":"complex_argument","z":"1+I","claimed":"pi/2"}, False, "wrong arg"),
    ({"type":"complex_conjugate","z":"3+4*I","claimed":"3-4*I"}, True, "conj"),
    ({"type":"complex_conjugate","z":"3+4*I","claimed":"3+4*I"}, False, "not conj"),
    # --- factor ---
    ({"type":"factor","expr":"x^2-1","claimed":"(x-1)*(x+1)"}, True, "factor"),
    ({"type":"factor","expr":"x^2-1","claimed":"(x-1)^2"}, False, "wrong factor"),
]

def main():
    v = SymPyVerifier()
    tp=tn=fp=fn=err=0        # fp = false accept (wrong passed) ; fn = false reject
    by_type = {}
    rows = []
    for spec, exp, note in CASES:
        r = v.check(spec)
        got = bool(r.get("ok"))
        is_err = bool(r.get("error")) or bool(r.get("skipped"))
        t = spec["type"]
        d = by_type.setdefault(t, {"n":0,"correct":0})
        d["n"] += 1
        status = "?"
        if is_err:
            err += 1; status = "ERR"
        elif got == exp:
            d["correct"] += 1
            status = "ok"
            if exp: tp += 1
            else: tn += 1
        else:
            if exp and not got: fn += 1; status = "FALSE-REJECT"
            if (not exp) and got: fp += 1; status = "FALSE-ACCEPT"
        rows.append((status, t, note, exp, got))

    n = len(CASES)
    correct = tp+tn
    print("="*70)
    print("SYMBOLIC VERIFIER — INSTRUMENT VALIDATION  (Steps 6 & 8)")
    print("="*70)
    print(f"labeled checks              : {n}")
    print(f"accuracy                    : {correct}/{n} ({100*correct/n:.1f}%)")
    print(f"true-pass  (correct->pass)  : {tp}")
    print(f"true-block (wrong->block)   : {tn}")
    print(f"FALSE-ACCEPT (wrong->pass)  : {fp}   <-- gate leaks bad answers")
    print(f"FALSE-REJECT (correct->block): {fn}  <-- gate wastes good answers")
    print(f"errors/timeouts             : {err}")
    pos = tp+fn; neg = tn+fp
    if pos: print(f"recall on correct answers   : {tp}/{pos} ({100*tp/pos:.1f}%)")
    if neg: print(f"specificity on wrong answers: {tn}/{neg} ({100*tn/neg:.1f}%)")

    print("\n--- per handler type ---")
    for t in sorted(by_type):
        d = by_type[t]
        print(f"  {t:<20} {d['correct']}/{d['n']}")

    print("\n--- misclassified / errored ---")
    any_bad = False
    for status, t, note, exp, got in rows:
        if status not in ("ok",):
            any_bad = True
            print(f"  [{status}] {t} ({note}): expected={exp} got={got}")
    if not any_bad:
        print("  none")

if __name__ == "__main__":
    main()
