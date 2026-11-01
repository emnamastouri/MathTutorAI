"""Claims by construction (CPU, no LLM).

  A. catalogue precision: every claim of every catalogue is re-checked by an INDEPENDENT verifier written here with mpmath
     sampling only (no sympy.limit / solveset, no claims gate); reported per claim type, with coverage per skeleton
  B. gate ``no_free_assertion`` on synthetic structured exercises built from each catalogue:
     compliant outputs (open tasks + placeholder-only assertions) must pass; injected violations must be rejected:
     free true assertion, free false assertion, placeholder plus extra relation, declarative property, answer claim cited
  C. the 15 accepted exercises of the paired GPU generation run: how many contain an assertion the gate would require to be
     cited (descriptive: those exercises were written without claim references)
Splits: skeleton seeds 0-1 = dev (used while building the catalogue and the gate), seeds 2-3 = test (frozen).
Output: <MTAI_OUT_ROOT or results/cpu>/claims_construct/{summary.json, claims.csv, gate_cases.csv}
"""
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MTAI_OFFLINE", "1")
for p in (ROOT, ROOT / "app", ROOT / "core", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mpmath as mp  # noqa: E402
import pandas as pd  # noqa: E402
import sympy as sp  # noqa: E402

from mtai.mathgrade import wilson  # noqa: E402
from src.verification.catalogue import X, build_catalogue  # noqa: E402
from src.verification.free_assertion import gate_no_free_assertion  # noqa: E402

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "claims_construct"
SPLITS = {"dev": (0, 1), "test": (2, 3)}
mp.mp.dps = 30


def rate(k, n):
    lo, hi = wilson(k, n) if n else (0.0, 1.0)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


# ----------------------------------------------------------------------------------------------- independent verifier
def _f(expr):
    fn = sp.lambdify(X, sp.sympify(expr, locals={"x": X}), "mpmath")
    return lambda t: mp.re(fn(mp.mpf(t)))


def _pts(a, b, n=80):
    lo = float(sp.N(sp.sympify(a))) if a not in ("-oo",) else -12.0
    hi = float(sp.N(sp.sympify(b))) if b not in ("oo",) else 12.0
    if b == "oo" and a != "-oo":
        hi = lo + 12
    if a == "-oo" and b != "oo":
        lo = hi - 12
    eps = (hi - lo) * 2e-3
    return [lo + eps + (hi - lo - 2 * eps) * k / (n - 1) for k in range(n)]


def _bounds(s):
    s, depth = s.strip()[1:-1], 0                 # drop the tuple's own parentheses only
    for i, ch in enumerate(s):
        depth += ch == "("
        depth -= ch == ")"
        if ch == "," and depth == 0:
            return s[:i].strip(), s[i + 1:].strip()
    raise ValueError(s)


def independent_check(c: dict, fexpr: str) -> bool:
    d, t = c["data"], c["type"]
    f = _f(fexpr)
    try:
        if t == "derivative":
            g = _f(d["expr"])
            return all(abs(mp.diff(f, x0) - g(x0)) < 1e-12 * max(1, abs(g(x0))) for x0 in (-0.7, 0.3, 1.9, 2.6)
                       if _ok(f, x0))
        if t in ("limit", "horizontal_asymptote", "vertical_asymptote", "oblique_asymptote"):
            at = d.get("at") or d.get("x")
            if t == "vertical_asymptote":
                x0 = mp.mpf(sp.N(sp.sympify(at), 30))
                v = [abs(f(x0 + h)) if _ok(f, x0 + h) else abs(f(x0 - h)) for h in (1e-4, 1e-8)]
                return v[1] > v[0] > 10
            if at in ("oo", "-oo"):
                s = 1 if at == "oo" else -1
                xs = [s * mp.mpf(v) for v in (1e3, 1e6, 1e9)] if t != "limit" or d["value"] not in ("oo", "-oo") else \
                    [s * mp.mpf(v) for v in (10, 20, 40)]
            else:
                x0 = mp.mpf(sp.N(sp.sympify(at), 30))
                s = 1 if d.get("side", "+") == "+" else -1
                xs = [x0 + s * mp.mpf(h) for h in (1e-4, 1e-8, 1e-12)]
            ys = [f(x) for x in xs]
            if t == "oblique_asymptote":
                line = _f(d["line"])
                gaps = [abs(f(x) - line(x)) for x in xs]
                return gaps[-1] <= gaps[0] and gaps[-1] < 1e-2
            target = d.get("value") if t == "limit" else d.get("y")
            if target in ("oo", "-oo"):
                return (ys[-1] > ys[0] > 0 and ys[-1] > 50) if target == "oo" else (ys[-1] < ys[0] < 0 and ys[-1] < -50)
            L = mp.mpf(sp.N(sp.sympify(target), 30))
            return abs(ys[-1] - L) < 1e-2 * max(1, abs(L)) and abs(ys[-1] - L) <= abs(ys[0] - L) + 1e-20
        if t in ("monotonic", "sign", "convexity"):
            a, b = _bounds(d["interval"])
            xs = _pts(a, b)
            s = int(d["sign"])
            if t == "sign":
                return all(s * f(x) > 0 for x in xs)
            if t == "monotonic":
                ys = [f(x) for x in xs]
                return all(s * (y2 - y1) > 0 for y1, y2 in zip(ys, ys[1:]))
            ok = True
            for x1, x2 in zip(xs, xs[3:]):
                mid = f((x1 + x2) / 2)
                avg = (f(x1) + f(x2)) / 2
                ok &= s * (avg - mid) > -1e-20
            return ok
        if t == "extremum":
            x0 = mp.mpf(sp.N(sp.sympify(d["at"]), 30))
            v0 = f(x0)
            nb = [f(x0 + h) for h in (-1e-3, -1e-5, 1e-5, 1e-3)]
            same_value = abs(v0 - mp.mpf(sp.N(sp.sympify(d["value"]), 30))) < 1e-12
            return same_value and (all(v0 > u for u in nb) if d["kind"] == "maximum" else all(v0 < u for u in nb))
        if t == "zeros":
            zs = [mp.mpf(sp.N(z, 30)) for z in sp.sympify(d["zeros"])]
            return all(abs(f(z)) < 1e-15 for z in zs)
        if t == "value":
            x0 = mp.mpf(sp.N(sp.sympify(d["at"]), 30))
            return abs(f(x0) - mp.mpf(sp.N(sp.sympify(d["value"]), 30))) < 1e-15
        if t == "tangent":
            x0 = mp.mpf(sp.N(sp.sympify(d["at"]), 30))
            line = _f(d["line"])
            return abs(line(x0) - f(x0)) < 1e-15 and abs((line(x0 + 1) - line(x0)) - mp.diff(f, x0)) < 1e-12
        if t == "primitive":
            F = _f(d["F"])
            return all(abs(mp.diff(F, x0) - f(x0)) < 1e-12 * max(1, abs(f(x0))) for x0 in (0.4, 1.3, 2.2) if _ok(f, x0))
        if t == "integral":
            return abs(mp.quad(f, [0, 1]) - mp.mpf(sp.N(sp.sympify(d["value"]), 30))) < 1e-12
        if t == "differentiable":
            a, b = _bounds(d["interval"])
            return all(_ok(f, x) and mp.isfinite(mp.diff(f, x)) for x in _pts(a, b, 20))
    except Exception:
        return False
    return False


def _ok(f, x0):
    try:
        v = f(x0)
        return mp.isfinite(v)
    except Exception:
        return False


# ----------------------------------------------------------------------------------------------- gate cases
def gate_cases(cat, sk, rng):
    assertable = [c for c in cat["claims"] if c["assertable"]]
    answers = [c for c in cat["claims"] if not c["assertable"]]
    skel_texts = [sk.get("instruction", "")] + list(sk.get("questions") or [])
    intro = sk.get("instruction", "")
    base = [{"n": i + 1, "raw": q, "claims": []} for i, q in enumerate(sk.get("questions") or [])]
    cases = []

    def add(kind, extra, expect_ok):
        items = base + [{"n": len(base) + 1 + j, "raw": r, "claims": cl} for j, (r, cl) in enumerate(extra)]
        g = gate_no_free_assertion(items, intro, cat, skeleton_texts=skel_texts)
        cases.append({"kind": kind, "expect_ok": expect_ok, "gate_ok": g["ok"], "problem": (g["detail"]["problems"] or [""])[0]})

    cited = rng.sample(assertable, min(3, len(assertable)))
    add("compliant", [(f"Montrer que {{{c['id']}}}.", [c["id"]]) for c in cited] +
        [("Déterminer les variations de la fonction étudiée.", []), ("Interpréter graphiquement le résultat obtenu.", [])], True)
    fn = next(iter(cat["functions"]), None)
    if fn:
        add("free_true_assertion", [(f"Montrer que \\({fn}(x) = {cat['functions'][fn]}\\) pour tout réel \\(x\\).", [])], False)
        add("free_false_assertion", [(f"Montrer que \\({fn}\\) admet un maximum en \\(x = 7\\).", [])], False)
        add("declarative_property", [(f"La droite d'équation \\(y = x\\) est tangente à la courbe de \\({fn}\\).", [])], False)
    if cited:
        add("placeholder_plus_relation", [(f"Montrer que {{{cited[0]['id']}}} et que \\(u = 3\\).", [cited[0]["id"]])], False)
    if answers:
        add("answer_claim_cited", [(f"Montrer que {{{answers[0]['id']}}}.", [answers[0]["id"]])], False)
    add("unknown_claim", [("Montrer que {C999}.", ["C999"])], False)
    return cases


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from hybrid_bridge import build_system
    from src.generators.registry import list_families
    from src.generators.skeleton import generate_skeleton
    ci = build_system(verbose=False)["corpus"].instructions
    claim_rows, gate_rows, cov = [], [], []
    for split, seeds in SPLITS.items():
        for fam in list_families():
            for s in seeds:
                sk = generate_skeleton(fam, ci, seed=1000 * s + 7)
                if sk.get("status") != "VERIFIED":
                    continue
                cat = build_catalogue(sk)
                cov.append({"split": split, "family": fam, "seed": s, "claims": len(cat["claims"]),
                            "assertable": sum(c["assertable"] for c in cat["claims"]), "dropped": len(cat["dropped"])})
                for c in cat["claims"]:
                    if c["type"].startswith("answer:") or not c.get("function"):
                        continue
                    ok = independent_check(c, cat["functions"][c["function"]])
                    claim_rows.append({"split": split, "family": fam, "seed": s, "id": c["id"], "type": c["type"],
                                       "assertable": c["assertable"], "independent_ok": ok, "claim": c["fr"]})
                for g in gate_cases(cat, sk, random.Random(1000 * s + 7)):
                    gate_rows.append({"split": split, "family": fam, "seed": s, **g})
    cl, gt, cv = pd.DataFrame(claim_rows), pd.DataFrame(gate_rows), pd.DataFrame(cov)
    cl.to_csv(OUT / "claims.csv", index=False)
    gt.to_csv(OUT / "gate_cases.csv", index=False)
    summary = {}
    for split in SPLITS:
        c, g, v = cl[cl.split == split], gt[gt.split == split], cv[cv.split == split]
        by_type = {t: rate(int(x.independent_ok.sum()), len(x)) for t, x in c.groupby("type")}
        summary[split] = {
            "skeletons": len(v), "skeletons_with_function_claims": int((v.claims > v.claims.min()).sum()),
            "assertable_claims_per_skeleton_mean": round(float(v.assertable.mean()), 2),
            "families_with_assertable_claims": sorted(v[v.assertable > 0].family.unique().tolist()),
            "claims_dropped_by_double_check": int(v.dropped.sum()),
            "catalogue_precision_independent": rate(int(c.independent_ok.sum()), len(c)), "by_type": by_type,
            "gate_compliant_passed": rate(int(g[g.kind == "compliant"].gate_ok.sum()), int((g.kind == "compliant").sum())),
            "gate_violations_rejected": {k: rate(int((~x.gate_ok).sum()), len(x)) for k, x in g[~g.expect_ok].groupby("kind")},
        }
    summary["C_gpu_run_exercises"] = part_c()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("by_type",)} if isinstance(v, dict) else v
                      for k, v in summary.items()}, indent=1, ensure_ascii=False))


def part_c():
    recs = json.loads((ROOT / "results/gpu/recorded/generation_fr/gen_compare_fr_records.json").read_text(encoding="utf-8"))
    from src.verification.free_assertion import gate_no_free_assertion as g
    out = []
    for r in recs:
        if r["status"] != "ACCEPTED":
            continue
        res = g([{"n": 1, "raw": r["statement"], "claims": []}], "", {"claims": []})
        out.append({"couple": r["couple"], "arm": r["arm"], "uncited_assertions": res["detail"]["n_problems"]})
    return {"n": len(out), "with_uncited_assertion": sum(o["uncited_assertions"] > 0 for o in out), "rows": out}


if __name__ == "__main__":
    main()
