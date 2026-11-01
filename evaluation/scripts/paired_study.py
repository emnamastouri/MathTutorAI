"""Paired generation study: the complete pipeline (full) against the baseline, the strong prompt and the ablations, from prefill_bank JSONL runs.

Per arm: jobs, accepted, tier counts, servable to students (baseline: accepted; other arms: claims_covered or
above), median seconds per job, with Wilson 95 % intervals; per family.  Paired comparisons on the (couple, seed) jobs present in
both arms: exact McNemar on "accepted" and on "servable".
Automatic assertion audit of every exercise an arm would serve (strong_prompt: every generated one; no_claims: every accepted one):
  * claims gate (src/verification/claims.py): definite counterexamples to checkable claims,
  * unverified assertions: the statement is split into its questions, every verified claim wording of the catalogue rebuilt
    from the skeleton is replaced by its placeholder, and the no-free-assertion gate counts the assertions left.  Same
    procedure for every arm.  An unverified assertion is NOT necessarily false: falsehood is decided by the teacher audit.
    Not counted, in any arm: part titles, tables and systems displayed as data (math-only sentences with array or cases).
    ``--raw-audit`` keeps them.
Per arm also: questions and characters per servable exercise, how many exercises were accepted after pruning, and what the
skeleton does not cover: questions beyond the skeleton's, functions the skeleton does not define, and solutions (free model
text in every arm) with a definite counterexample from the claims gate.
Outputs: <out>/summary.json, <out>/tables.tex
Usage: python evaluation/scripts/paired_study.py <gen_*.jsonl>... --out <dir>
"""
import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "app", ROOT / "core"):
    sys.path.insert(0, str(p))

TIERS = ("skeleton_verified", "claims_covered", "teacher_validated")


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b (only arm A) and c (only arm B)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def servable(row):
    if row.get("status") != "ACCEPTED":
        return False
    if row["arm"] == "baseline":
        return True
    t = row.get("tier") or "skeleton_verified"
    return t in TIERS and TIERS.index(t) >= TIERS.index("claims_covered")


_TITLE = re.compile(r"^\s*(partie|part|exercice|exercise|lecture graphique|graph reading)\b[^\n]*$", re.I | re.M)
RAW_AUDIT = False


def _displayed_data(problem: str) -> bool:
    """A flagged 'sentence' that only displays data: a table or a system, no prose around the math."""
    return bool(re.search(r"declarative statement.*⟦[^⟧]*\\begin\{(array|cases|matrix)", problem))


def assertion_audit(rec):
    """{'claims_problems': n, 'unverified_assertions': n, 'flagged': [...]} for one statement (same procedure for every arm)."""
    from src.verification.catalogue import build_catalogue
    from src.verification.claims import check_claims
    from src.verification.free_assertion import gate_no_free_assertion
    st = rec.get("exercise_statement") or ""
    sk = dict(rec.get("skeleton") or {}, final_answer=rec.get("ground_truth"), family=rec.get("family"))
    out = {"claims_problems": len(check_claims(st, sk).get("problems") or [])}
    try:
        cat = build_catalogue(sk)
    except Exception:
        cat = {"claims": []}
    text = st
    for c in sorted((c for c in cat.get("claims", []) if c.get("assertable")), key=lambda c: -len(c.get("fr") or "")):
        w = c.get("fr") or ""
        if len(w) >= 8 and w in text:
            text = text.replace(w, "{" + c["id"] + "}")
    if not RAW_AUDIT:
        text = _TITLE.sub("", text)
    parts = re.split(r"\n(?=\d+\) )", text)
    items = []
    for i, p in enumerate(parts[1:], 1):
        raw = re.sub(r"^\d+\)\s*", "", p).strip()
        items.append({"n": i, "raw": raw, "rendered": raw, "claims": re.findall(r"\{(C\d+)\}", raw)})
    g = gate_no_free_assertion(items, parts[0], cat, skeleton_texts=[sk.get("instruction") or ""] + list(sk.get("questions") or []))
    probs = g.get("detail", {}).get("problems") or []
    if not RAW_AUDIT:
        probs = [p for p in probs if not _displayed_data(p)]
    out.update(unverified_assertions=len(probs), flagged=probs[:6])
    return out


def beyond_skeleton(rec):
    """What the verified skeleton does not cover: {'extra_questions': n, 'new_function': bool, 'solution_claims_problems': n}.
    new_function: the statement defines a function of x that is no function of the skeleton (SymPy comparison)."""
    from mtai.steps import parse_math, same
    from src.verification.catalogue import build_catalogue
    from src.verification.claims import check_claims
    import sympy as sp
    sk = dict(rec.get("skeleton") or {}, final_answer=rec.get("ground_truth"), family=rec.get("family"))
    sol = rec.get("solution")
    sol = sol.get("solution") if isinstance(sol, dict) else sol
    out = {"extra_questions": max(0, len(rec.get("questions") or []) - len(sk.get("questions") or [])),
           "solution_claims_problems": len(check_claims(str(sol or ""), sk).get("problems") or [])}
    sk_text = str(sk.get("instruction") or "") + " " + " ".join(str(q) for q in sk.get("questions") or [])
    known = []
    try:
        known += [e for e in map(parse_math, build_catalogue(sk).get("functions", {}).values()) if isinstance(e, sp.Basic)]
    except Exception:
        pass
    for m in re.finditer(r"[a-zA-Z]\s*\(\s*x\s*\)\s*=\s*([^\\$]*?(?:\\[a-zA-Z]+[^\\$]*?)*)(?:\\\)|\$|[.;]\s|$)", sk_text):
        e = parse_math(m.group(1))
        if isinstance(e, sp.Basic):
            known.append(e)
    new = False
    for m in re.finditer(r"\b[f-h]\s*\(\s*x\s*\)\s*=\s*(.+?)(?:\\\)|\$|,\s|\.\s|$)", str(rec.get("exercise_statement") or "")):
        e = parse_math(m.group(1))
        if not isinstance(e, sp.Basic) or sp.Symbol("x") not in {sp.Symbol(str(s)) for s in e.free_symbols}:
            continue
        try:
            if not any(same(e, k) for k in known):
                new = True
                break
        except Exception:
            continue
    out["new_function"] = new
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--raw-audit", action="store_true")
    a = ap.parse_args(argv)
    global RAW_AUDIT
    RAW_AUDIT = a.raw_audit
    rows = []
    for f in a.runs:
        rows += [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
    by_arm = defaultdict(dict)
    for r in rows:
        by_arm[r["arm"]][r["key"]] = r                      # last line per key wins (resumed runs)
    summ = {"arms": {}, "paired": {}, "families": {}}
    for arm, rs in sorted(by_arm.items()):
        vals = list(rs.values())
        n = len(vals)
        tiers = defaultdict(int)
        for r in vals:
            tiers[f"{r.get('status')}/{r.get('tier')}"] += 1
        info = {"jobs": n, "errors": sum(r.get("status") == "ERROR" for r in vals),
                "accepted": rate(sum(r.get("status") == "ACCEPTED" for r in vals), n),
                "servable": rate(sum(servable(r) for r in vals), n), "status_tier": dict(tiers),
                "median_seconds": statistics.median([r.get("seconds") or 0 for r in vals]) if vals else None}
        if not a.no_audit:
            # strong_prompt has no gates; no_claims never reaches claims_covered, so its accepted exercises are what the ablation shows
            pool = [r for r in vals if (r.get("status") == "GENERATED" if arm == "strong_prompt" else
                                        r.get("status") == "ACCEPTED" if arm == "no_claims" else servable(r))]
            aud = [assertion_audit(r.get("record") or {}) for r in pool]
            info["audit_pool"] = len(aud)
            info["with_claims_gate_problem"] = rate(sum(x["claims_problems"] > 0 for x in aud), len(aud))
            info["with_unverified_assertion"] = rate(sum(x["unverified_assertions"] > 0 for x in aud), len(aud))
            info["unverified_assertions_per_exercise"] = round(statistics.mean([x["unverified_assertions"] for x in aud]), 3) if aud else None
            info["examples_unverified"] = [f for x in aud for f in x["flagged"]][:8]
            bey = [beyond_skeleton(r.get("record") or {}) for r in pool]
            info["solution_with_claims_gate_problem"] = rate(sum(x["solution_claims_problems"] > 0 for x in bey), len(bey))
            info["statement_defines_function_not_in_skeleton"] = rate(sum(x["new_function"] for x in bey), len(bey))
            info["mean_questions_beyond_skeleton"] = round(statistics.mean(x["extra_questions"] for x in bey), 2) if bey else None
            if arm == "strong_prompt":
                au = [(r.get("record") or {}).get("audit") or {} for r in pool]
                info["strong_prompt_self_audit"] = {k: sum(bool(x.get(k)) for x in au) for k in sorted({k for x in au for k in x})}
        sv = [r.get("record") or {} for r in vals if servable(r)]
        if sv:
            info["questions_per_servable"] = round(statistics.mean(len(x.get("questions") or []) for x in sv), 2)
            info["chars_per_servable"] = round(statistics.mean(len(x.get("exercise_statement") or "") for x in sv))
            info["accepted_after_prune"] = sum(any(l.get("stage") == "prune" and l.get("accepted")
                                                   for l in x.get("attempts_log") or []) for x in sv)
            drops = [len(l.get("dropped_items") or []) for x in sv for l in x.get("attempts_log") or []
                     if l.get("stage") == "prune" and l.get("accepted")]
            info["mean_questions_dropped_by_prune"] = round(statistics.mean(drops), 2) if drops else None
        info["json_parse_failures"] = sum(l.get("rejection_reason") == "llm_json_parse_failed"
                                          for r in vals for l in (r.get("record") or {}).get("attempts_log") or [])
        summ["arms"][arm] = info
        fam = defaultdict(lambda: [0, 0])
        for r in vals:
            fam[r.get("family") or "?"][0] += 1
            fam[r.get("family") or "?"][1] += servable(r)
        summ["families"][arm] = {k: {"jobs": v[0], "servable": v[1]} for k, v in sorted(fam.items())}
    arms = sorted(by_arm)
    for i, x in enumerate(arms):
        for y in arms[i + 1:]:
            common = sorted(set(by_arm[x]) & set(by_arm[y]))          # keys are section|topic|seed in every arm
            if not common:
                continue
            res = {"pairs": len(common)}
            for name, fn in (("accepted", lambda r: r.get("status") == "ACCEPTED"), ("servable", servable)):
                b = sum(fn(by_arm[x][k]) and not fn(by_arm[y][k]) for k in common)
                c = sum(fn(by_arm[y][k]) and not fn(by_arm[x][k]) for k in common)
                res[name] = {f"only_{x}": b, f"only_{y}": c, "mcnemar_exact_p": float(f"{mcnemar_exact(b, c):.3g}")}
            summ["paired"][f"{x}_vs_{y}"] = res
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [r"\begin{tabular}{lrrrrr}", r"\hline",
             r"Arm & Jobs & Accepted & Servable & Unverified assertion & Claims-gate problem \\", r"\hline"]
    for arm, v in summ["arms"].items():
        def pct(d):
            return "--" if not d or d.get("rate") is None else f"{100 * d['rate']:.1f}\\% [{100 * d['wilson95'][0]:.1f}, {100 * d['wilson95'][1]:.1f}]"
        lines.append(f"{arm.replace('_', ' ')} & {v['jobs']} & {pct(v['accepted'])} & {pct(v['servable'])} & "
                     f"{pct(v.get('with_unverified_assertion'))} & {pct(v.get('with_claims_gate_problem'))} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    (out / "tables.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("jobs", "accepted", "servable", "with_unverified_assertion")}
                      for k, v in summ["arms"].items()}, indent=1))
    print(json.dumps(summ["paired"], indent=1))


if __name__ == "__main__":
    main()
