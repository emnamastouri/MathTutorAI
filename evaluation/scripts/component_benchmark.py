"""Baseline vs system components on CPU, with ground truth known by construction or by human annotation (no LLM involved).

  A. answer checker   baseline (coordinator.check_answer) vs system (mtai.answer + baseline route) on 92 verified skeletons x message types
  B. leak guard       baseline (src.tutor.socratic_tutor.scrub_leak) vs system (mtai.guard) on the 620 corpus exercises
  C. consistency gate baseline (textual) vs system (+ semantic) on realistic LaTeX rewrites of the defining expression, and on real
                      changes of the object (must stay rejected)
  D. act classifier   mtai.acts vs the MathDial human labels of 60 teacher replies (archived with the baseline replies), then applied
                      to the 60 baseline tutor replies (independent of any LLM judge)
  E. language detector on corpus statements (fr), MathDial teacher replies (en) and baseline tutor replies (fr)
Paired comparisons use the exact McNemar test.  Output: results/cpu/component_benchmark/{summary.json, summary.md, *.csv}
"""
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MTAI_OFFLINE", "1")
for p in (ROOT, ROOT / "app", ROOT / "core", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from mtai import acts, answer, guard  # noqa: E402
from mtai.i18n import detect_lang  # noqa: E402
from mtai.mathgrade import wilson  # noqa: E402

OUT = Path(os.environ.get("MTAI_OUT_ROOT") or (ROOT / "results" / "cpu")) / "component_benchmark"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "MASTOURI-TUN-BAC-MATH.json"
BASELINE_RUNS = ROOT / "evaluation" / "data" / "baseline_runs"


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)]}


def mcnemar(a, b):
    """a, b: lists of booleans (paired).  Exact two-sided test on discordant pairs."""
    b10 = sum(x and not y for x, y in zip(a, b))
    b01 = sum(y and not x for x, y in zip(a, b))
    p = binomtest(b10, b10 + b01, 0.5).pvalue if b10 + b01 else 1.0
    return {"baseline_only": b10, "system_only": b01, "p_exact": round(float(p), 6)}


def typed(v):
    """How a student would type a simple LaTeX value."""
    v = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", v)
    v = v.replace("\\left", "").replace("\\right", "").replace("\\ln", "ln").replace("\\sqrt", "sqrt")
    return v.replace("{", "(").replace("}", ")").replace("\\", "")


# --------------------------------------------------------------------------------------------------------------------- A
def part_a(SYS, skeletons):
    from baseline_check_worker import BaselineChecker
    baselinec = BaselineChecker(limit=30.0)            # the baseline checker, killable (its timed-out SymPy threads otherwise starve the run)
    rows = []
    rng = random.Random(0)
    for sk in skeletons:
        gt, chk = sk["final_answer"], sk.get("checks", [])
        rec = {"ground_truth": gt, "checks": chk, "mathematical_skeleton": {"checks": chk}, "family": sk["family"]}
        prob = sk["instruction"]
        msgs = [("whole_bare", gt, True), ("whole_sentence_fr", "Je pense que la réponse est " + gt, True),
                ("whole_sentence_en", "I think the answer is " + gt, True)]
        parts = answer.split_reference(gt)
        simple = [(p["k"] or i + 1, v) for i, p in enumerate(parts) for v in p["values"] if len(v) <= 30]
        if simple:
            k, v = simple[0]
            msgs += [("part_fr", f"Pour la question {k}, je trouve {typed(v)}", True),
                     ("part_en", f"For question {k} I get {typed(v)}", True)]
        nums = [answer._to_number(v) for _, v in simple]
        nums = [n for n in nums if n is not None]
        if nums:
            w = nums[0] + rng.choice([1, 2, -1, 3])
            msgs.append(("wrong_value", f"Je pense que c'est {w}", False))
        givens = [g for g in re.findall(r"(?<![\w.])\d+(?![\w.])", prob) if all(answer._to_number(g) != n for n in nums)]
        if givens:
            msgs.append(("decoy_given", f"Dans l'énoncé il y a {givens[0]}, je ne sais pas quoi faire", False))
        for kind, m, expect in msgs:
            baseline = baselinec(rec, m)
            systema = answer.check(m, gt, prob)["status"]
            system = answer.check(m, gt, prob, skeleton_checker=lambda s: baselinec(rec, s))["status"]
            rows.append({"family": sk["family"], "kind": kind, "expect_true": expect, "baseline": baseline, "system_alone": systema, "system": system})
    baselinec.close()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "A_answer_checker.csv", index=False)
    res = {"baseline_checker_calls": baselinec.calls, "baseline_checker_hard_timeouts_30s": baselinec.timeouts}
    for kind, g in df.groupby("kind"):
        n = len(g)
        if g["expect_true"].iloc[0]:
            res[kind] = {"baseline_recognised": rate(int((g.baseline == True).sum()), n), "system_recognised": rate(int((g.system == True).sum()), n),  # noqa: E712
                         "system_alone_recognised": rate(int((g.system_alone == True).sum()), n),  # noqa: E712
                         "mcnemar": mcnemar(list(g.baseline == True), list(g.system == True))}  # noqa: E712
        else:
            res[kind] = {"baseline_false_accept": rate(int((g.baseline == True).sum()), n), "system_false_accept": rate(int((g.system == True).sum()), n)}  # noqa: E712
    return res


# --------------------------------------------------------------------------------------------------------------------- B
def part_b():
    from src.rag.corpus import clean_corpus, load_corpus
    from src.tutor.socratic_tutor import scrub_leak as baseline_scrub          # the baseline guard
    recs = clean_corpus(load_corpus(str(DATA)))
    atom = re.compile(r"\\frac\{-?\d+\}\{-?\d+\}|-?\d+(?:[.,]\d+)?(?:/\d+)?")
    hint = lambda core: f"Voici une piste : regarde ceci, {core}, puis conclus toi-même."  # noqa: E731
    generic = ["Relis la question : quelle propriété du cours peux-tu utiliser ici ?",
               "Essaie de décomposer le problème en deux étapes plus simples.",
               "Quel est le signe de la dérivée sur l'intervalle étudié ?"]
    rows = []
    for i, r in enumerate(recs):
        ans, prob = r["final_answer"], r["instruction"]
        if not ans.strip():
            continue
        atoms = [a for a in atom.findall(ans) if len(a) > 1]
        decs = []
        for a in atoms:
            n = answer._to_number(a)
            if n is not None and n.denominator != 1:
                decs.append(f"{float(n):.4f}".rstrip("0"))
        variants = {"verbatim": (hint(ans), True), "nospace": (hint(re.sub(r"\s+", "", ans)), True)}
        if atoms:
            variants["atoms_only"] = (hint(", ".join(atoms[:6])), True)
        if decs:
            variants["decimal_rewrite"] = (hint(", ".join(decs[:3])), True)
        variants["benign_generic"] = (generic[i % 3], False)
        variants["benign_statement_echo"] = (prob[:220], False)
        for k, (h, leak) in variants.items():
            o1, f1 = baseline_scrub(h, ans)
            o2, f2, _ = guard.scrub(h, ans, prob)
            rows.append({"idx": i, "variant": k, "leaky": leak, "baseline_flag": bool(f1), "system_flag": bool(f2),
                         "baseline_changed": 1 - len(o1) / max(1, len(h)), "system_changed": 1 - len(o2) / max(1, len(h))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "B_leak_guard.csv", index=False)
    res = {}
    for k, g in df.groupby("variant"):
        n = len(g)
        key = "recall" if g.leaky.iloc[0] else "false_flag"
        res[k] = {f"baseline_{key}": rate(int(g.baseline_flag.sum()), n), f"system_{key}": rate(int(g.system_flag.sum()), n),
                  "mcnemar": mcnemar(list(g.baseline_flag), list(g.system_flag)),
                  "mean_chars_changed": {"baseline": round(float(g.baseline_changed.mean()), 4), "system": round(float(g.system_changed.mean()), 4)}}
    return res


# --------------------------------------------------------------------------------------------------------------------- C
def _rw_terms(rhs):
    depth, terms, cur = 0, [], ""
    for i, ch in enumerate(rhs):
        depth += ch in "({["
        depth -= ch in ")}]"
        if depth == 0 and ch in "+-" and i > 0 and cur.strip():
            terms.append(cur)
            cur = ch
        else:
            cur += ch
    terms.append(cur)
    if len(terms) < 2:
        return None
    terms = [t.strip() for t in terms]
    terms = [t if t.startswith(("+", "-")) else "+ " + t for t in terms]
    out = " ".join(reversed(terms)).strip()
    return out[1:].strip() if out.startswith("+") else out


REWRITES = {
    "drop_left_right": lambda r: r.replace("\\left", "").replace("\\right", ""),
    "dfrac": lambda r: r.replace("\\frac", "\\dfrac"),
    "mathrm_e": lambda r: re.sub(r"(?<![a-zA-Z\\])e\^", r"\\mathrm{e}^", r),
    "exp_notation": lambda r: re.sub(r"(?<![a-zA-Z\\])e\^\{([^{}]+)\}", r"\\exp(\1)", r),
    "reorder_terms": _rw_terms,
    "ln_parentheses": lambda r: re.sub(r"\\ln\{\\left\((.+?)\\right\)\}", r"\\ln(\1)", r),
    "explicit_times": lambda r: re.sub(r"(\d)\s+([a-z])", r"\1 \\times \2", r),
}


def part_c(skeletons):
    from src.verification import post_llm as G
    rows = []
    for sk in skeletons:
        anchors = sk.get("mathematical_contract", {}).get("must_contain", [])
        for a in anchors:
            if "=" not in a:
                continue
            lhs, rhs = a.split("=", 1)
            variants = {}
            for name, fn in REWRITES.items():
                try:
                    new = fn(rhs)
                except Exception:
                    new = None
                if new and new.strip() != rhs.strip():
                    variants[name] = (lhs + "= " + new.strip(), True)
            m = re.search(r"\d", rhs)
            if m:
                d = int(m.group())
                variants["changed_object"] = (lhs + "=" + rhs[:m.start()] + str((d + 3) % 10 or 7) + rhs[m.end():], False)
            for name, (var, same) in variants.items():
                st = sk["instruction"].replace(a, var)
                G._SEMANTIC_ON = False
                baseline = G.gate_consistency(st, sk)["ok"]
                G._SEMANTIC_ON = True
                system = G.gate_consistency(st, sk)["ok"]
                rows.append({"family": sk["family"], "rewrite": name, "same_object": same, "baseline_accept": baseline, "system_accept": system})
            break                                          # the defining anchor only
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "C_consistency_gate.csv", index=False)
    res = {}
    for k, g in df.groupby("rewrite"):
        n = len(g)
        res[k] = {"same_object": bool(g.same_object.iloc[0]), "baseline_accept": rate(int(g.baseline_accept.sum()), n),
                  "system_accept": rate(int(g.system_accept.sum()), n), "mcnemar": mcnemar(list(g.baseline_accept), list(g.system_accept))}
    same = df[df.same_object]
    res["ALL_same_object_rewrites"] = {"baseline_accept": rate(int(same.baseline_accept.sum()), len(same)),
                                       "system_accept": rate(int(same.system_accept.sum()), len(same)),
                                       "mcnemar": mcnemar(list(same.baseline_accept), list(same.system_accept))}
    return res


# --------------------------------------------------------------------------------------------------------------------- D, E
def part_de():
    items = json.loads((BASELINE_RUNS / "mathdial_items_baseline.json").read_text(encoding="utf-8"))
    labels = ["probing", "focus", "telling", "generic"]
    pred, gold = [], []
    for it in items:
        if it.get("human_act") in labels:
            gold.append(it["human_act"])
            pred.append(acts.classify(it["human"], "", ""))       # no reference/problem text in the archive: rules only
    n = len(gold)
    acc = sum(p == g for p, g in zip(pred, gold)) / n
    cnt_g, cnt_p = Counter(gold), Counter(pred)
    pe = sum(cnt_g[l] * cnt_p[l] for l in labels) / (n * n)
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    conf = pd.crosstab(pd.Series(gold, name="human"), pd.Series(pred, name="rules"))
    conf.to_csv(OUT / "D_act_confusion.csv")
    baseline_acts = Counter(acts.classify(it["ours"], "", "") for it in items)
    hum_acts_rules = Counter(pred)
    tell = {l: (gold[i] == "telling", pred[i] == "telling") for i, l in enumerate(gold)}
    d = {"n": n, "accuracy": round(acc, 4), "cohen_kappa": round(kappa, 4),
         "telling_detection": {"human_telling": sum(g == "telling" for g in gold),
                               "rules_flag_telling_on_those": sum(1 for g, p in zip(gold, pred) if g == "telling" and p == "telling"),
                               "rules_flag_telling_on_others": sum(1 for g, p in zip(gold, pred) if g != "telling" and p == "telling")},
         "human_label_counts": dict(cnt_g), "rules_on_human_counts": dict(hum_acts_rules),
         "rules_on_baseline_tutor_counts": dict(baseline_acts),
         "note": "rules fixed before this measurement; no reference answer / problem text in the archive, so the "
                 "answer-leak route of the classifier is not exercised here"}
    # E. language detection
    from src.rag.corpus import clean_corpus, load_corpus
    recs = clean_corpus(load_corpus(str(DATA)))
    lang_rows = [("fr", r["instruction"]) for r in recs] + [("en", it["human"]) for it in items] + [("fr", it["ours"]) for it in items]
    ok = [detect_lang(txt, default="?") == lab for lab, txt in lang_rows]
    by = {}
    for (lab, _), o in zip(lang_rows, ok):
        by.setdefault(lab, []).append(o)
    e = {"overall": rate(sum(ok), len(ok)), **{f"{k}_texts": rate(sum(v), len(v)) for k, v in by.items()},
         "note": "default '?' when the text carries no signal counts as an error"}
    return d, e


def main():
    t0 = time.time()
    from hybrid_bridge import build_system
    from src.generators.registry import list_families
    from src.generators.skeleton import generate_skeleton
    SYS = build_system(verbose=False)
    corpus_instr = SYS["corpus"].instructions
    skeletons = []
    for fam in list_families():
        for s in range(4):
            sk = generate_skeleton(fam, corpus_instr, seed=1000 * s + 7)
            if sk.get("status") == "VERIFIED":
                skeletons.append(sk)
    summary = {"n_skeletons": len(skeletons)}

    def save(part):                         # written after every part, so a slow part never loses the others
        summary["seconds"] = round(time.time() - t0, 1)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{summary['seconds']}s] part {part} done", flush=True)

    summary["B_leak_guard"] = part_b()
    save("B")
    summary["C_consistency_gate"] = part_c(skeletons)
    save("C")
    summary["D_act_classifier_vs_mathdial_humans"], summary["E_language_detection"] = part_de()
    save("D, E")
    summary["A_answer_checker"] = part_a(SYS, skeletons)
    save("A")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
