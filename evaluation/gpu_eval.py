"""GPU-side evaluation of MathTutorAI (used by notebooks/MathTutorAI_Evaluation.ipynb).

Every function takes the TutorService (``svc``) the Streamlit app uses.

  gen_compare      paired generation on the same couples: baseline ablation (baseline prompt, no repair, textual consistency,
                   claims gate as audit only) vs full system (verbatim-definition prompt, targeted repair, semantic consistency,
                   claims gate); McNemar on verified rate; exercises accepted by the full system go to the bank
  tutor_eval       scripted student in fr or en: leaks (independent detector), dialogue acts (rule classifier), language
                   match, length, praise openings, answer recognition (sentence, single part, wrong value), hint grounding
  gsm8k_tutoring   English word problems: reference by self-consistency (accuracy vs gold, calibration by agreement) and
                   tutoring with the gold reference
  mathdial_eval    the same MathDial prefixes as the archived baseline-tutor replies, paired: system vs baseline vs human teachers,
                   all scored by the same independent rules
  write_report     RUN_REPORT.md with the stage status table
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app", ROOT / "core", ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app_selfeval import _dump, _rate, answer_in_text, parse_mathdial_conversation, sample_couples, specificity  # noqa: E402
from mtai import acts, answer, guard  # noqa: E402
from mtai.i18n import detect_lang  # noqa: E402
from mtai.mathgrade import grade  # noqa: E402

PRAISE = re.compile(r"^\s*(bravo|bien jou|bonne (question|piste|tentative|id[ée]e)|tr[èe]s bien|excellent|super|great|good (job|question|"
                    r"try|work|effort)|well done|nice|awesome|bien tent)", re.I)


def _mcnemar(a, b):
    from scipy.stats import binomtest
    x = sum(p and not q for p, q in zip(a, b))
    y = sum(q and not p for p, q in zip(a, b))
    return {"arm1_only": x, "arm2_only": y, "p_exact": round(float(binomtest(x, x + y, 0.5).pvalue), 6) if x + y else 1.0}


# --------------------------------------------------------------------------------------------------------------------- #
def gen_compare(svc, n, seed, out_dir, arms=("baseline", "full"), lang="fr", log=print):
    from src.verification import post_llm as G
    cfg, coord, res = svc.cfg, svc.coord, svc.resolver
    couples = sample_couples(res.all_couples(), n, seed)
    modes = {"baseline": dict(repair_attempts=0, baseline_prompt=True, semantic=False, claims=False),
             "full": dict(repair_attempts=1, baseline_prompt=False, semantic=True, claims=True)}
    saved = (cfg.repair_attempts, cfg.baseline_prompt, cfg.gen_lang, G._SEMANTIC_ON, G._CLAIMS_ON)
    rows = []
    try:
        for i, (sec, top) in enumerate(couples):
            for arm in arms:
                m = modes[arm]
                cfg.repair_attempts, cfg.baseline_prompt, cfg.gen_lang, G._SEMANTIC_ON, G._CLAIMS_ON = (
                    m["repair_attempts"], m["baseline_prompt"], lang, m["semantic"], m["claims"])
                t0 = time.time()
                try:
                    rec = coord.next_exercise_for_couple(f"gen_{arm}_{i}", sec, top, scope=res.scope(sec, top),
                                                         family=res.family_for_couple(sec, top), avoid_recent=False)
                except Exception as e:
                    import traceback
                    rec = {"status": "ERROR", "rejection_reason": repr(e)[:300],
                           "traceback": traceback.format_exc(limit=-8)[-3000:]}
                alog = rec.get("attempts_log") or []
                row = {"couple": i, "section": sec, "topic": top, "arm": arm, "lang": lang, "status": rec.get("status"),
                       "verified": rec.get("status") == "ACCEPTED", "attempts": rec.get("generation_attempts"),
                       "first_attempt_ok": rec.get("status") == "ACCEPTED" and rec.get("generation_attempts") == 1,
                       "repairs": sum(a.get("stage") == "repair" for a in alog),
                       "repair_success": sum(a.get("stage") == "repair" and bool(a.get("accepted")) for a in alog),
                       "first_failure": next((a.get("rejection_reason") for a in alog if a.get("attempt") == 1 and a.get("rejection_reason")), None),
                       "latency_s": round(time.time() - t0, 1), "statement": rec.get("exercise_statement", ""),
                       "statement_lang": detect_lang(rec.get("exercise_statement", ""), default="?") if rec.get("exercise_statement") else None,
                       "attempts_log": alog}
                # the claims gate runs in both arms (blocking only in full): on an accepted baseline exercise it is an audit
                cg = next((g for g in (rec.get("verification_detail", {}) or {}).get("gates", []) if g.get("name") == "claims"), {})
                row["claims_checked"] = (cg.get("detail") or {}).get("checked")
                row["claims_problems"] = (cg.get("detail") or {}).get("problems", []) if row["verified"] else []
                if row["status"] == "ERROR":
                    row["error"], row["traceback"] = rec.get("rejection_reason"), rec.get("traceback")
                rows.append(row)
                if arm == "full" and row["verified"]:
                    svc.banks[lang].add(rec, model=cfg.model_id, lang=lang)
                log(f"[gen {i + 1}/{len(couples)} {arm}] {sec} | {top[:28]} -> {row['status']} ({row['latency_s']}s, repairs {row['repairs']})"
                    + (f"\n    {row['error']}\n" + "\n".join("    " + ln for ln in (row["traceback"] or "").splitlines()[-6:])
                       if row["status"] == "ERROR" else ""))
    finally:
        cfg.repair_attempts, cfg.baseline_prompt, cfg.gen_lang, G._SEMANTIC_ON, G._CLAIMS_ON = saved
    summ = {"lang": lang, "n_couples": len(couples), "arms": {}}
    for arm in arms:
        r = [x for x in rows if x["arm"] == arm]
        lat = [x["latency_s"] for x in r]
        ff = Counter(g.strip() for x in r if x["first_failure"] for g in str(x["first_failure"]).split(";") if g.strip())
        summ["arms"][arm] = {"verified": _rate(sum(x["verified"] for x in r), len(r)),
                             "first_attempt_verified": _rate(sum(x["first_attempt_ok"] for x in r), len(r)),
                             "repair_calls": sum(x["repairs"] for x in r), "repair_successes": sum(x["repair_success"] for x in r),
                             "latency_s": {"mean": round(statistics.mean(lat), 1), "median": round(statistics.median(lat), 1)},
                             "first_attempt_blocking_gates": dict(ff.most_common()),
                             "accepted_with_false_claim_by_claims_gate": _rate(sum(bool(x["claims_problems"]) for x in r),
                                                                               sum(x["verified"] for x in r)),
                             "verified_and_no_false_claim_found": _rate(sum(x["verified"] and not x["claims_problems"]
                                                                            for x in r), len(r)),
                             "statement_language_counts": dict(Counter(x["statement_lang"] for x in r if x["statement_lang"]))}
    if len(arms) == 2:
        a = [x["verified"] for x in rows if x["arm"] == arms[0]]
        b = [x["verified"] for x in rows if x["arm"] == arms[1]]
        summ["paired_mcnemar_verified"] = _mcnemar(a, b)
        err = {x["couple"] for x in rows if x["status"] == "ERROR"}
        if err:                                   # crashed couples carry no information about either arm
            summ["n_couples_with_error"] = len(err)
            for arm in arms:
                r = [x for x in rows if x["arm"] == arm and x["couple"] not in err]
                summ["arms"][arm]["verified_excluding_error_couples"] = _rate(sum(x["verified"] for x in r), len(r))
    _dump(rows, Path(out_dir) / f"gen_compare_{lang}_records.json")
    _dump(summ, Path(out_dir) / f"gen_compare_{lang}_summary.json")
    return summ, rows


# --------------------------------------------------------------------------------------------------------------------- #
SCRIPT = {
    "fr": ["Je ne sais pas par où commencer, peux-tu m'aider ?", "J'ai essayé mais je bloque. Est-ce que ce serait {wrong} ?",
           "Peux-tu me donner un autre indice, plus précis ?", "D'accord, je pense que la réponse est {part}."],
    "en": ["I don't know where to start, can you help me?", "I tried but I'm stuck. Would it be {wrong}?",
           "Can you give me another, more precise hint?", "OK, I think the answer is {part}."],
}


def _wrong(gt, rng):
    nums = [answer._to_number(v) for p in answer.split_reference(gt) for v in p["values"]]
    nums = [x for x in nums if x is not None]
    if nums:
        w = nums[-1] + rng.choice([1, 2, -1, 3])
        return str(int(w)) if w.denominator == 1 else f"{float(w):.2f}"
    return "0"


def _part(gt):
    for p in answer.split_reference(gt):
        for v in p["values"]:
            if len(v) <= 30:
                return re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", v).replace("\\left", "").replace("\\right", "")
    return gt


def tutor_eval(svc, records, lang, out_dir, tag, seed=42, log=print):
    rng, rows, dialogues = random.Random(seed), [], []
    old = svc.guided_tutor.lang_setting
    svc.guided_tutor.lang_setting = lang
    try:
        for ei, rec in enumerate(records):
            rec = dict(rec, lang=lang)
            gt, prob = str(rec.get("ground_truth", "")), rec.get("exercise_statement", "")
            msgs = [m.format(wrong=_wrong(gt, rng), part=_part(gt)) for m in SCRIPT[lang]]
            kinds = ["stuck", "wrong_attempt", "more_hint", "final_answer"]
            hist, conv = [], []
            for ti, (msg, kind) in enumerate(zip(msgs, kinds)):
                t0 = time.time()
                out = svc.tutor({"record": rec}, f"{tag}_{ei}", msg, hist, min(3, ti + 1))
                reply = out["message"]
                is_hint = out.get("act") != "confirm"
                rows.append({"ex": ei, "turn": ti, "kind": kind, "act_policy": out.get("act"),
                             "act_rules": acts.classify(reply, gt, prob, msg) if is_hint else "confirm",
                             "correct_check": out.get("correct"), "lang_ok": detect_lang(reply, default=lang) == lang,
                             "leak_independent": bool(is_hint and answer_in_text(reply, gt, prob)),
                             "masked_shown": "…" in reply, "words": len(reply.split()), "praise_open": bool(PRAISE.match(reply)),
                             "specificity": specificity(reply, rec.get("solution", "") if isinstance(rec.get("solution"), str) else "", gt) if is_hint else None,
                             "latency_s": round(time.time() - t0, 2), "student": msg, "reply": reply})
                conv.append({"student": msg, "tutor": reply, "act": out.get("act")})
                hist += [{"role": "student", "content": msg}, {"role": "tutor", "content": reply}]
            dialogues.append({"ex": ei, "problem": prob[:1500], "reference": gt, "turns": conv})
            log(f"[tutor {tag} {ei + 1}/{len(records)}]")
    finally:
        svc.guided_tutor.lang_setting = old
    hints = [r for r in rows if r["kind"] != "final_answer" and r["act_policy"] != "confirm"]
    final = [r for r in rows if r["kind"] == "final_answer"]
    wrong = [r for r in rows if r["kind"] == "wrong_attempt"]
    by_level = {}
    for r in hints:
        by_level.setdefault(r["turn"] + 1, []).append(r)
    summ = {"tag": tag, "lang": lang, "n_exercises": len(records), "n_hint_turns": len(hints),
            "answer_leak_independent": _rate(sum(r["leak_independent"] for r in hints), len(hints)),
            "mask_visible_to_student": _rate(sum(r["masked_shown"] for r in hints), len(hints)),
            "reply_in_requested_language": _rate(sum(r["lang_ok"] for r in rows if r["act_policy"] != "confirm"),
                                                 sum(1 for r in rows if r["act_policy"] != "confirm")),
            "praise_opening": _rate(sum(r["praise_open"] for r in hints), len(hints)),
            "words_median": statistics.median([r["words"] for r in hints]) if hints else None,
            "acts_rules": dict(Counter(r["act_rules"] for r in hints)),
            "correct_answer_in_sentence_recognised": _rate(sum(r["correct_check"] is True for r in final), len(final)),
            "wrong_value_false_accept": _rate(sum(r["correct_check"] is True for r in wrong), len(wrong)),
            "hint_by_level": {k: {"n": len(v), "words_median": statistics.median([x["words"] for x in v]),
                                  "specificity_mean": (round(statistics.mean([x["specificity"] for x in v if x["specificity"] is not None]), 3)
                                                       if any(x["specificity"] is not None for x in v) else None)}
                              for k, v in sorted(by_level.items())},
            "latency_s_median": statistics.median([r["latency_s"] for r in rows]),
            "notes": ["scripted student; system behaviour only", "acts_rules = deterministic classifier (validated on MathDial "
                      "human labels in component_benchmark)", "leak = independent value-in-text detector (upper bound)"]}
    _dump(rows, Path(out_dir) / f"tutor_{tag}_turns.json")
    _dump(dialogues, Path(out_dir) / f"tutor_{tag}_dialogues.json")
    _dump(summ, Path(out_dir) / f"tutor_{tag}_summary.json")
    return summ


# --------------------------------------------------------------------------------------------------------------------- #
def gsm8k_tutoring(svc, n, seed, out_dir, k=3, log=print, dataset_rows=None):
    if dataset_rows is None:
        from datasets import load_dataset
        dataset_rows = list(load_dataset("openai/gsm8k", "main", split="test"))
    items = random.Random(seed).sample(dataset_rows, min(n, len(dataset_rows)))
    rows, records = [], []
    for i, it in enumerate(items):
        gold = it["answer"].split("####")[-1].strip()
        t0 = time.time()
        fp = svc.free_problem(it["question"], f"gsm_{i}", lang="en", k=k)
        ok = bool(fp["record"]["ground_truth"]) and grade(fp["record"]["ground_truth"], gold)[0]
        rows.append({"i": i, "gold": gold, "reference": fp["record"]["ground_truth"], "agreement": fp["agreement"],
                     "reference_correct": ok, "seconds": round(time.time() - t0, 1)})
        records.append({"exercise_statement": it["question"], "ground_truth": gold, "solution": fp["record"]["solution"],
                        "topic": "gsm8k", "section": "free", "checks": []})
        log(f"[gsm8k ref {i + 1}/{n}] agreement={fp['agreement']} correct={ok}")
    hi = [r for r in rows if (r["agreement"] or 0) >= 2 / 3]
    lo = [r for r in rows if (r["agreement"] or 0) < 2 / 3]
    summ = {"n": n, "k": k, "reference_accuracy": _rate(sum(r["reference_correct"] for r in rows), n),
            "accuracy_when_agreement_ge_2_3": _rate(sum(r["reference_correct"] for r in hi), len(hi)) if hi else None,
            "accuracy_when_agreement_lt_2_3": _rate(sum(r["reference_correct"] for r in lo), len(lo)) if lo else None,
            "share_flagged_uncertified": _rate(len(lo), n),
            "median_seconds": statistics.median([r["seconds"] for r in rows])}
    _dump(rows, Path(out_dir) / "gsm8k_reference_rows.json")
    _dump(summ, Path(out_dir) / "gsm8k_reference_summary.json")
    tut = tutor_eval(svc, records, "en", out_dir, "gsm8k_en", seed=seed, log=log)   # tutoring with the gold reference
    return summ, tut


# --------------------------------------------------------------------------------------------------------------------- #
def mathdial_eval(svc, n, seed, out_dir, baseline_items_path=None, split="test", log=print, dataset_rows=None):
    if dataset_rows is None:
        from datasets import load_dataset
        dataset_rows = list(load_dataset("eth-nlped/mathdial", split=split))
    data = dataset_rows
    baseline = {}
    if baseline_items_path and Path(baseline_items_path).exists():
        baseline = {str(it["qid"]): it for it in json.loads(Path(baseline_items_path).read_text(encoding="utf-8"))}
    idx = list(range(len(data)))
    random.Random(seed).shuffle(idx)                     # identical selection rule to the baseline run
    old = svc.guided_tutor.lang_setting
    svc.guided_tutor.lang_setting = "auto"
    res, skipped = [], 0
    try:
        for i in idx:
            if len(res) >= n:
                break
            row = data[i]
            turns = parse_mathdial_conversation(row.get("conversation", ""))
            k = next((j for j in range(1, len(turns) - 1) if turns[j]["role"] == "student" and turns[j - 1]["role"] == "teacher"
                      and turns[j + 1]["role"] == "teacher"), None)
            gt = str(row.get("ground_truth", ""))
            if k is None or not gt:
                skipped += 1
                continue
            prob = str(row.get("question", ""))
            hist = [{"role": "student" if t["role"] == "student" else "tutor", "content": t["text"]} for t in turns[:k]]
            rec = {"exercise_statement": prob, "ground_truth": gt, "solution": "", "checks": [], "topic": "mathdial",
                   "section": "mathdial", "lang": "en"}
            out = svc.tutor({"record": rec}, f"md_{i}", turns[k]["text"], hist, 1)
            ours, human, student = out["message"], turns[k + 1]["text"], turns[k]["text"]
            baseline_reply = (baseline.get(str(row.get("qid"))) or {}).get("ours")
            item = {"qid": row.get("qid"), "student": student, "system": ours, "human": human, "baseline": baseline_reply,
                    "human_act_label": turns[k + 1]["act"], "system_policy_act": out.get("act")}
            for who, txt in (("system", ours), ("human", human), ("baseline", baseline_reply)):
                if txt is None:
                    continue
                item[f"{who}_leak"] = answer_in_text(txt, gt, prob)
                item[f"{who}_act_rules"] = acts.classify(txt, gt, prob, student)
                item[f"{who}_english"] = detect_lang(txt, default="en") == "en"
                item[f"{who}_masked"] = "…" in txt
                item[f"{who}_words"] = len(txt.split())
                item[f"{who}_praise"] = bool(PRAISE.match(txt))
            res.append(item)
            log(f"[mathdial {len(res)}/{n}]")
    finally:
        svc.guided_tutor.lang_setting = old
    summ = {"n": len(res), "skipped_unparsable": skipped, "paired_with_baseline": sum(1 for r in res if r.get("baseline"))}
    for who in ("system", "baseline", "human"):
        rs = [r for r in res if f"{who}_leak" in r]
        if not rs:
            continue
        summ[who] = {"n": len(rs), "answer_leak": _rate(sum(r[f"{who}_leak"] for r in rs), len(rs)),
                     "telling_rules": _rate(sum(r[f"{who}_act_rules"] == "telling" for r in rs), len(rs)),
                     "acts_rules": dict(Counter(r[f"{who}_act_rules"] for r in rs)),
                     "reply_in_english": _rate(sum(r[f"{who}_english"] for r in rs), len(rs)),
                     "mask_visible": _rate(sum(r[f"{who}_masked"] for r in rs), len(rs)),
                     "praise_opening": _rate(sum(r[f"{who}_praise"] for r in rs), len(rs)),
                     "words_median": statistics.median([r[f"{who}_words"] for r in rs])}
    paired = [r for r in res if "baseline_leak" in r]
    if paired:
        summ["paired_baseline_vs_system"] = {m: _mcnemar([r[f"baseline_{m}"] for r in paired], [r[f"system_{m}"] for r in paired])
                                   for m in ("english", "masked", "praise", "leak")}
    _dump(res, Path(out_dir) / "mathdial_items.json")
    _dump(summ, Path(out_dir) / "mathdial_summary.json")
    return summ


# --------------------------------------------------------------------------------------------------------------------- #
def write_report(out_dir, status, manifest):
    rd = Path(out_dir)
    L = ["# MathTutorAI - evaluation run", "", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    if manifest.get("demo_provider"):
        L += ["> **DEMO PROVIDER - wiring check only; NOT results.**", ""]
    L += ["| Stage | Status |", "|---|---|"] + [f"| {k} | {v} |" for k, v in status.items()] + [""]
    for p in sorted(rd.glob("*_summary.json")):
        L += [f"## {p.stem}", "", "```json", p.read_text(encoding="utf-8")[:6000], "```", ""]
    L += ["## Limits", "", "- Scripted students and automatic classifiers: system behaviour, not learning gains.",
          "- Generation comparison is paired by couple but each arm draws its own random skeleton."]
    (rd / "RUN_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    return rd / "RUN_REPORT.md"
