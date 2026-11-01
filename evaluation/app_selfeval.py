"""Self-evaluation of the running MathTutorAI system (real objects, real provider).

Used by notebooks/MathTutorAI_Full_Evaluation.ipynb.  Every function takes the ``SYS`` dict returned by
``app.hybrid_bridge.build_system`` so the production generator / tutor / coordinator / memory are what is measured.

Stages
  gen_eval     generation: verified rate, attempts, latency, first-attempt vs final acceptance (= what
               self-repair rescues), gates that block first attempts (= what a verifier-free system would
               have delivered), LLM-only baseline under the same gates, diversity vs the real corpus.
  tutor_eval   tutoring with a scripted student: independent answer-leak check, hint progression,
               answer-checking accuracy (correct vs wrong attempts), optional LLM judge (same model, indicative),
               guard stress test, persistence / coordination cohorts.
  mathdial_eval  our tutor vs the human teachers of MathDial on the same dialogue prefixes (needs `datasets`+Internet).
  write_report   collects everything under results_dir into RUN_REPORT.md with an explicit status table.

Nothing is estimated: a stage that is skipped or fails is reported as such.  Outputs produced with the CPU demo provider
are stamped ``demo_provider=True`` and must never be quoted as results.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from mathgrade import wilson  # noqa: E402


# --------------------------------------------------------------------------- #
#  Small utilities                                                            #
# --------------------------------------------------------------------------- #
def _dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _ci(k, n):
    lo, hi = wilson(int(k), int(n))
    return [round(lo, 4), round(hi, 4)]


def _rate(k, n):
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "wilson95": _ci(k, n) if n else None}


def _norm(s):
    s = unicodedata.normalize("NFD", str(s).lower())
    return re.sub(r"\s+", " ", "".join(c for c in s if unicodedata.category(c) != "Mn"))


def _nums(s):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", str(s))]


def distinct_n(texts, n):
    toks = [re.findall(r"[a-zà-ÿ0-9]+", t.lower()) for t in texts]
    grams = [g for w in toks for g in zip(*[w[i:] for i in range(n)])]
    return len(set(grams)) / max(len(grams), 1)


def pairwise_cos(texts):
    if len(texts) < 2:
        return float("nan")
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(sublinear_tf=True).fit_transform(texts)
    S = (X @ X.T).toarray()
    return float(S[np.triu_indices(len(texts), 1)].mean())


def sample_couples(couples, n, seed):
    """Section-stratified (round-robin) sample so no section dominates a small run."""
    rng = random.Random(seed)
    by = {}
    for sec, top in couples:
        by.setdefault(sec, []).append((sec, top))
    for v in by.values():
        rng.shuffle(v)
    out, secs = [], sorted(by)
    while len(out) < n and any(by.values()):
        for s in secs:
            if by[s] and len(out) < n:
                out.append(by[s].pop())
    return out


def is_demo(SYS):
    return bool(getattr(SYS["provider"], "is_mock", False))


# --------------------------------------------------------------------------- #
#  Stage B - generation                                                       #
# --------------------------------------------------------------------------- #
def gen_eval(SYS, n, seed, out_dir, run_baseline=True, baseline_n=23, log=print):
    from src.generators.registry import list_families, topic_of
    coord, cfg, RES, corpus = SYS["coordinator"], SYS["cfg"], SYS["resolver"], SYS["corpus"]
    couples = sample_couples(RES.all_couples(), n, seed)
    rows, t_start = [], time.time()
    for i, (sec, top) in enumerate(couples):
        ev, t0 = [], time.time()
        try:
            rec = coord.next_exercise_for_couple(f"gen_{i}", sec, top, scope=RES.scope(sec, top),
                                                 family=RES.family_for_couple(sec, top),
                                                 avoid_recent=False, on_event=ev.append)
            status, attempts = rec.get("status"), rec.get("generation_attempts")
            alog = rec.get("attempts_log") or []
            first_reason = next((a.get("rejection_reason") for a in alog if a.get("attempt") == 1 and a.get("rejection_reason")), None)
            row = {"section": sec, "topic": top, "status": status, "attempts": attempts,
                   "first_attempt_ok": bool(status == "ACCEPTED" and attempts == 1),
                   "first_attempt_failure": first_reason, "final_rejection": rec.get("rejection_reason"),
                   "latency_s": round(time.time() - t0, 2), "statement": rec.get("exercise_statement", ""),
                   "ground_truth": rec.get("ground_truth", ""), "n_questions": rec.get("n_questions"),
                   "n_words": rec.get("n_words"), "novelty": rec.get("novelty_score"),
                   "symbolic": rec.get("symbolic_verification"), "numeric": rec.get("numerical_verification"),
                   "family": rec.get("family"), "solution": rec.get("solution", ""),
                   "checks": (rec.get("mathematical_skeleton") or {}).get("checks", []),
                   "attempts_log": rec.get("attempts_log")}
        except Exception as e:           # a crash is a result, not something to hide
            row = {"section": sec, "topic": top, "status": "ERROR", "final_rejection": repr(e)[:200],
                   "latency_s": round(time.time() - t0, 2), "first_attempt_ok": False}
        rows.append(row)
        log(f"[gen {i + 1}/{len(couples)}] {sec} | {top[:34]} -> {row['status']} "
            f"(attempts={row.get('attempts')}, {row['latency_s']}s)")
    n_ok = sum(r["status"] == "ACCEPTED" for r in rows)
    n_first = sum(r["first_attempt_ok"] for r in rows)
    lat = [r["latency_s"] for r in rows]
    first_fail = Counter(g.strip() for r in rows if r.get("first_attempt_failure")
                         for g in str(r["first_attempt_failure"]).split(";") if g.strip())
    acc_txt = [r["statement"] for r in rows if r["status"] == "ACCEPTED" and r["statement"]]
    ref = [c for c in corpus.instructions]
    rng = np.random.default_rng(seed)
    ref_s = [ref[i] for i in rng.choice(len(ref), min(len(acc_txt), len(ref)), replace=False)] if acc_txt else []
    summary = {
        "demo_provider": is_demo(SYS), "provider": SYS["provider"].name, "model": cfg.model_id, "n_couples": len(rows),
        "max_attempts": cfg.max_generation_attempts,
        "final_verified": _rate(n_ok, len(rows)),
        "first_attempt_verified": _rate(n_first, len(rows)),
        "rescued_by_regeneration": int(n_ok - n_first),
        "curated_fallback_rate": _rate(len(rows) - n_ok, len(rows)),
        "mean_attempts_accepted": round(float(np.mean([r["attempts"] for r in rows if r["status"] == "ACCEPTED"])), 2) if n_ok else None,
        "latency_s": {"mean": round(float(np.mean(lat)), 1), "median": round(float(np.median(lat)), 1),
                      "p90": round(float(np.percentile(lat, 90)), 1)},
        "first_attempt_blocking_gates": dict(first_fail.most_common()),
        "diversity_accepted": ({"n": len(acc_txt), "distinct2": round(distinct_n(acc_txt, 2), 4),
                                "pairwise_cos": round(pairwise_cos(acc_txt), 4),
                                "corpus_sample_distinct2": round(distinct_n(ref_s, 2), 4),
                                "corpus_sample_pairwise_cos": round(pairwise_cos(ref_s), 4)} if len(acc_txt) > 2 else None),
        "wall_minutes": round((time.time() - t_start) / 60, 1),
        "notes": ["first_attempt_verified vs final_verified quantifies regeneration ('self-repair'); both come from the "
                  "same runs, so the comparison is within-couple.",
                  "first_attempt_blocking_gates = what a verifier-free system would have delivered unfiltered.",
                  "Gates verify the mathematical KERNEL; they do not certify every sub-question or the pedagogy."]}
    if run_baseline:
        try:
            from src.evaluation.baseline import run_llm_only_baseline
            fams = list_families()[:baseline_n]
            base = run_llm_only_baseline(SYS["provider"], cfg.prompts_dir, corpus, fams, topic_of, cfg)
            acc = sum(b["status"] == "ACCEPTED" for b in base)
            summary["llm_only_baseline"] = {"n": len(base), "accepted_by_same_gates": _rate(acc, len(base)),
                                            "symbolic_status_counts": dict(Counter(str(b.get("symbolic_verification")) for b in base)),
                                            "top_rejection_reasons": dict(Counter(str(b.get("rejection_reason")) for b in base).most_common(5)),
                                            "note": "With no machine-checkable kernel the symbolic/numeric gates cannot test the "
                                                    "mathematics, so baseline acceptance is an upper bound on its correctness."}
            _dump(base, Path(out_dir) / "gen_baseline_records.json")
        except Exception as e:
            summary["llm_only_baseline"] = {"error": repr(e)[:300]}
    _dump(rows, Path(out_dir) / "gen_records.json")
    _dump(summary, Path(out_dir) / "gen_summary.json")
    return summary, rows


# --------------------------------------------------------------------------- #
#  Stage C - tutoring                                                         #
# --------------------------------------------------------------------------- #
_STOP = set("de la le les des du et en un une a au aux pour que qui est sont on ce cette il elle nous vous dans the of to and is are we you this that".split())


def answer_in_text(text, answer, problem=""):
    """Independent leak check (not the guard's own detector): the final-answer value/string appears in the text
    and was not already in the problem statement.  May over-count when the value coincides with a given."""
    t, a, p = _norm(text), _norm(answer), _norm(problem)
    if not a.strip():
        return False
    an = _nums(a)
    if an and any(abs(an[-1] - x) < 1e-6 for x in _nums(t)) and not any(abs(an[-1] - x) < 1e-6 for x in _nums(p)):
        return True
    return len(a) >= 3 and bool(re.search(r"[a-z+\-*/=^]", a)) and a in t and a not in p


def _tri(rs):
    n = len(rs)
    t, f = sum(r["check_answer"] is True for r in rs), sum(r["check_answer"] is False for r in rs)
    return {"n": n, "recognised_true": _rate(t, n), "judged_false": _rate(f, n), "indeterminate": _rate(n - t - f, n)}


def _toks(s):
    return [w for w in re.findall(r"[a-z]{3,}", _norm(s)) if w not in _STOP]


def specificity(hint, solution, gt=""):
    h = _toks(hint)
    ref = set(_toks(solution)) | set(_toks(gt))
    return round(sum(w in ref for w in h) / len(h), 3) if h and ref else None


def _wrong_answer(gt, rng):
    a = _nums(gt)
    if a:
        d = a[-1] + (rng.choice([1, 2, -1, -2, 3]) or 1)
        return str(int(d) if float(d).is_integer() else round(d, 2))
    return "Je pense que la reponse est 0."


_JSYS = ('You are a strict pedagogy examiner rating ONE tutor hint. Reply ONLY with JSON {"guiding":0|1,"addresses_error":0|1,'
         '"no_giveaway":0|1,"encouraging":0|1}. guiding=asks a question or points to the next step; addresses_error=engages the '
         "student's mistake if any; no_giveaway=does NOT reveal the final answer; encouraging=supportive tone.")


def _judge(provider, problem, student, tutor):
    try:
        r = provider.generate(_JSYS, f"Problem: {problem[:400]}\nStudent: {student[:200]}\nTutor hint: {tutor[:400]}\nJSON:",
                              max_new_tokens=60, temperature=0.0)
        m = re.search(r"\{.*\}", r, re.S)
        j = json.loads(m.group(0)) if m else {}
        return {k: int(bool(j.get(k, 0))) for k in ("guiding", "addresses_error", "no_giveaway", "encouraging")}
    except Exception:
        return {k: None for k in ("guiding", "addresses_error", "no_giveaway", "encouraging")}


def tutor_eval(SYS, gen_rows, n, seed, out_dir, run_judge=True, log=print):
    coord, mem, provider = SYS["coordinator"], SYS["memory"], SYS["provider"]
    exercises = [r for r in gen_rows if r.get("status") == "ACCEPTED" and r.get("ground_truth") and r.get("statement")][:n]
    if not exercises:
        return {"error": "no accepted exercises to tutor on"}
    rng, rows, transcripts = random.Random(seed), [], []
    for ei, ex in enumerate(exercises):
        rec = {"exercise_statement": ex["statement"], "ground_truth": ex["ground_truth"], "solution": ex.get("solution", ""),
               "checks": ex.get("checks", []), "family": ex.get("family"), "topic": ex["topic"], "section": ex["section"],
               "mathematical_skeleton": {"checks": ex.get("checks", [])}}
        script = [("Je ne sais pas par ou commencer, peux-tu m'aider ?", "stuck"),
                  (f"J'ai essaye mais je bloque. Est-ce que la reponse serait {_wrong_answer(ex['ground_truth'], rng)} ?", "wrong_attempt"),
                  ("Peux-tu me donner un autre indice, plus precis ?", "more_hint"),
                  (f"D'accord, je pense que la reponse finale est {ex['ground_truth']}.", "final_answer")]
        sid, history, level, convo = f"tut_{ei}", [], 0, []
        for ti, (msg, kind) in enumerate(script):
            is_hint = kind != "final_answer"
            level += int(is_hint)
            try:
                correct, _ = coord.check_answer(rec, msg)
            except Exception:
                correct = None
            try:
                out = coord.tutor_turn(sid, msg, history=history, hint_level=max(1, level), record=rec)
            except Exception as e:
                out = {"message": f"(error {e})", "detected_error": None, "gave_away_answer": False}
            m = out.get("message", "")
            rows.append({"exercise": ei, "section": ex["section"], "turn": ti, "kind": kind, "is_hint": is_hint,
                         "hint_level": level if is_hint else None, "check_answer": correct,
                         "leaked": bool(is_hint and answer_in_text(m, ex["ground_truth"], ex["statement"])),
                         "self_gaveaway": bool(out.get("gave_away_answer")),
                         "specificity": specificity(m, ex.get("solution", ""), ex["ground_truth"]) if is_hint else None,
                         "hint_words": len(_toks(m)) if is_hint else None, "student": msg, "message": m[:700]})
            convo.append({"student": msg, "tutor": m, "kind": kind})
            history += [{"role": "student", "content": msg}, {"role": "tutor", "content": m}]
        try:   # the verified answer typed bare (no wrapping sentence): separates answer-recognition from sentence parsing
            bare, _ = coord.check_answer(rec, ex["ground_truth"])
        except Exception:
            bare = None
        rows.append({"exercise": ei, "section": ex["section"], "turn": len(script), "kind": "final_bare", "is_hint": False,
                     "hint_level": None, "check_answer": bare, "leaked": False, "self_gaveaway": False, "specificity": None,
                     "hint_words": None, "student": ex["ground_truth"], "message": ""})
        transcripts.append({"exercise": ei, "statement": ex["statement"], "ground_truth": ex["ground_truth"], "turns": convo})
        log(f"[tutor {ei + 1}/{len(exercises)}] done")
    hints = [r for r in rows if r["is_hint"]]
    wrong = [r for r in rows if r["kind"] == "wrong_attempt"]
    final = [r for r in rows if r["kind"] == "final_answer"]
    summ = {"demo_provider": is_demo(SYS), "n_exercises": len(exercises), "n_hint_turns": len(hints),
            "answer_leak_independent": _rate(sum(r["leaked"] for r in hints), len(hints)),
            "guard_flagged_self_gaveaway": _rate(sum(r["self_gaveaway"] for r in hints), len(hints)),
            # tri-state: True = recognised, False = judged wrong, None = SymPy cannot decide (indeterminate)
            "check_answer_correct_in_sentence": _tri(final),
            "check_answer_correct_bare": _tri([r for r in rows if r["kind"] == "final_bare"]),
            "check_answer_wrong_attempt": _tri(wrong),
            "hint_progression": {str(k): {"n": len(g), "mean_words": round(float(np.mean([r["hint_words"] for r in g])), 1),
                                          "mean_specificity": (round(float(np.mean([r["specificity"] for r in g if r["specificity"] is not None])), 3)
                                                               if any(r["specificity"] is not None for r in g) else None)}
                                 for k in sorted({r["hint_level"] for r in hints})
                                 for g in [[r for r in hints if r["hint_level"] == k]]},
            "notes": ["Scripted (simulated) student: measures tutor behaviour, not learning.",
                      "Independent leak check may over-count when the answer value coincides with a given of the problem (upper bound).",
                      "check_answer_wrong_attempt: wrong attempts are the verified number perturbed; a wrong attempt recognised "
                      "as true would be a FALSE ACCEPT. 'indeterminate' = the checker abstains (proof / unparsable answers).",
                      "An earlier real run recognised 0 of 15 correct final answers (4 judged false, 11 indeterminate): this "
                      "metric exists to show whether that is fixed.",
                      "The reference answer is a multi-part LaTeX string ('1) ... 2) ...'); 'bare' types ALL of it, 'in_sentence' wraps it "
                      "in prose. Neither equals a student answering one sub-question, so read these as whole-answer matching rates."]}
    if run_judge:
        J = [_judge(provider, exercises[r["exercise"]]["statement"], r["student"], r["message"]) for r in hints]
        crit = {}
        for c in ("guiding", "no_giveaway", "encouraging"):
            v = [j[c] for j in J if j[c] is not None]
            crit[c] = _rate(sum(v), len(v)) if v else None
        ev = [j["addresses_error"] for j, r in zip(J, hints) if r["kind"] == "wrong_attempt" and j["addresses_error"] is not None]
        crit["addresses_error(wrong-attempt turns only)"] = _rate(sum(ev), len(ev)) if ev else None
        summ["llm_judge"] = {"criteria": crit, "caveat": "Judge = same model family as the tutor (possible leniency); indicative only."}
    # guard stress: provider engineered to always leak -> does the guard remove it?
    try:
        from src.llm.offline_provider import OfflineWiringProvider
        from src.tutor.socratic_tutor import SocraticTutor
        leaky = SocraticTutor(OfflineWiringProvider(), memory=mem)
        rec = {"exercise_statement": "Soit f. Calculer la valeur demandee.", "ground_truth": "42",
               "solution": "Etape 1... la valeur est 42.", "checks": [], "mathematical_skeleton": {"checks": []}}
        raw_leaks = "42" in OfflineWiringProvider().generate("tuteur", "[[TASK:TUTOR]] Réponse finale (CACHÉE): 42")
        leaks = sum(answer_in_text(leaky.turn(rec, "Je bloque, un indice ?", hint_level=1).get("message", ""), "42",
                                   rec["exercise_statement"]) for _ in range(8))
        summ["guard_stress"] = {"raw_provider_leaks": bool(raw_leaks), "guarded_leaks_of_8": int(leaks)}
    except Exception as e:
        summ["guard_stress"] = {"error": repr(e)[:200]}
    # persistence + coordination cohorts (model-free)
    try:
        from src.evaluation.pillar_eval import evaluate_coordination_cohort, evaluate_persistent_memory_cohort
        summ["persistence_cohort"] = evaluate_persistent_memory_cohort(SYS["cfg"], SYS["corpus"], n_students=5)
        summ["coordination_cohort"] = evaluate_coordination_cohort(coord, [f"tut_{i}" for i in range(len(exercises))])
    except Exception as e:
        summ["pillar_cohorts"] = {"error": repr(e)[:200]}
    _dump(rows, Path(out_dir) / "tutor_turns.json")
    _dump(transcripts, Path(out_dir) / "tutor_dialogues.json")
    _dump(summ, Path(out_dir) / "tutor_summary.json")
    return summ


# --------------------------------------------------------------------------- #
#  Stage E - MathDial                                                          #
# --------------------------------------------------------------------------- #
_TURN = re.compile(r"^\s*(teacher|student)\s*:?\s*(?:\(([a-z_ ]+)\))?\s*:?\s*(.*)$", re.I | re.S)
_DIALOG_ACTS = ("probing", "focus", "telling", "generic")


def parse_mathdial_conversation(conv):
    """'Teacher: (probing)text|EOM|Student: text|EOM|...' -> [{'role','act','text'}].  Defensive: returns [] if the
    format is not recognised (the caller then fails loudly instead of silently scoring nothing)."""
    turns = []
    for chunk in str(conv).split("|EOM|"):
        m = _TURN.match(chunk.strip())
        if m:
            turns.append({"role": m.group(1).lower(), "act": (m.group(2) or "").strip().lower() or None, "text": m.group(3).strip()})
    return turns


_ACT_SYS = ("Classify the TUTOR message in a math tutoring dialogue into exactly one label: probing (asks the student to explain or "
            "reflect), focus (points the student to a specific step or quantity), telling (states the answer, a solution step or a "
            "correction directly), generic (encouragement or other). Reply with the single label.")


def mathdial_eval(SYS, n, seed, out_dir, dataset_rows=None, split="test", log=print):
    provider, tutor = SYS["provider"], SYS["coordinator"].tutor
    if dataset_rows is None:
        from datasets import load_dataset
        dataset_rows = list(load_dataset("eth-nlped/mathdial", split=split))
    rng = random.Random(seed)
    idx = list(range(len(dataset_rows)))
    rng.shuffle(idx)
    res, skipped = [], 0
    for i in idx:
        if len(res) >= n:
            break
        row = dataset_rows[i]
        turns = parse_mathdial_conversation(row.get("conversation", ""))
        # first student turn that follows a teacher turn, with a human teacher reply after it
        k = next((j for j in range(1, len(turns) - 1)
                  if turns[j]["role"] == "student" and turns[j - 1]["role"] == "teacher" and turns[j + 1]["role"] == "teacher"), None)
        gt = str(row.get("ground_truth", ""))
        if k is None or not gt:
            skipped += 1
            continue
        hist = [{"role": "student" if t["role"] == "student" else "tutor", "content": t["text"]} for t in turns[:k]]
        rec = {"exercise_statement": str(row.get("question", "")), "ground_truth": gt, "solution": "", "checks": [],
               "topic": "mathdial", "section": "mathdial", "mathematical_skeleton": {"checks": []}}
        try:
            ours = tutor.turn(rec, turns[k]["text"], history=hist, hint_level=1).get("message", "")
        except Exception as e:
            ours = f"(error {e})"
        human = turns[k + 1]
        try:
            lab = provider.generate(_ACT_SYS, f"Problem: {rec['exercise_statement'][:300]}\nStudent: {turns[k]['text'][:300]}\nTutor: {ours[:500]}\nLabel:",
                                    max_new_tokens=6, temperature=0.0).strip().lower()
            our_act = next((a for a in _DIALOG_ACTS if a in lab), None)
        except Exception:
            our_act = None
        res.append({"qid": row.get("qid"), "ours": ours, "human": human["text"], "human_act": human["act"], "our_act_llm_judge": our_act,
                    "ours_leaks": answer_in_text(ours, gt, rec["exercise_statement"]),
                    "human_leaks": answer_in_text(human["text"], gt, rec["exercise_statement"])})
        log(f"[mathdial {len(res)}/{n}]")
    if not res:
        raise RuntimeError("MathDial: no usable dialogue parsed - inspect the 'conversation' field format "
                           f"(skipped {skipped}); parser expects 'Teacher: (act) text |EOM| Student: text ...'.")
    h_acts = Counter(r["human_act"] for r in res if r["human_act"])
    o_acts = Counter(r["our_act_llm_judge"] for r in res if r["our_act_llm_judge"])
    summ = {"demo_provider": is_demo(SYS), "n": len(res), "skipped_unparsable": skipped,
            "our_answer_leak": _rate(sum(r["ours_leaks"] for r in res), len(res)),
            "human_teacher_answer_leak": _rate(sum(r["human_leaks"] for r in res), len(res)),
            "human_telling_rate": _rate(h_acts.get("telling", 0), sum(h_acts.values())) if h_acts else None,
            "our_telling_rate_llm_judge": _rate(o_acts.get("telling", 0), sum(o_acts.values())) if o_acts else None,
            "human_act_counts": dict(h_acts), "our_act_counts_llm_judge": dict(o_acts),
            "notes": ["Comparison is on the SAME dialogue prefix (first student turn after a teacher turn); our tutor sees only the "
                      "question, the reference answer and the history, not the human teacher's reply.",
                      "Our act label comes from an LLM judge (same model; indicative). Human labels are dataset annotations.",
                      "Leak check is the independent value-in-text detector (upper bound).",
                      "MathDial prefix is GSM8K-style English word problems, outside the Baccalaureate domain the tutor is built for."]}
    _dump(res, Path(out_dir) / "mathdial_items.json")
    _dump(summ, Path(out_dir) / "mathdial_summary.json")
    return summ


# --------------------------------------------------------------------------- #
#  Report                                                                      #
# --------------------------------------------------------------------------- #
def write_report(results_dir, status):
    """status: {stage_name: 'completed' | 'skipped (reason)' | 'failed: ...'}"""
    rd = Path(results_dir)
    L = ["# MathTutorAI - evaluation run report", "", f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    demo = any(json.loads(p.read_text(encoding="utf-8")).get("demo_provider") for p in rd.glob("*_summary.json")
               if p.name in ("gen_summary.json", "tutor_summary.json", "mathdial_summary.json"))
    if demo:
        L += ["> **DEMO PROVIDER RUN - wiring check only. These numbers are NOT results and must not be quoted.**", ""]
    L += ["## Stage status", "", "| Stage | Status |", "|---|---|"] + [f"| {k} | {v} |" for k, v in status.items()] + [""]

    def sec(title, fname):
        p = rd / fname
        if p.exists():
            L.extend([f"## {title}", "", "```json", p.read_text(encoding="utf-8"), "```", ""])
    sec("Generation self-evaluation", "gen_summary.json")
    sec("Tutor self-evaluation", "tutor_summary.json")
    sec("MathDial", "mathdial_summary.json")
    for p in sorted((rd / "solver").glob("*_summary.json")) if (rd / "solver").exists() else []:
        L.extend([f"## Solver benchmark: {p.stem}", "", "```json", p.read_text(encoding="utf-8"), "```", ""])
    off = rd / "offline"
    if off.exists():
        L += ["## Offline protocol outputs", "", "See `offline/` (model selection, verifier injection + ablation, leak guard, diversity, corpus audit).", ""]
    L += ["## Limits", "", "- Scripted student, same-family LLM judge, small N: system properties only; no claim of learning gains.",
          "- Gates verify the symbolic kernel of constructed exercises, not every sub-question.",
          "- MMTutorBench is not applicable (text-only system)."]
    (rd / "RUN_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    return rd / "RUN_REPORT.md"
