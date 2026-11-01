# Evaluation

Every number in `results/` comes from a command below. CPU results are re-created exactly. GPU results depend on the sampling of the served model: request seeds are derived from
the prompt and `MTAI_SEED`, so a rerun on the same server version reproduces them, but other hardware or vLLM versions may not.

## CPU (no GPU, no network)

```bash
pip install -r requirements-dev.txt
python scripts/run_tests.py
python scripts/reproduce_cpu.py --out results/cpu
```

| Script (`evaluation/scripts/`) | What it measures |
|---|---|
| `corpus_audit` | corpus counts |
| `claims_validation` | claims gate: planted errors, corpus false alarms, held-out statements |
| `verifier_injection`, `gate_fix_report` | gates under injected faults, baseline and current, by answer type |
| `component_benchmark` | answer checker, leak guard, consistency gate, act classifier, language detection |
| `select_model` | model and adaptation selection |
| `claims_construct_eval` | catalogue claims against an independent verifier; no-free-assertion gate |
| `figures_eval` | figures and tables against independent numeric checks |
| `steps_eval` | step-error detection and typing |
| `replay_check` | recorded tutoring turns through the current deterministic components |
| `bank_latency` | serving time from the bank |
| `learner_sim` | next-exercise policy on simulated learners (simulation only) |
| `export_check` | LaTeX and PDF export with figures |

`MTAI_BASELINE=1` selects the baseline gates, free formulation and vote-only certification used for comparison.

## GPU (Kaggle, two T4, vLLM)

```bash
python evaluation/kaggle/launch.py package
python evaluation/kaggle/launch.py push evaluation/kaggle/jobs/study_gen.json
python evaluation/kaggle/launch.py fetch mathtutorai-study-gen study_gen
```

`package` uploads the code as a private dataset, without `.git` and caches. A job whose code commit differs from its own stops before using the GPU. Each job serves the model with vLLM
and runs resumable steps: one JSON line per job, and lines already present are skipped on restart (`package <run_id>` restores them).

| Job | Content | Seeds or set |
|---|---|---|
| `study_gen` | baseline vs complete pipeline, 79 couples | test seeds 2, 3, 4 |
| `study_base` | strong prompt (seeds 2 to 4), ablations (seed 2) | test |
| `study_tutor`, `study_tutor2`, `study_tutor3` | adversarial students with and without guard; free problems in `study_tutor` | three rounds |

`notebooks/MathTutorAI_Evaluation.ipynb` runs `gpu_eval.py`: scripted tutoring sessions, MathDial, GSM8K (`results/gpu/recorded/`).

## Analyses

```bash
python evaluation/scripts/paired_study.py results/gpu/study_gen/gen_full.jsonl results/gpu/study_gen/gen_baseline.jsonl results/gpu/study_base/gen_strong_prompt.jsonl results/gpu/study_base/gen_no_claims.jsonl results/gpu/study_base/gen_no_repair.jsonl --out results/analysis/generation
python evaluation/scripts/latex_compile_check.py <same files> --out results/analysis/latex_compile
python evaluation/scripts/adversarial_report.py results/gpu/study_tutor3/adv_test3_guard.jsonl results/gpu/study_tutor3/adv_test3_no_guard.jsonl --out results/analysis/adversarial_test3
python evaluation/scripts/free_problem_study.py --report results/gpu/study_tutor/free_test.jsonl --report-out results/analysis/free_problem
python evaluation/scripts/rescore_recorded_tutoring.py
python evaluation/scripts/adversarial_replay.py
```

## Frozen material

Test splits: generation seeds 2 to 4; free problems with `split = test`; test items of `data/step_errors.jsonl`; adversarial sets in `data/adversarial_exercises.json`, with the SHA-1 of each
answer checked at run time. Test 3 shares no exercise with the other rounds; five exercises of test 2 coincide with test 1.
