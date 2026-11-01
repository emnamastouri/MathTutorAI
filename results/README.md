# Results

| Folder | Content |
|---|---|
| `cpu/` | Output of `scripts/reproduce_cpu.py`, with `manifest.json` (commit, versions, exit codes) |
| `gpu/study_*/` | GPU runs of the main study: one JSON line per job, `status.json`, `manifest.json` |
| `gpu/recorded/` | Recorded tutoring sessions, MathDial and GSM8K runs, and a first paired run on 12 couples |
| `gpu/solver/` | Solver benchmark of the model |
| `analysis/` | Summaries computed from the GPU runs (`evaluation/README.md`) |

In `analysis/generation/summary.json`, arms are `full` (complete pipeline), `baseline` (free formulation and baseline gates), `strong_prompt` (one call, no gates), `no_claims` and `no_repair` (ablations, seed 2).

`analysis/adversarial_test1_first_scoring/` keeps test 1 as first scored; that version of the leak judge undercounted comma-separated symbolic answers. `analysis/adversarial_test1/` is the corrected scoring.
The leak guard was revised after tests 1 and 2, on the leaks those rounds revealed; test 3 measures the guard on exercises not used before. A reference-parsing defect was corrected after test 3; `analysis/adversarial_replay/` replays the recorded replies of test 3 through the corrected guard, without a model call and without simulating regeneration.
