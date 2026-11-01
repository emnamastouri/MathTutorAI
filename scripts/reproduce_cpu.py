"""Run every CPU evaluation into a fresh, self-describing folder:  results/cpu/<UTC time>_<commit>/

Each run folder gets manifest.json (commit, dirty flag, seed, Python and package versions, configuration, per-script exit
code and duration).  Nothing is copied from older results: every number is produced by this run.

    python scripts/reproduce_cpu.py                 # all scripts
    python scripts/reproduce_cpu.py --only claims_validation corpus_audit
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ["corpus_audit", "claims_validation", "verifier_injection", "component_benchmark", "select_model", "replay_check",
           "claims_construct_eval", "gate_fix_report", "figures_eval", "steps_eval", "bank_latency", "learner_sim", "export_check"]
PACKAGES = ["sympy", "numpy", "pandas", "scikit-learn", "scipy", "streamlit", "antlr4-python3-runtime"]


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="subset of: " + ", ".join(SCRIPTS))
    ap.add_argument("--out", default=None, help="run folder (default results/cpu/<time>_<commit>)")
    a = ap.parse_args(argv)
    commit = git("rev-parse", "--short", "HEAD") or "nogit"
    out = Path(a.out) if a.out else ROOT / "results" / "cpu" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{commit}"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MTAI_OFFLINE": "1", "MTAI_OUT_ROOT": str(out), "PYTHONHASHSEED": "0"}
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    manifest = {"commit": commit, "dirty": bool(git("status", "--porcelain")), "python": platform.python_version(),
                "platform": platform.platform(), "packages": versions, "seed_note": "scripts use their fixed seeds",
                "env": {k: env[k] for k in ("MTAI_OFFLINE", "PYTHONHASHSEED")}, "scripts": {}}
    for name in a.only or SCRIPTS:
        t0 = time.time()
        r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "evaluation" / "scripts" / f"{name}.py")], cwd=ROOT,
                           env=env, capture_output=True, text=True)
        (out / f"{name}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
        manifest["scripts"][name] = {"exit": r.returncode, "seconds": round(time.time() - t0, 1)}
        print(f"{name}: exit {r.returncode} in {time.time() - t0:.0f}s", flush=True)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("results:", out)
    return 0 if all(v["exit"] == 0 for v in manifest["scripts"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
