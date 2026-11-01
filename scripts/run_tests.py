"""Run every CPU test file.  Tests that need the (gated) corpus are reported as SKIPPED, never as passed, when
data/MASTOURI-TUN-BAC-MATH.json is absent.   python scripts/run_tests.py"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEEDS_CORPUS = {"offline_smoke.py", "offline_validation.py", "test_eval_wiring.py", "unified_selfcheck.py",
                "test_app.py", "test_teacher_ui.py", "test_claims_by_construction.py"}


def main():
    corpus = (ROOT / "data" / "MASTOURI-TUN-BAC-MATH.json").exists()
    files = sorted((ROOT / "tests").glob("*.py")) + [ROOT / "evaluation" / "tests" / "test_mathgrade.py"]
    env = {**os.environ, "MTAI_OFFLINE": "1"}
    status = {}
    for f in files:
        if f.name.startswith("_"):
            continue
        if f.name in NEEDS_CORPUS and not corpus:
            status[f.name] = "SKIPPED (corpus absent)"
            print(f"{f.name}: SKIPPED (corpus absent)", flush=True)
            continue
        t0 = time.time()
        r = subprocess.run([sys.executable, "-X", "utf8", str(f)], cwd=ROOT, env=env, capture_output=True, text=True)
        status[f.name] = "ok" if r.returncode == 0 else "FAILED"
        print(f"{f.name}: {status[f.name]} ({time.time() - t0:.0f}s)", flush=True)
        if r.returncode:
            print((r.stdout + r.stderr)[-3000:])
    failed = [k for k, v in status.items() if v == "FAILED"]
    print(f"\n{sum(v == 'ok' for v in status.values())} passed, {len(failed)} failed, "
          f"{sum(v.startswith('SKIPPED') for v in status.values())} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
