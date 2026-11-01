"""Local side of the GPU loop:  package -> private dataset version -> push kernel -> (wait) -> download.

    python kaggle/launch.py package                     # zip the working tree (+ corpus) and upload a new private dataset version
    python kaggle/launch.py push <job.json>             # write the kernel (JOB + gpu_job_body.py) and push it on GPU T4 x2
    python kaggle/launch.py status <slug>
    python kaggle/launch.py fetch <slug> <run_id>       # download outputs into results/gpu/<run_id>/
Uses the Kaggle CLI's stored credentials; never prints or copies them.  Datasets and kernels are private.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
USER = "emnamastouri"
DATASET = f"{USER}/mathtutorai-code"
RECORDED_BANK = "results/gpu/study_gen/gen_full.jsonl"          # exercises the app notebook loads into its bank
EXCLUDE_DIRS = {".git", "__pycache__", "cache", "state", "outputs", ".github"}


def kaggle(*args, check=True):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode:
        raise SystemExit(f"kaggle {' '.join(args[:2])} failed: {out[-800:]}")
    return out


def package(resume=None):
    """Upload the code; of the run outputs, only results/gpu/<resume>/ (to continue that run)."""
    d = Path(tempfile.mkdtemp())
    z = d / "mathtutorai.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in ROOT.rglob("*"):
            rel = p.relative_to(ROOT)
            if p.is_dir() or set(rel.parts) & EXCLUDE_DIRS or rel.parts[:2] in (("results", "cpu"), ("results", "analysis")):
                continue
            if rel.parts[:2] == ("results", "gpu") and rel.as_posix() != RECORDED_BANK and (len(rel.parts) < 4 or rel.parts[2] != resume):
                continue
            zf.write(p, rel.as_posix())
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
        zf.writestr("CODE_COMMIT", json.dumps({"commit": git("rev-parse", "--short", "HEAD"),
                                                "dirty": bool(git("status", "--porcelain"))}))
    (d / "dataset-metadata.json").write_text(json.dumps({"title": "mathtutorai-code", "id": DATASET,
                                                         "licenses": [{"name": "other"}]}))
    exists = DATASET in kaggle("datasets", "list", "--mine", "-s", "mathtutorai-code", check=False)
    if exists:
        print(kaggle("datasets", "version", "-p", str(d), "-m", "code update"))
    else:
        print(kaggle("datasets", "create", "-p", str(d)))
    print(f"packaged {z.stat().st_size / 1e6:.1f} MB")


def push(job_file):
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    job["commit"], job["dirty"] = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain"))
    d = Path(tempfile.mkdtemp())
    body = (ROOT / "evaluation" / "kaggle" / "gpu_job_body.py").read_text(encoding="utf-8")
    (d / "job.py").write_text("JOB = " + repr(job) + "\n\n" + body, encoding="utf-8")       # a Python literal
    meta = {"id": f"{USER}/{job['slug']}", "title": job["slug"], "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta))
    print(kaggle("kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4", "-t", str(int(job["budget_min"] * 60 + 1800))))


def status(slug):
    print(kaggle("kernels", "status", f"{USER}/{slug}", check=False))


def fetch(slug, run_id):
    dst = ROOT / "results" / "gpu" / run_id
    tmp = Path(tempfile.mkdtemp())
    log = kaggle("kernels", "output", f"{USER}/{slug}", "-p", str(tmp), check=False)
    src = tmp / "out" / run_id
    if not src.exists():
        cands = list(tmp.rglob("status.json"))
        if not cands:
            raise SystemExit(f"no run output for {slug}: {log[-800:]}")
        src = cands[0].parent
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.is_file():
            shutil.copy(p, dst / p.name)
    print("fetched", sorted(x.name for x in dst.iterdir()))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"package": lambda: package(sys.argv[2] if len(sys.argv) > 2 else None), "push": lambda: push(sys.argv[2]), "status": lambda: status(sys.argv[2]),
     "fetch": lambda: fetch(sys.argv[2], sys.argv[3])}[cmd]()
