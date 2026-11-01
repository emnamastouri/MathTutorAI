# --- body of every GPU job (the launcher prepends:  JOB = {...}) -----------------------------------------------------------
# Unpacks the code dataset, installs vLLM, serves the model on the T4s, runs the job steps (each resumable), and always writes
# out/<run_id>/status.json and manifest.json, even when a step fails or the time budget runs out.
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

T0 = time.time()
WORK = "/kaggle/working"
OUT = os.path.join(WORK, "out", JOB["run_id"])  # noqa: F821  (JOB is defined by the launcher)
os.makedirs(OUT, exist_ok=True)
STATUS = {"run_id": JOB["run_id"], "steps": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}  # noqa: F821


def log(m):
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {m}"
    print(line, flush=True)
    with open(os.path.join(OUT, "run.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_status(**kw):
    STATUS.update(kw)
    STATUS["elapsed_min"] = round((time.time() - T0) / 60, 1)
    with open(os.path.join(OUT, "status.json"), "w") as f:
        json.dump(STATUS, f, indent=2)


def sh(cmd, logfile=None, env=None, timeout=None):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(cmd))[:300])
    with open(logfile or os.devnull, "a") as lf:
        return subprocess.run(cmd, shell=isinstance(cmd, str), stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode


try:
    APP = os.path.join(WORK, "app")
    zips = sorted(glob.glob("/kaggle/input/**/mathtutorai.zip", recursive=True))
    if zips:
        zipfile.ZipFile(zips[0]).extractall(APP)
    else:                                            # Kaggle extracts uploaded archives: copy the extracted tree
        hits = sorted(glob.glob("/kaggle/input/**/mtai/service.py", recursive=True), key=len)
        if not hits:
            log("inputs: " + str(glob.glob("/kaggle/input/**", recursive=True)[:40]))
            raise RuntimeError("code dataset not found under /kaggle/input")
        shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), APP, dirs_exist_ok=True)
    os.chdir(APP)
    code = json.load(open(os.path.join(APP, "CODE_COMMIT"))) if os.path.exists(os.path.join(APP, "CODE_COMMIT")) else {}
    save_status(code_commit=code)
    if code.get("commit") != JOB.get("commit"):  # noqa: F821   stale dataset version: stop before using the GPU
        raise RuntimeError(f"code dataset is at {code.get('commit')}, job expects {JOB.get('commit')}: re-package and wait")
    for prev in glob.glob(os.path.join(APP, "results", "gpu", JOB["run_id"], "*.jsonl")):  # noqa: F821  resume
        shutil.copy(prev, OUT)
    log(f"code unpacked; resumed files: {[os.path.basename(p) for p in glob.glob(os.path.join(OUT, '*.jsonl'))]}")
    v = JOB["vllm"]  # noqa: F821
    ready, server = False, None
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    ngpu = max(1, len([ln for ln in out.splitlines() if ln.startswith("GPU")]))     # Kaggle sometimes allocates one T4 of two
    tp = min(int(v["tp"]), ngpu)
    workers = int(JOB.get("workers", 32)) if ngpu >= 2 else int(JOB.get("workers_one_gpu", 12))  # noqa: F821
    save_status(gpus=ngpu, tensor_parallel=tp, workers=workers)
    for ver in v["versions"]:                       # first version that installs AND serves wins (recorded in status)
        spec = "vllm" if ver == "latest" else f"vllm=={ver}"
        rc = sh([sys.executable, "-m", "pip", "install", "-q", "-U", spec], os.path.join(OUT, f"pip_{ver}.log"))
        # the image's torchaudio is built for another CUDA than the torch vLLM installs, and transformers imports it if present
        sh([sys.executable, "-m", "pip", "uninstall", "-y", "torchaudio"], os.path.join(OUT, f"pip_{ver}.log"))
        STATUS.setdefault("vllm_attempts", []).append({"version": ver, "pip_exit": rc})
        save_status()
        if rc:
            continue
        sh("nvidia-smi", os.path.join(OUT, "nvidia-smi.txt"))
        for mode, flags in (("default", []), ("eager", ["--enforce-eager"])):
            srv_log = open(os.path.join(OUT, f"vllm_server_{ver}_{mode}.log"), "w")
            server = subprocess.Popen([sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", v["model"],
                                       "--served-model-name", "qwen", "--tensor-parallel-size", str(tp), "--dtype", "half",
                                       "--max-model-len", str(v["max_model_len"]), "--gpu-memory-utilization", str(v["gpu_util"]),
                                       "--port", "8000"] + v.get("extra", []) + flags, stdout=srv_log, stderr=subprocess.STDOUT)
            for _ in range(150):
                if server.poll() is not None:
                    break
                try:
                    urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
                    ready = True
                    break
                except Exception:
                    time.sleep(10)
            STATUS["vllm_attempts"].append({"version": ver, "mode": mode, "server_ready": ready})
            save_status()
            if ready:
                STATUS["vllm_version_used"] = f"{ver} ({mode})"
                break
            try:
                server.kill()
                server.wait(60)
            except Exception:
                pass
            with open(srv_log.name, encoding="utf-8", errors="replace") as f:
                log(f"server {ver}/{mode} did not start: " + " | ".join(f.read().strip().splitlines()[-3:])[:600])
        if ready:
            break
    save_status(server_ready=ready, server_ready_min=round((time.time() - T0) / 60, 1))
    if not ready:
        raise RuntimeError("no vLLM version served the model (see vllm_server_*.log)")
    log("vLLM server ready")
    env = {**os.environ, "MTAI_PROVIDER": "api", "MTAI_API_BASE": "http://localhost:8000/v1", "MTAI_API_KEY": "EMPTY",
           "MTAI_MODEL_ID": "qwen", "MTAI_SEED": str(JOB.get("seed", 42)), "PYTHONHASHSEED": "0"}  # noqa: F821
    for i, step in enumerate(JOB["steps"]):  # noqa: F821
        name = step["name"]
        if (time.time() - T0) / 60 > JOB["budget_min"]:  # noqa: F821
            STATUS["steps"][name] = "skipped: time budget"
            save_status()
            continue
        left = max(60, int(JOB["budget_min"] * 60 - (time.time() - T0)))  # noqa: F821
        t = time.time()
        try:
            rc = sh(step["cmd"].format(out=OUT, workers=workers), os.path.join(OUT, f"{name}.log"), env=env, timeout=left)
            STATUS["steps"][name] = {"exit": rc, "minutes": round((time.time() - t) / 60, 1)}
        except subprocess.TimeoutExpired:
            STATUS["steps"][name] = {"exit": "timeout (resumable)", "minutes": round((time.time() - t) / 60, 1)}
        save_status()
    server.terminate()
    save_status(finished=True)
except Exception as e:
    log(f"FAILED: {e!r}")
    save_status(error=repr(e)[:500])
finally:
    shutil.rmtree(os.path.join(WORK, "app"), ignore_errors=True)         # keep the kernel output to the run's own files
    shutil.rmtree(os.path.join(OUT, "_state"), ignore_errors=True)
    try:
        import importlib.metadata as md
        vers = {}
        for p in ("vllm", "torch", "transformers", "openai", "sympy"):
            try:
                vers[p] = md.version(p)
            except Exception:
                pass
        with open(os.path.join(OUT, "manifest.json"), "w") as f:
            json.dump({"job": JOB, "python": sys.version, "versions": vers,  # noqa: F821
                       "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    except Exception:
        pass
