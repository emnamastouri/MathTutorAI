"""Solver-accuracy benchmarks: GSM8K, MATH-500, AIME 2024/2025.

STATUS: harness verified on CPU with --backend dry (fixture + canned outputs, NO model);
the real run needs a GPU (see README, "Evaluation").  No result file
produced by --backend dry is ever a benchmark result: its summary is stamped "dry_run".

Protocol (fixed, zero-shot chain of thought, Qwen2.5 recommended math prompt):
    system : "Please reason step by step, and put your final answer within \\boxed{}."
    decode : greedy (temperature 0) for gsm8k / math500; AIME uses --samples k at --temperature 0.7
             and reports mean accuracy over the k samples (avg@k) plus pass@k.
    grading: evaluation/mathgrade.py (exact -> number -> list -> sympy); unparsable = wrong.
    subset : --n draws a seeded random subset (seed 42) so cost can be capped reproducibly.
Every generation is appended to raw JSONL (resumable); the summary is recomputed from the JSONL.

Examples
    python evaluation/scripts/solver_benchmark.py --task gsm8k --n 250 --backend hf --model Qwen/Qwen2.5-14B-Instruct
    python evaluation/scripts/solver_benchmark.py --task aime24 --samples 4 --backend openai --base-url http://localhost:8000/v1
    python evaluation/scripts/solver_benchmark.py --task mini --backend dry          # plumbing check, no model
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mathgrade import extract_answer, grade, wilson  # noqa: E402

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
HUB = {  # task -> (dataset id, config, split, question field, answer field)
    "gsm8k": ("openai/gsm8k", "main", "test", "question", "answer"),
    "math500": ("HuggingFaceH4/MATH-500", None, "test", "problem", "answer"),
    "aime24": ("HuggingFaceH4/aime_2024", None, "train", "problem", "answer"),   # verify id/schema on first run
    "aime25": ("MathArena/aime_2025", None, "train", "problem", "answer"),       # verify id/schema on first run
}
OUT = ROOT / "results" / "gpu" / "solver"


def load_items(task, data_file):
    if data_file or task == "mini":
        p = Path(data_file or ROOT / "data" / "fixtures" / "mini_math.jsonl")
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    from datasets import load_dataset          # imported lazily: only the real run needs it
    name, cfg, split, qf, af = HUB[task]
    ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
    items = []
    for i, r in enumerate(ds):
        gold = r[af].split("####")[-1].strip() if task == "gsm8k" else str(r[af]).strip()
        items.append({"id": f"{task}-{i}", "question": r[qf], "answer": gold})
    return items


class HFBackend:
    def __init__(self, model, bs, max_new):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch, self.bs, self.max_new = torch, bs, max_new
        dt = torch.float16
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt)
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model, quantization_config=q,
                                                          device_map="auto", torch_dtype=dt).eval()

    def generate(self, prompts, temperature, seed):
        torch = self.torch
        outs = []
        for i in range(0, len(prompts), self.bs):
            texts = [self.tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True) for p in prompts[i:i + self.bs]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            torch.manual_seed(seed + i)
            kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else dict(do_sample=False)
            t0 = time.time()
            with torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=self.max_new, **kw)
            dt = (time.time() - t0) / len(texts)
            for row in g[:, enc["input_ids"].shape[1]:]:
                outs.append((self.tok.decode(row, skip_special_tokens=True), dt, int((row != self.tok.pad_token_id).sum())))
        return outs


class EngineBackend(HFBackend):
    """Re-uses an ALREADY LOADED model (the app's LLMEngine) so the notebook does not load 14B weights twice.
    Pass engine=SYS["provider"].engine."""
    def __init__(self, engine, bs, max_new):
        self.torch, self.bs, self.max_new = engine.torch, bs, max_new
        self.tok, self.model = engine.tokenizer, engine.model
        self.tok.padding_side = "left"


def backend_from_system(SYS, bs=8, max_new=1536):
    """Backend that shares the model already loaded by the app (local GPU engine or hosted endpoint)."""
    prov = SYS["provider"]
    if hasattr(prov, "engine"):
        return EngineBackend(prov.engine, bs, max_new)
    if hasattr(prov, "client"):
        be = OpenAIBackend.__new__(OpenAIBackend)
        be.c, be.model, be.max_new = prov.client, prov.model_id, max_new
        return be
    raise RuntimeError("provider has no model to share (demo provider?)")


class OpenAIBackend:
    def __init__(self, base_url, model, max_new):
        from openai import OpenAI
        self.c, self.model, self.max_new = OpenAI(base_url=base_url, api_key="EMPTY"), model, max_new

    def generate(self, prompts, temperature, seed):
        outs = []
        for p in prompts:
            t0 = time.time()
            r = self.c.chat.completions.create(
                model=self.model, temperature=temperature, max_tokens=self.max_new, seed=seed,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}])
            outs.append((r.choices[0].message.content, time.time() - t0, r.usage.completion_tokens))
        return outs


class DryBackend:
    """Plumbing check only.  Returns canned completions chosen by item index so that every
    extraction / grading branch (boxed, #### , 'answer is', wrong, no answer) is exercised."""
    def __init__(self):
        self.i = 0

    def generate(self, prompts, temperature, seed):
        outs = []
        for _ in prompts:
            outs.append((f"__DRY__{self.i}", 0.0, 0))
            self.i += 1
        return outs


def dry_text(item, k):
    a = item["answer"]
    variants = [f"so \\boxed{{{a}}}", f"#### {a}", f"the answer is {a}.", "\\boxed{0.123456}", "I don't know"]
    return variants[k % len(variants)]


def summarise(rows, args):
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r["correct"])
    n = len(by)
    k = max(len(v) for v in by.values())
    first = sum(v[0] for v in by.values())
    avg = sum(sum(v) / len(v) for v in by.values()) / n
    passk = sum(any(v) for v in by.values())
    lo, hi = wilson(first, n)
    layers = {}
    for r in rows:
        layers[r["layer"]] = layers.get(r["layer"], 0) + 1
    lat = [r["latency_s"] for r in rows]
    toks = [r["gen_tokens"] for r in rows]
    return {"task": args.task, "model": args.model if args.backend != "dry" else "NONE (dry run)",
            "status": "dry_run - NOT A BENCHMARK RESULT" if args.backend == "dry" else "completed",
            "n_items": n, "samples_per_item": k, "acc_first_sample": round(first / n, 4),
            "acc_first_wilson95": [round(lo, 4), round(hi, 4)], "avg_at_k": round(avg, 4),
            f"pass_at_{k}": round(passk / n, 4), "no_answer_rate": round(layers.get("no_answer", 0) / len(rows), 4),
            "deciding_layers": layers, "mean_latency_s": round(sum(lat) / len(lat), 2),
            "mean_gen_tokens": round(sum(toks) / len(toks), 1), "decoding": {
                "temperature": args.temperature if args.samples > 1 else 0.0, "max_new_tokens": args.max_new,
                "seed": args.seed}}


def main(argv=None, backend=None):
    """backend: optional pre-built backend (e.g. backend_from_system(SYS)); argv: list of CLI args."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(HUB) + ["mini"])
    ap.add_argument("--backend", default="hf", choices=["hf", "openai", "dry"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--data-file", default=None, help="JSONL {id,question,answer} overriding the hub dataset")
    ap.add_argument("--n", type=int, default=0, help="seeded random subset size (0 = all)")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)

    items = load_items(args.task, args.data_file)
    if args.n and args.n < len(items):
        items = random.Random(args.seed).sample(items, args.n)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.task}_{'dry' if args.backend == 'dry' else args.model.split('/')[-1]}"
    raw = out / f"{tag}.jsonl"
    done = set()
    if raw.exists():
        for l in raw.read_text(encoding="utf-8").splitlines():
            r = json.loads(l); done.add((r["id"], r["sample"]))
    be = backend or {"hf": lambda: HFBackend(args.model, args.batch, args.max_new),
                     "openai": lambda: OpenAIBackend(args.base_url, args.model, args.max_new),
                     "dry": DryBackend}[args.backend]()
    temp = args.temperature if args.samples > 1 else 0.0
    with open(raw, "a", encoding="utf-8") as f:
        for s in range(args.samples):
            todo = [it for it in items if (it["id"], s) not in done]
            for i in range(0, len(todo), 32):                      # checkpoint every 32 items
                chunk = todo[i:i + 32]
                gens = be.generate([c["question"] for c in chunk], temp, args.seed + s)
                for it, (text, lat, ntok) in zip(chunk, gens):
                    if text.startswith("__DRY__"):
                        text = dry_text(it, int(text[7:]))
                    pred = extract_answer(text, "gsm8k" if args.task == "gsm8k" else "math")
                    ok, layer = grade(pred, it["answer"])
                    f.write(json.dumps({"id": it["id"], "sample": s, "gold": it["answer"], "pred": pred,
                                        "correct": ok, "layer": layer, "latency_s": round(lat, 3),
                                        "gen_tokens": ntok, "completion": text}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{args.task}] sample {s} {min(i + 32, len(todo))}/{len(todo)}", flush=True)
    rows = [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines()]
    summ = summarise(rows, args)
    (out / f"{tag}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
