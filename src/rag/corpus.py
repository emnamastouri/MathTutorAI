"""
Bac corpus loading + cleaning (§03–§04 of the notebook layout).

The corpus is the 620 real Tunisian-Bac exercises of the MASTOURI-TUN-BAC-MATH dataset (``data/``).
Each record has ``topic, section, year, modality, instruction, solution,
final_answer``.  We:

*   drop empty / duplicate instructions,
*   keep a per-topic index (so retrieval can be topic-restricted),
*   expose the flat list of instructions used by the novelty gate.

Cleaning is deliberately light — we do not paraphrase or truncate the corpus,
because retrieval must reflect the real Bac wording the LLM should imitate.
Results are cached so repeated Kaggle sessions don't re-clean.
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional


# MASTOURI-TUN-BAC-MATH (Hugging Face: emna04/MASTOURI-TUN-BAC-MATH, file data-set_validated.json).
CORPUS_FILENAMES = ("MASTOURI-TUN-BAC-MATH.json", "data-set_validated.json")


def find_corpus(data_dir: Optional[str] = None,
                extra_roots: Optional[List[str]] = None) -> Optional[str]:
    """Locate the corpus JSON.  Searches the configured data dir, then common
    Kaggle input locations, recursively."""
    roots = []
    if data_dir:
        roots.append(data_dir)
    roots += (extra_roots or [])
    roots += ["/kaggle/input", "/kaggle/working"]
    for name in CORPUS_FILENAMES:
        for root in roots:
            direct = Path(root) / name
            if direct.exists():
                return str(direct)
        for root in roots:
            hits = glob.glob(os.path.join(root, "**", name), recursive=True)
            if hits:
                return hits[0]
    return None


HF_DATASET = "emna04/MASTOURI-TUN-BAC-MATH"
HF_FILE = "data-set_validated.json"


def fetch_corpus(data_dir: str) -> Optional[str]:
    """Download the corpus from the Hugging Face Hub into ``data_dir``.  The dataset is gated: the account behind
    HF_TOKEN must have been granted access.  Returns the local path, or None when the download is not possible."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    try:
        p = hf_hub_download(repo_id=HF_DATASET, filename=HF_FILE, repo_type="dataset",
                            token=os.environ.get("HF_TOKEN") or None, local_dir=data_dir)
    except Exception:
        return None
    target = Path(data_dir) / CORPUS_FILENAMES[0]
    if not target.exists():
        Path(p).replace(target)
    return str(target)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def load_corpus(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):        # some exports wrap in {"items": [...]}
        data = data.get("items") or data.get("data") or []
    return data


def clean_corpus(records: List[dict]) -> List[dict]:
    """Drop empties + exact-duplicate instructions; normalise whitespace."""
    seen = set()
    out = []
    for r in records:
        instr = _norm(r.get("instruction", ""))
        if len(instr) < 20:
            continue
        key = instr.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "topic": r.get("topic", ""),
            "section": r.get("section", ""),
            "year": r.get("year", ""),
            "instruction": instr,
            "final_answer": _norm(r.get("final_answer", "")),
            # solution kept only as a length signal; not shown to the LLM
            "has_solution": bool(r.get("solution")),
        })
    return out


class BacCorpus:
    """Cleaned corpus + a topic index + the instruction list for novelty."""

    def __init__(self, records: List[dict]):
        self.records = records
        self.by_topic: Dict[str, List[int]] = defaultdict(list)
        self.by_couple: Dict[tuple, List[int]] = defaultdict(list)
        for i, r in enumerate(records):
            if r.get("topic"):
                self.by_topic[r["topic"]].append(i)
                self.by_couple[(r.get("section", ""), r["topic"])].append(i)

    @property
    def instructions(self) -> List[str]:
        return [r["instruction"] for r in self.records]

    def topic_indices(self, topic: str) -> List[int]:
        return list(self.by_topic.get(topic, []))

    def couple_indices(self, section: str, topic: str) -> List[int]:
        return list(self.by_couple.get((section, topic), []))

    def stats(self) -> dict:
        return {"n_records": len(self.records),
                "n_topics": len(self.by_topic),
                "n_couples": len(self.by_couple),
                "per_topic_min": min((len(v) for v in self.by_topic.values()),
                                     default=0),
                "per_topic_max": max((len(v) for v in self.by_topic.values()),
                                     default=0)}


def load_and_clean(cfg, cache=None) -> BacCorpus:
    """Load + clean the corpus, using the file cache when available."""
    path = find_corpus(cfg.data_dir) or fetch_corpus(cfg.data_dir)
    if not path:
        raise FileNotFoundError(
            f"Bac corpus not found under {cfg.data_dir}. Run `python scripts/fetch_dataset.py` "
            f"(Hugging Face: {HF_DATASET}, gated: set HF_TOKEN) or place {CORPUS_FILENAMES[0]} in data/.")
    key = None
    if cache is not None:
        key = f"corpus_{Path(path).stat().st_size}"
        cached = cache.get(key)
        if cached is not None:
            return BacCorpus(cached)
    records = clean_corpus(load_corpus(path))
    if cache is not None and key is not None:
        cache.set(key, records)
    return BacCorpus(records)
