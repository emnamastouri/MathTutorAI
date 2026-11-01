"""
Central configuration for the Hybrid Bac generator.

Design decisions encoded here (see README + migration notes):

*   There is **no numeric difficulty** anywhere in the public API.  The single
    pedagogical target is ``NIVEAU = "Bac"``.  The core generators still take
    an internal ``difficulty`` knob to *scale the numbers they sample*, but the
    hybrid layer never sets, exposes, or records it.
*   ``TARGET_EXERCISE_LENGTH`` expresses the *pedagogical* length target
    ("a realistic Bac exercise"), not a raw word count.  A probability
    exercise is allowed to be shorter than a full calculus study.
*   Everything is reproducible from ``SEED``.
*   All heavy/optional dependencies degrade gracefully so the notebook runs on
    the Kaggle **free tier** (CPU, no paid API, TF-IDF RAG).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional


# --------------------------------------------------------------------------- #
#  Reproducibility                                                            #
# --------------------------------------------------------------------------- #
SEED = 42

# --------------------------------------------------------------------------- #
#  Model  —  selected from the adaptation experiments (see ../README.md §2)   #
# --------------------------------------------------------------------------- #
# Qwen2.5-14B-Instruct (4-bit NF4) is the model chosen by
# evaluation/scripts/select_model.py.  The previous default (7B) is kept as
# the documented fallback for GPUs that cannot hold the 14B 4-bit weights.
SELECTED_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
FALLBACK_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_MODEL_ID = os.environ.get("MTAI_MODEL_ID", SELECTED_MODEL_ID)

# --------------------------------------------------------------------------- #
#  Pedagogical target  —  NO numeric difficulty                              #
# --------------------------------------------------------------------------- #
NIVEAU = "Bac"                       # the only "level" the system exposes
TARGET_EXERCISE_LENGTH = "bac_standard"

# Pedagogical length targets per profile.  These are *soft* guidance used by the
# length/richness gate, expressed as (min_questions, min_words).  They are not a
# hard word-count filter — see verification.post_llm.check_length_richness.
LENGTH_PROFILES = {
    # profile          : (min_questions, min_words_floor, target_max_words)
    # min_words is a FLOOR that guards against trivial one-liners, not a target
    # to pad toward (§6/§26).  A full Bac exercise usually lands ~300-800 words.
    "bac_standard":      (6, 130, 900),
    "bac_short":         (4, 80, 500),    # naturally short topics (some probas)
}

# Topics that are naturally shorter get the "bac_short" length profile so the
# length gate does not punish them for being concise (§6 of the brief).
SHORT_TOPIC_FAMILIES = {
    "binomial", "exponential_law", "counting", "bayes", "random_variable",
    "stats_single",
}


@dataclass
class HybridConfig:
    """Everything the pipeline needs, in one serialisable object."""

    # --- reproducibility ---
    seed: int = SEED

    # --- pedagogical target (NO difficulty) ---
    niveau: str = NIVEAU
    target_length: str = TARGET_EXERCISE_LENGTH

    # --- LLM provider (LOCAL ONLY) ---
    # "local" : local open-weights model via transformers (Qwen2.5, 4-bit, GPU).
    #           The mock and api providers were removed — every path (generation,
    #           tutor, baselines, evaluation) runs on the same real local model.
    llm_provider: str = "local"
    model_id: str = DEFAULT_MODEL_ID
    load_in_4bit: bool = True
    llm_temperature: float = 0.35        # correct-leaning, still diverse
    llm_max_new_tokens: int = 1400       # long Bac exercises need headroom

    # --- RAG (lightweight by default) ---
    # "tfidf" is the Kaggle-free default; "st" uses sentence-transformers if
    # available and requested.
    rag_backend: str = "tfidf"
    rag_top_k: int = 4                   # 3–5 relevant Bac examples (§10)
    rag_example_max_chars: int = 700

    # --- verification / novelty ---
    novelty_threshold: float = 0.60      # vs corpus
    sibling_threshold: float = 0.70      # vs same-batch siblings
    use_independent_oracle: bool = True

    # --- regeneration loop ---
    max_generation_attempts: int = 3     # §14: 3 (or 4); never infinite
    # targeted repair of a rejected statement (same verified skeleton, one short LLM call with the exact gate
    # feedback) before drawing a new skeleton.  0 disables it (baseline ablation).
    repair_attempts: int = int(os.environ.get("MTAI_REPAIR", "1"))
    # language of generated exercises ("fr" Baccalaureate default, or "en")
    gen_lang: str = os.environ.get("MTAI_GEN_LANG", "fr")
    baseline_prompt: bool = False              # ablation switch: baseline generation prompt
    # claims by construction ("construct", default) or free formulation ("free": MTAI_BASELINE=1 or MTAI_CLAIMS_MODE=free)
    claims_mode: str = ("free" if os.environ.get("MTAI_BASELINE") == "1"
                        else os.environ.get("MTAI_CLAIMS_MODE", "construct"))
    max_skeleton_resamples: int = 60

    # --- paths (resolved lazily; Kaggle-friendly) ---
    project_root: Optional[str] = None
    cache_dir: Optional[str] = None
    outputs_dir: Optional[str] = None
    evaluation_dir: Optional[str] = None
    data_dir: Optional[str] = None
    core_dir: Optional[str] = None
    prompts_dir: Optional[str] = None

    # --- caching ---
    use_cache: bool = True

    def __post_init__(self):
        root = Path(self.project_root) if self.project_root else _guess_root()
        self.project_root = str(root)
        self.cache_dir = self.cache_dir or str(root / "cache")
        self.outputs_dir = self.outputs_dir or str(root / "outputs")
        self.evaluation_dir = self.evaluation_dir or str(root / "evaluation")
        self.core_dir = self.core_dir or str(root / "core")
        self.prompts_dir = self.prompts_dir or str(root / "prompts")
        # data lives in <root>/data (or a Kaggle input)
        self.data_dir = self.data_dir or _guess_data_dir(root)
        for d in (self.cache_dir, self.outputs_dir, self.evaluation_dir):
            Path(d).mkdir(parents=True, exist_ok=True)

    # convenience -----------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def length_profile_for(self, family: str) -> str:
        return "bac_short" if family in SHORT_TOPIC_FAMILIES else self.target_length


def _guess_root() -> Path:
    """Locate the package root whether we run from src/, notebook/, or Kaggle."""
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "src").is_dir() and (p / "core").is_dir():
            return p
    # Kaggle: the package may be copied to /kaggle/working/<pkg>
    return here.parents[2]


def _guess_data_dir(root: Path) -> str:
    for cand in (root / "data", root / "data"):
        if cand.is_dir() and any(cand.glob("*.json")):
            return str(cand)
    return str(root / "data")


def ensure_core_on_path(cfg: HybridConfig) -> None:
    """Put ``core/`` (the original verified-generation modules: verified_generator,
    sympy_engine, verified_pipeline, …) on sys.path so they import unchanged."""
    import sys
    for p in (cfg.core_dir,):
        if p and p not in sys.path:
            sys.path.insert(0, p)


def seed_everything(seed: int = SEED) -> None:
    import random
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    os.environ["PYTHONHASHSEED"] = str(seed)
