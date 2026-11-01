"""
LLM provider — local GPU model, hosted OpenAI-compatible endpoint, or CPU demo.

The whole pipeline talks to the model through ONE tiny interface::

    class LLMProvider:
        def generate(self, system: str, user: str, **kw) -> str: ...

so nothing downstream is hard-coded to a proprietary API.  This build ships a
**single** implementation:

*   ``LocalTransformersProvider`` — wraps ``LLMEngine`` (Qwen2.5, 4-bit) from
    core/mathtutorai_core.py.  This is the real generation path and runs on a
    GPU (for example two Kaggle T4s with Internet enabled).

The earlier ``mock`` (CPU stand-in) and ``api`` (OpenAI-compatible endpoint)
providers were removed: every path — generation, the Socratic tutor, the
baselines, and the whole evaluation — now runs on the same local open-weights
model, so results reflect a real model end to end.

``get_provider(cfg)`` builds it from :class:`HybridConfig`.
"""
from __future__ import annotations

import json  # kept: used by callers that serialise provider output
from typing import Optional


# The formulation prompt embeds a machine-readable skeleton block between these
# markers so the model (and the verifier) can find the verified core verbatim.
SKELETON_OPEN = "<<<SKELETON_JSON>>>"
SKELETON_CLOSE = "<<<END_SKELETON_JSON>>>"


class LLMProvider:
    """Interface every provider implements."""

    name = "base"
    is_mock = False

    def generate(self, system: str, user: str, **kw) -> str:
        raise NotImplementedError


def extract_skeleton_block(user_prompt: str) -> Optional[dict]:
    """Pull the machine-readable skeleton out of a formulation prompt (used by
    tooling/tests that inspect what the model was given)."""
    if SKELETON_OPEN not in user_prompt:
        return None
    try:
        blob = user_prompt.split(SKELETON_OPEN, 1)[1].split(SKELETON_CLOSE, 1)[0]
        return json.loads(blob)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
#  Local transformers provider  (wraps core's LLMEngine)                    #
# --------------------------------------------------------------------------- #
class LocalTransformersProvider(LLMProvider):
    name = "local"

    def __init__(self, model_id: str, load_in_4bit: bool = True,
                 temperature: float = 0.35, max_new_tokens: int = 1400):
        from mathtutorai_core import LLMEngine
        import os
        # MTAI_DEVICE_MAP=single keeps the model on GPU 0; "auto" (default) splits it over the GPUs (needed on 16 GB cards)
        dm = {"": 0} if os.environ.get("MTAI_DEVICE_MAP", "auto") == "single" else "auto"
        self.engine = LLMEngine.get(model_id=model_id, load_in_4bit=load_in_4bit, device_map=dm)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def generate(self, system: str, user: str, **kw) -> str:
        return self.engine.chat(
            system, user,
            max_new_tokens=kw.get("max_new_tokens", self.max_new_tokens),
            temperature=kw.get("temperature", self.temperature),
            top_p=kw.get("top_p", 0.9),
        )


# --------------------------------------------------------------------------- #
#  Hosted endpoint (OpenAI-compatible: vLLM, TGI, HF Inference Endpoints …)   #
# --------------------------------------------------------------------------- #
class OpenAICompatProvider(LLMProvider):
    """Same open-weights model served elsewhere (e.g. ``vllm serve Qwen/Qwen2.5-14B-Instruct``).
    Lets the Streamlit front-end run on a CPU-only host.  Configure with
    MTAI_API_BASE, MTAI_API_KEY (optional for self-hosted), MTAI_MODEL_ID."""
    name = "api"

    def __init__(self, model_id: str, base_url: str, api_key: str = "EMPTY",
                 temperature: float = 0.35, max_new_tokens: int = 1400):
        from openai import OpenAI            # lazy: only needed in api mode
        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=900)   # long queues when many workers share a server
        self.model_id, self.temperature, self.max_new_tokens = model_id, temperature, max_new_tokens

    def generate(self, system: str, user: str, **kw) -> str:
        """Thread-safe; many workers can share one provider so a vLLM server batches their requests.  The sampling seed is
        derived from the prompt (and MTAI_SEED), so a rerun of the same prompts is reproducible on the same server."""
        import hashlib
        import os
        import time as _t
        seed = (int(hashlib.sha1((system or "").encode() + (user or "").encode()).hexdigest()[:8], 16)
                ^ int(os.environ.get("MTAI_SEED", "42"))) & 0x7FFFFFFF
        extra = {}
        if kw.get("json_schema"):                 # constrained decoding: the reply is valid JSON of this schema
            extra["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "exercise", "schema": kw["json_schema"], "strict": True}}
        last = None
        for attempt in range(4):
            try:
                r = self.client.chat.completions.create(
                    model=self.model_id, temperature=kw.get("temperature", self.temperature),
                    top_p=kw.get("top_p", 0.9), max_tokens=kw.get("max_new_tokens", self.max_new_tokens), seed=seed,
                    messages=([{"role": "system", "content": system}] if system else [])
                             + [{"role": "user", "content": user}], **extra)
                self.last_finish_reason = r.choices[0].finish_reason
                return r.choices[0].message.content or ""
            except Exception as e:           # overloaded or restarting server: back off and retry
                last = e
                _t.sleep(2 * (attempt + 1))
        raise last


def _has_gpu() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def provider_mode() -> str:
    """'local' (GPU, transformers) | 'api' (hosted endpoint) | 'demo' (CPU wiring stand-in).

    Explicit MTAI_PROVIDER wins; MTAI_OFFLINE=1 keeps its old meaning (demo).  Otherwise: an
    MTAI_API_BASE selects 'api', a visible CUDA GPU selects 'local', and anything else falls back to
    'demo' so the app still boots on CPU-only hosts such as Streamlit Community Cloud."""
    import os
    if os.environ.get("MTAI_OFFLINE", "0") == "1":
        return "demo"
    m = (os.environ.get("MTAI_PROVIDER") or "").strip().lower()
    if m in ("local", "api", "demo"):
        return m
    if os.environ.get("MTAI_API_BASE"):
        return "api"
    return "local" if _has_gpu() else "demo"


# --------------------------------------------------------------------------- #
#  Factory                                                                    #
# --------------------------------------------------------------------------- #
def get_provider(cfg) -> LLMProvider:
    import os
    p = (getattr(cfg, "llm_provider", "local") or "local").lower()
    if p == "api":
        base = os.environ.get("MTAI_API_BASE")
        if not base:
            raise ValueError("MTAI_PROVIDER=api requires MTAI_API_BASE (OpenAI-compatible URL).")
        return OpenAICompatProvider(cfg.model_id, base, os.environ.get("MTAI_API_KEY", "EMPTY"),
                                    cfg.llm_temperature, cfg.llm_max_new_tokens)
    if p != "local":
        raise ValueError(f"llm_provider={p!r} is not supported. Use 'local' or 'api' "
                         "(the CPU demo provider is selected by provider_mode()).")
    return LocalTransformersProvider(
        model_id=cfg.model_id, load_in_4bit=cfg.load_in_4bit,
        temperature=cfg.llm_temperature, max_new_tokens=cfg.llm_max_new_tokens)
