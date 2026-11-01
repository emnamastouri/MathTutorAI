"""
Lightweight RAG retrieval (§7, §10, §18).

Goal: retrieve **3–5** highly relevant real Bac exercises to guide the LLM's
*style and structure* — never to be copied.  This is intentionally small and
CPU-only for the Kaggle free tier:

*   default backend is **TF-IDF** (scikit-learn) — no embeddings download, no
    vector DB, no GPU;
*   ``MemoryRetriever`` (core/) provides an optional sentence-transformers
    path if you explicitly opt in and it's installed.

Retrieval is **topic-restricted** where possible (same topic as the skeleton),
falling back to the whole corpus otherwise, then re-ranked by TF-IDF cosine.
"""
from __future__ import annotations

from typing import List, Optional

from .corpus import BacCorpus


class BacExampleRetriever:
    def __init__(self, corpus: BacCorpus, backend: str = "tfidf",
                 top_k: int = 4, example_max_chars: int = 700):
        self.corpus = corpus
        self.backend = backend
        self.top_k = top_k
        self.example_max_chars = example_max_chars
        self._retriever = None
        self._build()

    def _build(self):
        # Reuse core's MemoryRetriever (ST primary -> TF-IDF fallback).
        # For Kaggle free tier we force TF-IDF by passing use_st=False.
        from mathtutorai_core import MemoryRetriever
        use_st = (self.backend == "st")
        self._retriever = MemoryRetriever(use_st=use_st, device="cpu")
        texts = self.corpus.instructions
        metas = [{"i": i, "topic": r["topic"], "year": r.get("year", "")}
                 for i, r in enumerate(self.corpus.records)]
        self._retriever.build(texts, metas)

    def retrieve(self, query: str, topic: Optional[str] = None,
                 k: Optional[int] = None,
                 section: Optional[str] = None) -> List[dict]:
        """Return up to k relevant Bac examples as
        ``[{"score","topic","year","instruction"}...]``.

        If ``topic`` is given, the candidate pool is restricted to that topic
        (so the LLM sees same-chapter structure); if ``section`` is also given,
        the pool is first narrowed to the official (section, topic) couple —
        the case-bank granularity used in the Memento experiments.  Pools
        smaller than 2 widen to the topic, then to the whole corpus.
        """
        k = k or self.top_k
        cand = None
        if topic:
            if section:
                idx = self.corpus.couple_indices(section, topic)
                if len(idx) >= 2:
                    cand = idx
            if cand is None:
                idx = self.corpus.topic_indices(topic)
                if len(idx) >= 2:
                    cand = idx
        hits = self._retriever.search(query, k=k, candidate_idx=cand)
        out = []
        for score, meta, text in hits:
            out.append({
                "score": round(float(score), 4),
                "topic": meta.get("topic", ""),
                "year": meta.get("year", ""),
                "instruction": text[:self.example_max_chars],
            })
        return out

    def examples_block(self, examples: List[dict]) -> str:
        """Render retrieved examples as a compact reference block for the prompt
        (structure/wording reference only — explicitly *not* to be copied)."""
        if not examples:
            return "(aucun exemple pertinent trouvé)"
        parts = []
        for j, e in enumerate(examples, 1):
            parts.append(f"[Exemple {j} — {e.get('year','?')}]\n{e['instruction']}")
        return "\n\n".join(parts)
