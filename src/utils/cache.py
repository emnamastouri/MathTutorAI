"""
Lightweight, file-based caching + IO helpers.

Kaggle sessions are short and can be killed, so anything expensive
(cleaned corpus, RAG index, LLM responses, verification results) is cached to
disk under ``cache_dir``.  Keys are content hashes, so a cache hit is exact and
reproducible.  Nothing here needs a database or a network service.
"""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Iterable


# --------------------------------------------------------------------------- #
#  Hashing / keys                                                             #
# --------------------------------------------------------------------------- #
def stable_hash(obj: Any) -> str:
    """Deterministic short hash of any JSON-able object (order-independent for
    dicts).  Used to key the LLM / verification caches."""
    try:
        blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    except TypeError:
        blob = repr(obj)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
#  Simple key/value file cache                                                #
# --------------------------------------------------------------------------- #
class FileCache:
    """A namespaced on-disk cache.  ``get``/``set`` store JSON; ``get_pickle``/
    ``set_pickle`` store arbitrary Python objects (e.g. a fitted TF-IDF index)."""

    def __init__(self, cache_dir: str, namespace: str, enabled: bool = True):
        self.enabled = enabled
        self.dir = Path(cache_dir) / namespace
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str, ext: str) -> Path:
        return self.dir / f"{key}.{ext}"

    # JSON --------------------------------------------------------------
    def get(self, key: str):
        if not self.enabled:
            return None
        p = self._path(key, "json")
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def set(self, key: str, value) -> None:
        if not self.enabled:
            return
        try:
            self._path(key, "json").write_text(
                json.dumps(value, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    # pickle ------------------------------------------------------------
    def get_pickle(self, key: str):
        if not self.enabled:
            return None
        p = self._path(key, "pkl")
        if p.exists():
            try:
                with open(p, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return None
        return None

    def set_pickle(self, key: str, value) -> None:
        if not self.enabled:
            return
        try:
            with open(self._path(key, "pkl"), "wb") as f:
                pickle.dump(value, f)
        except Exception:
            pass

    def has(self, key: str, ext: str = "json") -> bool:
        return self.enabled and self._path(key, ext).exists()


# --------------------------------------------------------------------------- #
#  Dataset IO                                                                 #
# --------------------------------------------------------------------------- #
def write_jsonl(path: str, rows: Iterable[dict]) -> str:
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def write_json(path: str, obj) -> str:
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def write_csv(path: str, rows: list, columns: list | None = None) -> str:
    """Write a flat CSV.  Nested objects are compacted to JSON strings so the
    file stays a real table (no exploded / duplicated blobs)."""
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return path
    cols = columns or list({k for r in rows for k in r.keys()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            flat = {}
            for k in cols:
                v = r.get(k, "")
                if isinstance(v, (dict, list)):
                    v = json.dumps(v, ensure_ascii=False)
                flat[k] = v
            w.writerow(flat)
    return path
