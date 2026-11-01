"""Verified-exercise bank.

Live verified generation takes several minutes per exercise on a T4-class GPU, too slow for a classroom.  The bank
decouples generation from use: exercises are generated and verified in advance (notebook stage, or in the background), stored with their full
provenance, and served instantly.  Only exercises that passed every hard gate are stored; each student is served items they
have not seen yet.  Storage is one JSONL file per language under data/bank/.
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
from pathlib import Path
from typing import Optional

_KEEP = ("exercise_id", "family", "section", "topic", "exercise_statement", "questions", "ground_truth", "solution",
         "mathematical_skeleton", "symbolic_verification", "numerical_verification", "generation_attempts", "provider",
         "verification_detail", "tier", "claims_catalogue", "claims_mode", "figures", "graph_reading",
         "variation_table", "sign_table")


TIERS = ("skeleton_verified", "claims_covered", "teacher_validated")


METADATA_LINE = re.compile(r"(?mi)^[ \t]*(section|chapitre|chapter|famille|family|niveau|level)[ \t]*:[^\n]*\n?")


_PART_TITLE = re.compile(r"(?m)^[ \t]*\**[ \t]*(?:\\textbf\{)?(?:Partie|Part)[ \t]+([A-Z])\b")


def _relabel_parts(text: str) -> str:
    """Pruning can remove a whole part: "Partie A, Partie C" reads as if a part were missing, so the letters are made consecutive."""
    letters = list(dict.fromkeys(_PART_TITLE.findall(text)))
    labels = {old: chr(65 + i) for i, old in enumerate(letters)}
    if all(old == new for old, new in labels.items()):
        return text
    return re.sub(r"\b(Partie|partie|Part|part)([ \t]+)([A-Z])\b", lambda m: m.group(1) + m.group(2) + labels.get(m.group(3), m.group(3)), text)


def display_statement(text: str) -> str:
    """The statement as shown: no programme metadata copied by the model from its prompt, consecutive part letters (records keep the original text)."""
    return _relabel_parts(METADATA_LINE.sub("", str(text or "")).strip())


def _rank(item: dict) -> int:
    """Items stored before tiers existed passed every hard gate of the classic stack: skeleton_verified."""
    t = item.get("tier") or "skeleton_verified"
    return TIERS.index(t) if t in TIERS else -1


class ExerciseBank:
    def __init__(self, root, lang: str = "fr"):
        self.path = Path(root) / f"bank_{lang}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.items = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.items.append(json.loads(line))

    def add(self, record: dict, model: str = "", lang: str = "fr") -> bool:
        if record.get("status") != "ACCEPTED":
            return False
        item = {k: record.get(k) for k in _KEEP}
        item.update(bank_id=f"B{len(self.items) + 1:05d}-{int(time.time())}", model=model, lang=lang,
                    created=time.strftime("%Y-%m-%d %H:%M:%S"))
        with self._lock:
            self.items.append(item)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return True

    def get(self, section: str, topic: str, seen=(), seed: Optional[int] = None, min_tier: Optional[str] = None) -> Optional[dict]:
        rank = TIERS.index(min_tier) if min_tier in TIERS else -1
        pool = [i for i in self.items if i.get("section") == section and i.get("topic") == topic and i["bank_id"] not in set(seen)
                and _rank(i) >= rank and not i.get("rejected")]                  # a teacher's reject is final
        if not pool:
            return None
        return random.Random(seed).choice(pool)

    def count(self, section: str = None, topic: str = None) -> int:
        return sum(1 for i in self.items if (section is None or i.get("section") == section)
                   and (topic is None or i.get("topic") == topic))
