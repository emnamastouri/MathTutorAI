"""Per-skill mastery tracking (Bayesian knowledge tracing) and a next-exercise policy.

Skills are the official topics of the student's section.  ``LearnerModel`` keeps P(mastered) per skill with the standard
BKT update (Corbett & Anderson, 1995): observation step with slip/guess, then learning transition.  ``recommend`` picks the
next skill: among skills not yet mastered (P < 0.95) whose prerequisites are mastered (P >= 0.8), the one with the lowest
mastery; if none is unlocked, the unmastered prerequisite with the lowest mastery.  The prerequisite graph below was written by
the project from the programme's topic order (it is not an official document).
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

PARAMS = {"p_init": 0.2, "p_learn": 0.25, "p_slip": 0.1, "p_guess": 0.2}
MASTERED, UNLOCK = 0.95, 0.8

# prerequisite keywords: a topic containing the key needs every topic containing one of the values
PREREQ = {
    "fonction exponentielle": ["fonctions, limites, continuité"],
    "fonction logarithme": ["fonctions, limites, continuité"],
    "fonctions réciproques": ["fonctions, limites, continuité"],
    "intégrales, primitives": ["fonctions, limites, continuité"],
    "suites définies par une intégrale": ["intégrales, primitives", "suites numériques"],
    "équations différentielles": ["fonction exponentielle"],
    "variables aléatoires": ["dénombrement"],
    "loi binomiale": ["dénombrement"],
    "conditionnement": ["dénombrement"],
    "loi exponentielle": ["intégrales, primitives", "variables aléatoires"],
    "similitudes": ["nombres complexes"],
    "coniques": ["géométrie dans l'espace", "nombres complexes"],
}


def prerequisites(topic: str, skills: List[str]) -> List[str]:
    out = []
    for key, needs in PREREQ.items():
        if key in topic:
            out += [s for s in skills if s != topic and any(n in s for n in needs)]
    return sorted(set(out))


class LearnerModel:
    def __init__(self, path: Optional[str] = None, params: Optional[dict] = None):
        self.path = Path(path) if path else None
        self.p = dict(PARAMS, **(params or {}))
        self.state: Dict[str, Dict[str, float]] = {}
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))

    def mastery(self, student: str, skill: str) -> float:
        return self.state.get(student, {}).get(skill, self.p["p_init"])

    def update(self, student: str, skill: str, correct: bool) -> float:
        p, s, g, t = self.mastery(student, skill), self.p["p_slip"], self.p["p_guess"], self.p["p_learn"]
        post = p * (1 - s) / (p * (1 - s) + (1 - p) * g) if correct else p * s / (p * s + (1 - p) * (1 - g))
        new = post + (1 - post) * t
        with self._lock:
            self.state.setdefault(student, {})[skill] = new
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
        return new

    def recommend(self, student: str, skills: List[str]) -> Optional[str]:
        open_ = [k for k in skills if self.mastery(student, k) < MASTERED]
        if not open_:
            return None
        unlocked = [k for k in open_ if all(self.mastery(student, q) >= UNLOCK for q in prerequisites(k, skills))]
        pool = unlocked or [q for k in open_ for q in prerequisites(k, skills) if self.mastery(student, q) < UNLOCK] or open_
        return min(pool, key=lambda k: (self.mastery(student, k), skills.index(k)))

    def report(self, student: str, skills: List[str]) -> List[dict]:
        return [{"skill": k, "mastery": round(self.mastery(student, k), 3), "mastered": self.mastery(student, k) >= MASTERED,
                 "prerequisites": prerequisites(k, skills)} for k in skills]


def default_path() -> str:
    root = Path(__file__).resolve().parents[1]
    return os.environ.get("MTAI_LEARNER_MODEL") or str(root / "state" / "learner_model.json")
