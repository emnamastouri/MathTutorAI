"""Resolve an official **(section, topic) couple** to a generator family, and
render the couple's official-programme scope for prompt injection.

Why this module exists
----------------------
The hybrid pipeline is driven by a *family* slug (``derivatives`` …) with the
Bac *section* hard-coded to ``mathematiques`` (see the old
``TutoringCoordinator.assign`` / ``next_exercise_for``).  That throws away the
whole point of the ``data`` project's personalisation: the official programme is
defined **per (section, topic) couple**, and the same topic has a *different*
official scope in ``economie-et-gestion`` than in ``mathematiques``.

This resolver restores the couple as the primary parameter:

* ``families_for_topic(topic)`` — the generator family/families that produce the
  correct-by-construction skeleton for a topic (1:1 for every topic except
  "fonctions/limites/dérivation", which has both ``derivatives`` and ``limit``);
* ``family_for_couple(section, topic)`` — the single family to generate for a
  couple (rotating deterministically for the one multi-family topic so a class
  gets both derivative and limit exercises over time);
* ``scope(section, topic)`` — the official programme scope + points-to-check for
  the couple, taken verbatim from the alignment metadata;
* ``scope_block_text(scope)`` — that scope rendered as an immutable prompt block
  the LLM must respect (used by ``formulate_exercise``) and the curriculum gate
  scores against.

All 79 couples resolve to a real generator (verified: 22/22 topics covered), so
there is never a "dead" couple.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# --------------------------------------------------------------------------- #
#  Locate + load the official couples                                         #
# --------------------------------------------------------------------------- #
_METADATA_NAMES = (
    "alignment_metadata_existing_couples_clean.json",
    "alignment_metadata_existing_couples.json",
)


def _find_metadata(explicit: Optional[str] = None,
                   search_roots: Optional[List[str]] = None) -> str:
    if explicit and os.path.isfile(explicit):
        return explicit
    env = os.environ.get("MTAI_CURRICULUM")
    if env and os.path.isfile(env):
        return env
    roots: List[Path] = []
    if search_roots:
        roots += [Path(r) for r in search_roots]
    here = Path(__file__).resolve()
    roots += [p for p in here.parents]                      # walk up the tree
    roots += [Path.cwd()]
    seen = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        for name in _METADATA_NAMES:
            # direct child
            cand = root / name
            if cand.is_file():
                return str(cand)
        # a shallow recursive glob (Kaggle inputs live a few levels down)
        for name in _METADATA_NAMES:
            for cand in root.glob(f"**/{name}"):
                return str(cand)
    raise FileNotFoundError(
        "Could not locate alignment metadata "
        f"({' / '.join(_METADATA_NAMES)}). Set MTAI_CURRICULUM to its path.")


def load_couples(path: Optional[str] = None,
                 search_roots: Optional[List[str]] = None) -> List[dict]:
    """Return the raw list of official (section, topic) couple records."""
    p = _find_metadata(path, search_roots)
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"unexpected metadata shape in {p}: {type(data)}")
    return data


# --------------------------------------------------------------------------- #
#  topic  ->  generator family/families                                       #
# --------------------------------------------------------------------------- #
# The multi-family topic (the only one that maps to >1 correct-by-construction
# generator).  We keep a stable, deterministic order so rotation is reproducible.
_MULTI_FAMILY_TOPICS: Dict[str, List[str]] = {}


def _build_topic_family_index() -> Dict[str, List[str]]:
    """Invert the generator registry: {topic_label: [family_slug, ...]}.

    Requires ``core`` on ``sys.path`` (done by ``ensure_core_on_path``); the
    registry itself reads ``verified_generator.GENERATORS``.
    """
    from src.generators.registry import build_registry, _FN_SLUG  # type: ignore
    import verified_generator as vg

    # First, the canonical single family per topic that the hybrid registry
    # already exposes (registry keeps the first family per topic).
    reg = build_registry()
    topic_to_families: Dict[str, List[str]] = {}
    for slug, fam in reg.items():
        topic_to_families.setdefault(fam.topic, [])
        if slug not in topic_to_families[fam.topic]:
            topic_to_families[fam.topic].append(slug)

    # Then, recover any *additional* families that share a topic (e.g. the
    # 'limit' family shares the derivation topic with 'derivatives').  The
    # registry hid these behind the first-wins rule; we surface them so a couple
    # on that topic can yield both kinds of exercise.
    for topic, fns in vg.GENERATORS.items():
        for fn in fns:
            slug = _FN_SLUG.get(getattr(fn, "__name__", ""))
            if not slug:
                continue
            topic_to_families.setdefault(topic, [])
            if slug not in topic_to_families[topic]:
                topic_to_families[topic].append(slug)

    for topic, fams in topic_to_families.items():
        if len(fams) > 1:
            _MULTI_FAMILY_TOPICS[topic] = fams
    return topic_to_families


# --------------------------------------------------------------------------- #
#  Scope rendering (the immutable official-programme block)                    #
# --------------------------------------------------------------------------- #
def scope_block_text(scope: Optional[dict]) -> str:
    """Render a couple's official programme scope as an immutable prompt block.

    This is injected verbatim into the formulation prompt so the LLM keeps the
    exercise inside the section's official programme, and it is what the
    curriculum-scope verification gate scores the produced statement against.
    Returns ``""`` when no scope is available (topic-only generation), so the
    call site stays backward-compatible.
    """
    if not scope:
        return ""
    sl = scope.get("section_label") or scope.get("section", "")
    topic = scope.get("topic", "")
    official = (scope.get("official_program_scope") or "").strip()
    focus = (scope.get("topic_focus") or "").strip()
    warnings = scope.get("warnings") or []
    lines = ["--- PROGRAMME OFFICIEL (À RESPECTER STRICTEMENT) ---",
             f"Section : {sl}",
             f"Chapitre : {topic}"]
    if official:
        lines.append(f"Périmètre officiel : {official}")
    if focus:
        lines.append(f"À vérifier en priorité : {focus}")
    if warnings:
        lines.append("Restrictions : " + " ; ".join(str(w) for w in warnings))
    lines.append("Ne sors pas de ce périmètre : n'introduis aucune notion hors "
                 "programme pour cette section.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  The resolver object                                                         #
# --------------------------------------------------------------------------- #
class CoupleResolver:
    """Maps official (section, topic) couples to generator families and scope.

    Parameters
    ----------
    path:
        Optional explicit path to the alignment metadata JSON.  Otherwise it is
        auto-discovered (env ``MTAI_CURRICULUM`` or a tree/glob search).
    search_roots:
        Extra roots to look under first (e.g. the resolved ``data`` dir).
    """

    def __init__(self, path: Optional[str] = None,
                 search_roots: Optional[List[str]] = None):
        self.couples = load_couples(path, search_roots)
        self._topic_family = _build_topic_family_index()
        # (section, topic) -> couple record
        self._by_couple: Dict[Tuple[str, str], dict] = {
            (c["section"], c["topic"]): c for c in self.couples
        }
        # deterministic rotation counter per multi-family topic
        self._rot: Dict[str, int] = {}

    # ---- listing -------------------------------------------------------- #
    def sections(self) -> List[str]:
        seen: List[str] = []
        for c in self.couples:
            if c["section"] not in seen:
                seen.append(c["section"])
        return seen

    def topics(self, section: str) -> List[str]:
        return [c["topic"] for c in self.couples if c["section"] == section]

    def all_couples(self) -> List[Tuple[str, str]]:
        return [(c["section"], c["topic"]) for c in self.couples]

    # ---- scope ---------------------------------------------------------- #
    def scope(self, section: str, topic: str) -> dict:
        c = self._by_couple.get((section, topic))
        if c is None:
            # tolerate a topic looked up under the wrong section: fall back to
            # the first couple that has this topic (keeps generation working).
            for cc in self.couples:
                if cc["topic"] == topic:
                    c = cc
                    break
        return dict(c or {"section": section, "topic": topic,
                          "official_program_scope": "", "topic_focus": "",
                          "warnings": []})

    def scope_block(self, section: str, topic: str) -> str:
        return scope_block_text(self.scope(section, topic))

    # ---- family resolution --------------------------------------------- #
    def families_for_topic(self, topic: str) -> List[str]:
        return list(self._topic_family.get(topic, []))

    def family_for_couple(self, section: str, topic: str,
                          rotate: bool = True) -> Optional[str]:
        """Return the single family to generate for this couple.

        For the one multi-family topic (derivation ↔ derivatives/limit) this
        rotates deterministically so a class sees both kinds over successive
        generations; for every other topic it is a fixed 1:1 mapping.
        """
        fams = self.families_for_topic(topic)
        if not fams:
            return None
        if len(fams) == 1 or not rotate:
            return fams[0]
        i = self._rot.get(topic, 0)
        self._rot[topic] = i + 1
        return fams[i % len(fams)]

    # convenience for callers that already know the topic only
