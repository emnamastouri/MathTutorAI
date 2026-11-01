"""
Mathematical-family registry.

§8 STEP 1 of the brief is "Select mathematical family".  A *family* is a
friendly slug ("derivatives", "integral", "complex", …) that maps onto:

*   the **topic label** (the key used by
    ``verified_generator.GENERATORS`` / the corpus ``topic`` field), and
*   the specific correct-by-construction **generator function** to invoke.

The mapping is built dynamically from the ``GENERATORS`` dict, so it
stays in sync with core/ and needs no editing when a generator is
added.  Nothing here references numeric difficulty.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Optional


# Friendly slug for each generator function.  Only functions listed
# here get a family; anything else is still reachable topic-wise.
_FN_SLUG = {
    "gen_derivative": "derivatives",
    "gen_limit": "limit",
    "gen_integral": "integral",
    "gen_integral_sequence": "integral_sequence",
    "gen_sequence": "sequence",
    "gen_exponential": "exponential",
    "gen_logarithm": "logarithm",
    "gen_exponential_law": "exponential_law",
    "gen_complex": "complex",
    "gen_space_geometry": "space_geometry",
    "gen_conic": "conic",
    "gen_similitude": "similitude",
    "gen_matrix": "matrix",
    "gen_arithmetic": "arithmetic",
    "gen_binomial": "binomial",
    "gen_stats_single": "stats_single",
    "gen_stats_regression": "stats_regression",
    # extra templates
    "gen_bijection": "bijection",
    "gen_random_variable": "random_variable",
    "gen_bayes": "bayes",
    "gen_graph_theory": "graph_theory",
    "gen_counting": "counting",
    "gen_diff_equation": "diff_equation",
}


class Family:
    __slots__ = ("slug", "topic", "fn_name", "fn")

    def __init__(self, slug, topic, fn):
        self.slug = slug
        self.topic = topic
        self.fn_name = fn.__name__
        self.fn = fn

    def __repr__(self):
        return f"Family({self.slug!r} -> {self.topic!r})"


_REGISTRY: Optional[Dict[str, Family]] = None


def build_registry() -> Dict[str, Family]:
    """Return {slug: Family}.  Requires core/ to be importable."""
    global _REGISTRY
    if _REGISTRY is not None:
        return _REGISTRY
    import verified_generator as vg
    reg: Dict[str, Family] = {}
    for topic, fns in vg.GENERATORS.items():
        for fn in fns:
            slug = _FN_SLUG.get(getattr(fn, "__name__", ""))
            if slug and slug not in reg:
                reg[slug] = Family(slug, topic, fn)
    _REGISTRY = reg
    return reg


def list_families() -> List[str]:
    return sorted(build_registry().keys())


def get_family(slug: str) -> Family:
    reg = build_registry()
    if slug not in reg:
        raise KeyError(f"unknown family {slug!r}; known: {list_families()}")
    return reg[slug]


def topic_of(slug: str) -> str:
    return get_family(slug).topic


@contextmanager
def pin_generator(family: Family):
    """Temporarily restrict a topic's generator list to this family's single
    function, so ``VerifiedGenerator.generate(topic)`` produces exactly this
    family's kind of exercise.  Restores the original list afterwards.  Safe in
    the single-threaded notebook flow; it never forks the gate logic of core/.
    """
    import verified_generator as vg
    original = vg.GENERATORS.get(family.topic)
    try:
        vg.GENERATORS[family.topic] = [family.fn]
        yield
    finally:
        if original is not None:
            vg.GENERATORS[family.topic] = original
