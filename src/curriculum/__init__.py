"""Curriculum couple layer — the (section, topic) personalisation backbone.

This package makes the **official Tunisian Bac programme** the driving parameter
of generation.  The merged system does not pick a bare mathematical *family*
(with ``section`` defaulting to ``mathematiques``); it
picks an official **(section, topic) couple** from
``alignment_metadata_existing_couples_clean.json`` (79 couples across 6
sections), resolves it to the correct-by-construction generator, and injects the
couple's *official programme scope* + *points to check* into the LLM formulation
and into a curriculum-scope verification gate.
"""
from .resolver import (
    CoupleResolver,
    load_couples,
    scope_block_text,
)

__all__ = ["CoupleResolver", "load_couples", "scope_block_text"]
