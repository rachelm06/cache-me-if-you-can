"""Compression methods: an allocation rule ("alloc") applied to a token scorer at a precision recipe.

A method variant is a Unit(scorer, alloc, recipe, build) where build(doc, budget) returns
    dict(cache=..., bias=None | per-layer attention biases, mem=memory used / fp16, kept=share of KV slots kept)
and optionally "alloc" (per-slot memory stats, saved to alloc/<ds>_<seed>.pt).

Add an allocation rule with

    @register_alloc("my-rule", requires_heads=False)
    def my_rule(ctx, scorer, recipe):        # ctx: MethodContext (rt, sink, fixed split, RD curves...)
        def build(d, budget): ...
        return build

and list (scorer, alloc, recipe) in a roster YAML (configs/rosters/).
"""
from .base import ALLOCS, FULL_UNIT, MethodContext, Unit, make_roster, register_alloc  # noqa: F401
from . import builders, rdkv  # noqa: F401  (register the built-in rules)
