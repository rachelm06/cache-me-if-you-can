"""Allocation rules (v4 cell 11): (doc, budget) -> compressed cache (+ mask), memory used, share of KV slots kept."""
from ..allocation import (LEVEL_OF, compress, cost, fit_alloc, global_levels, levels_from_alloc,  # noqa: F401
                          pyramid_alloc)
from ..masking import hard_cache
from ..quant import RECIPES
from .base import register_alloc


def masked(d, levels, mem):
    hc, hb = hard_cache(d.cache, levels)
    return dict(cache=hc, bias=hb, mem=mem, kept=(levels != 0).float().mean().item())


@register_alloc("uniform")
def uniform(ctx, scorer, recipe):
    """Same number of tokens in every layer and KV head (tokens physically removed)."""
    bits = RECIPES[recipe]

    def build(d, budget):
        comp, mem = compress(ctx.rt, d.cache, d.score(scorer), budget, [(bits, 1.0)])
        return dict(cache=comp, bias=None, mem=mem, kept=comp[0][0].shape[2] / d.N)
    return build


@register_alloc("global")
def global_topk(ctx, scorer, recipe):
    """One threshold across all layers and KV heads."""
    bits = RECIPES[recipe]
    return lambda d, budget: masked(d, *global_levels(d.score(scorer), budget, bits, ctx.sink))


@register_alloc("pyramid")
def pyramid(ctx, scorer, recipe):
    """Hand-designed (PyramidKV-style) layer budgets."""
    bits, rt = RECIPES[recipe], ctx.rt

    def build(d, budget):
        shape = pyramid_alloc(budget, d.N, bits, rt.NL, rt.KVH, rt.cfg["pyramid_beta"], ctx.sink, rt.DEV)
        return masked(d, *levels_from_alloc(d.score(scorer), shape, bits, ctx.sink))
    return build


def _head_chosen(ctx, equal_layers):
    S = ctx.sink

    def build(d, budget):
        levels, mem = d.head_plan(budget, equal_layers)
        p = masked(d, levels, mem)
        if not equal_layers:
            p["alloc"] = alloc_stats(levels, S)
        return p
    return build


def alloc_stats(levels, sink):
    """Per-slot memory and level shares of a precision-head plan (saved to alloc/<ds>_<seed>.pt)."""
    lv = levels[:, :, sink:]
    return dict(per_slot=cost(levels.device)[lv].mean(-1).cpu().numpy(),
                **{n: (lv == k).float().mean().item() for k, n in enumerate(["evict", "int2", "int4", "int8"])})


@register_alloc("head-chosen", requires_heads=True)
def head_chosen(ctx, scorer, recipe):
    """The precision head picks evict/int2/int4/int8 per token."""
    return _head_chosen(ctx, False)


@register_alloc("head-chosen equal layers", requires_heads=True)
def head_chosen_equal(ctx, scorer, recipe):
    """Ablation: the same head, but every layer and KV head gets the same memory."""
    return _head_chosen(ctx, True)


@register_alloc("head split", requires_heads=True)
def head_split(ctx, scorer, recipe):
    """The head's per-document memory per layer/head, learned ranking, one precision."""
    bits, S = RECIPES[recipe], ctx.sink

    def build(d, budget):
        split = cost(d.rt.DEV)[d.head_plan(budget)[0][:, :, S:]].mean(-1)
        return masked(d, *levels_from_alloc(d.score(scorer), fit_alloc(split, budget, d.N, bits, S), bits, S))
    return build


@register_alloc("fixed split", requires_heads=True)
def fixed_split(ctx, scorer, recipe):
    """ONE average layer split for every document (from SQuAD training documents), learned ranking, one precision."""
    bits, S = RECIPES[recipe], ctx.sink
    return lambda d, budget: masked(d, *levels_from_alloc(
        d.score(scorer), fit_alloc(ctx.fixed_split(budget), budget, d.N, bits, S), bits, S))
