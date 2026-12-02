"""RDKV-style rate-distortion allocation (https://arxiv.org/html/2605.08317v1#S3) with this repo's quantizer (v4 cell
10): channel-wise key precision, token-wise value precision, shared token eviction. Used as `alloc: rd` with token
weights from `rd_probe` (scorer name "rdkv") or any other scorer (e.g. "kvzip" = KVzip + RD allocation)."""
from __future__ import annotations

import functools
import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from ..io import save_atomic
from ..quant import fake_quant, ratio
from .base import register_alloc
from .builders import masked  # noqa: F401

RD_BITS = (0, 2, 4, 8, 16)


@functools.lru_cache(maxsize=None)
def _rates(device: str):
    return torch.tensor([0.0] + [16 * ratio(b) for b in RD_BITS[1:]], device=device)


def rd_sink(tok):
    """Length of the protected chat prefix (everything before the user's text)."""
    probe = "RDKV prefix probe"
    return len(tok.encode(tok.apply_chat_template([{"role": "user", "content": probe}], tokenize=False,
                                                  add_generation_prompt=True).split(probe, 1)[0],
                          add_special_tokens=False))


@torch.no_grad()
def rd_calibrate(ctx):
    """Fit per-axis normalized MSE for the actual quantizer on SQuAD training prefixes (saved, so done once).
    Workers only read rd_curves.pt; `prepare` writes it."""
    rt, path = ctx.rt, ctx.run.rd_curves
    if os.path.exists(path):
        return torch.load(path, map_location=rt.DEV)
    if not ctx.allow_write:
        raise RuntimeError(f"{path} missing: run `lkv prepare` first")
    DEV, sink = rt.DEV, rd_sink(rt.tok)
    errors = torch.zeros((2, 3), device=DEV)
    counts = torch.zeros(2, device=DEV)
    for i in range(rt.cfg["rd_cal_docs"]):
        ids = rt.prefix_ids(ctx.squad_task.make_doc("train", 72_000 + i)[0])
        prefix = DynamicCache(config=rt.model.config)
        rt.model.model(input_ids=torch.tensor([ids], device=DEV), past_key_values=prefix, use_cache=True)
        for keys, values in prefix.to_legacy_cache():
            for axis, (tensor, dim) in enumerate(((keys[:, :, sink:], 2), (values[:, :, sink:], 3))):
                reference = tensor.float()
                variance = (reference - reference.mean(dim, keepdim=True)).square().mean(dim).clamp_min(1e-8)
                for j, bits in enumerate(RD_BITS[1:-1]):
                    mse = (fake_quant(tensor, bits, dim).float() - reference).square().mean(dim)
                    errors[axis, j] += (mse / variance).sum()
                counts[axis] += variance.numel()
    curves = (errors / counts[:, None]).clamp(0, 1).cummin(dim=1).values
    curves = torch.cat((torch.ones_like(curves[:, :1]), curves, torch.zeros_like(curves[:, :1])), dim=1)
    save_atomic(curves, path)
    return curves


def rd_choose(weights, bit_cap, epsilon, NL, KVH):
    """Per-head Lagrangian bit allocation, with a feasible lower-budget tie break."""
    DEV = weights.device
    RD_RATES = _rates(str(DEV))
    weights = weights.float().flatten(0, 1)
    tie_break = torch.linspace(1.0, 1.00002, weights.shape[-1], device=DEV)   # lets the budget split equal weights
    weights = weights * tie_break
    distortion = weights[..., None] * epsilon
    lo = torch.zeros_like(bit_cap)
    hi = weights.amax(-1).clamp_min(1e-8) + 1.0
    choice = torch.zeros_like(weights, dtype=torch.long)
    for _ in range(35):
        level = (lo + hi) / 2
        proposal = (distortion + level[:, None, None] * RD_RATES).argmin(dim=-1)
        fits = RD_RATES[proposal].sum(dim=-1) <= bit_cap
        choice = torch.where(fits[:, None], proposal, choice)
        hi = torch.where(fits, level, hi)
        lo = torch.where(fits, lo, level)
    return choice.view(NL, KVH, -1)


def rd_plan(token_scores, channel_scores, budget, curves, sink, NL, KVH):
    DEV = token_scores.device
    RD_RATES = _rates(str(DEV))
    length, dim = token_scores.shape[-1], channel_scores.shape[-1]
    side_cap = 16 * (budget * length - sink)
    if side_cap <= 0:
        raise ValueError("The budget does not cover the protected prefix.")
    v_levels = rd_choose(token_scores[..., sink:], torch.full((NL * KVH,), side_cap, device=DEV), curves[1], NL, KVH)
    retained = (v_levels > 0).sum(dim=-1)
    k_cap = side_cap * dim / retained.flatten().clamp_min(1)
    k_levels = rd_choose(channel_scores, k_cap, curves[0], NL, KVH)
    v_used = RD_RATES[v_levels].sum(dim=-1) * dim
    k_used = RD_RATES[k_levels].sum(dim=-1) * retained
    denom = 2 * 16 * NL * KVH * length * dim
    mem = ((k_used + v_used).sum().item() + 2 * 16 * sink * dim * NL * KVH) / denom
    return k_levels.cpu().numpy(), v_levels, mem


def rd_cache(cache, k_levels, v_levels, sink):
    """Apply channel-wise K precision, token-wise V precision and a shared token eviction mask."""
    compressed, bias = [], []
    KVH = cache[0][0].shape[1]
    for l, (key, value) in enumerate(cache):
        DEV = key.device
        keys, values = torch.zeros_like(key), torch.zeros_like(value)
        keys[:, :, :sink] = key[:, :, :sink]
        values[:, :, :sink] = value[:, :, :sink]
        for h in range(KVH):
            keep = (v_levels[l, h] > 0).nonzero().flatten()
            indices = keep + sink
            kept_keys = key[0, h, indices]
            for level, bits in enumerate(RD_BITS[1:], 1):
                columns = torch.as_tensor(np.flatnonzero(k_levels[l, h] == level), device=DEV)
                if columns.numel():
                    keys[0, h, indices[:, None], columns] = fake_quant(kept_keys[:, columns], bits, 0)
                rows = indices[v_levels[l, h, keep] == level]
                if rows.numel():
                    values[0, h, rows] = fake_quant(value[0, h, rows], bits, 1)
        compressed.append((keys, values))
        bias.append(F.pad(torch.where(v_levels[l] > 0, 0.0, -1e4), (sink, 0), value=0.0))
    return tuple(compressed), bias


@register_alloc("rd")
def rd(ctx, scorer, recipe):
    """RDKV-style rate-distortion allocation over the given token weights ("rdkv" = RDKV's own probe)."""
    token_scorer = "rd_probe" if scorer == "rdkv" else scorer
    rt = ctx.rt
    sink = rd_sink(rt.tok)

    def build(d, budget):
        k_levels, v_levels, mem = rd_plan(d.score(token_scorer), d.rec["rd_channels"].to(rt.DEV), budget,
                                          ctx.rd_curves, sink, rt.NL, rt.KVH)
        prefix, bias = rd_cache(d.cache, k_levels, v_levels, sink)
        kept = ((v_levels > 0).sum().item() + rt.NL * rt.KVH * sink) / (rt.NL * rt.KVH * d.N)
        return dict(cache=prefix, bias=bias, mem=mem, kept=kept)
    return build
