"""Masked caches (v4 cell 6): per-layer, per-head attention biases over the cached document tokens, the exact
test-time cache for a level plan, and the soft training cache."""
from __future__ import annotations

import torch

from .allocation import LEVEL_BITS
from .quant import fake_quant


class Masked:
    """Gives every layer its own per-head attention bias over the cached document tokens
    (log keep-probability in training; 0 or -1e4 at test). Masking a token out is exactly equivalent to
    removing it (checked in the sanity checks). Works for any batch size."""

    def __init__(self, rt, bias, N):
        self.rt, self.bias, self.N = rt, bias, N

    def __enter__(self):
        self.handles = [layer.self_attn.register_forward_pre_hook(self._hook(l), with_kwargs=True)
                        for l, layer in enumerate(self.rt.model.model.layers)]

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()

    def _hook(self, l):
        rt = self.rt
        G, HQ, DEV = rt.G, rt.HQ, rt.DEV

        def hook(mod, args, kwargs):
            hs = kwargs["hidden_states"]
            B, q, dt = hs.shape[0], hs.shape[1], hs.dtype
            b = self.bias[l].to(dt).repeat_interleave(G, 0)            # [HQ, N]
            causal = torch.full((q, q), torch.finfo(dt).min, device=DEV, dtype=dt).triu(1)
            kwargs["attention_mask"] = torch.cat([b[None, :, None, :].expand(B, HQ, q, self.N),
                                                  causal[None, None].expand(B, HQ, q, q)], -1)
            return args, kwargs
        return hook


def soft_cache(cache, p, sink):
    """Training cache: each token is a p-weighted mix of its int2/int4/int8 versions, and its attention is
    down-weighted by its keep-probability. (Keys quantized in groups of 32 neighbouring tokens.)"""
    S = sink
    out, bias = [], []
    for l, (k, v) in enumerate(cache):
        w = p[l][..., 1:] / p[l][..., 1:].sum(-1, keepdim=True).clamp(min=1e-9)   # [KVH, N-S, 3]
        kq = [fake_quant(k, b, 2)[:, :, S:] for b in LEVEL_BITS[1:]]
        vq = [fake_quant(v, b, 3)[:, :, S:] for b in LEVEL_BITS[1:]]
        ks = sum(w[None, :, :, i, None] * kq[i] for i in range(3))
        vs = sum(w[None, :, :, i, None] * vq[i] for i in range(3))
        out.append((torch.cat([k[:, :, :S], ks.to(k.dtype)], 2), torch.cat([v[:, :, :S], vs.to(v.dtype)], 2)))
        keep = (1 - p[l][..., 0]).clamp(min=1e-9).log().clamp(min=-30)
        bias.append(torch.cat([torch.zeros_like(keep[:, :S]), keep], 1))
    return tuple(out), bias


def hard_cache(cache, levels):
    """Exact test-time cache: each precision group of each head quantized on its own (like compress()),
    evicted tokens (level 0) masked out, level 4 / sinks (-1) left at full precision."""
    out, bias = [], []
    KVH = cache[0][0].shape[1]
    for l, (k, v) in enumerate(cache):
        k2, v2 = k.clone(), v.clone()
        for h in range(KVH):
            for lev in (1, 2, 3):
                idx = (levels[l, h] == lev).nonzero()[:, 0]
                if len(idx):
                    k2[0, h, idx] = fake_quant(k[0, h, idx], LEVEL_BITS[lev], 0)
                    v2[0, h, idx] = fake_quant(v[0, h, idx], LEVEL_BITS[lev], 1)
        out.append((k2, v2))
        bias.append(torch.where(levels[l] == 0, -1e4, 0.0).to(k.dtype))
    return tuple(out), bias
