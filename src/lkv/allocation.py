"""Memory plans: fixed-recipe compression and the allocation rules (v4 cells 5 and 6).

A cache is a tuple over layers of (keys, values), each [1, KVH, tokens, head_dim]. Levels are [NL, KVH, N] ints:
-1 = sink (fp16), 0 = evicted, 1/2/3 = int2/int4/int8, 4 = kept at full precision.
Every function is a verbatim port; the notebook's globals come from `rt` (Runtime) or explicit arguments.
"""
from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from .quant import fake_quant, ratio

LEVEL_BITS = [0, 2, 4, 8]                       # level 0 = evict
LEVEL_OF = {2: 1, 4: 2, 8: 3, 16: 4}            # level 4 = kept at full precision (hard_cache leaves it unquantized)


@functools.lru_cache(maxsize=None)
def _cost(device: str) -> torch.Tensor:
    return torch.tensor([0.0] + [ratio(b) for b in LEVEL_BITS[1:]], device=device)


def cost(device) -> torch.Tensor:
    """COST[level] = memory per token relative to fp16 (evict, int2, int4, int8)."""
    return _cost(str(device))


# ---- cell 5: fixed recipes ----
def plan(budget, recipe, N, sink):
    """Token counts per precision tier so that the cache uses `budget` of full fp16 memory."""
    S = sink
    c = sum(share * ratio(b) for b, share in recipe)
    n = int(min(N - S, max(0.0, (budget * N - S) / c)))
    counts = [int(share * n) for _, share in recipe]
    counts[-1] += n - sum(counts)
    return counts, (S + sum(c_ * ratio(b) for c_, (b, _) in zip(counts, recipe))) / N


def compress(rt, cache, scores, budget, recipe):
    """Keep sink tokens in fp16; rank the rest by `scores` [NL, KVH, N] per layer and head; fill the
    precision tiers in order; evict the rest. Same counts in every layer and head."""
    N, S, KVH = cache[0][0].shape[2], rt.cfg["sink"], rt.KVH
    counts, mem = plan(budget, recipe, N, S)
    out = []
    for l, (k, v) in enumerate(cache):
        order = scores[l][:, S:].argsort(-1, descending=True) + S
        ks, vs, start = [k[:, :, :S]], [v[:, :, :S]], 0
        for c, (b, _) in zip(counts, recipe):
            if c == 0:
                continue
            idx = order[:, start:start + c].sort(-1).values
            start += c
            gi = idx[None, :, :, None].expand(1, KVH, c, k.shape[-1])
            ks.append(fake_quant(k.gather(2, gi), b, dim=2))
            vs.append(fake_quant(v.gather(2, gi), b, dim=3))
        out.append((torch.cat(ks, 2).contiguous(), torch.cat(vs, 2).contiguous()))
    return tuple(out), mem


def pool(s, k):
    """SnapKV-style max-pooling of scores over neighbouring tokens (k = cfg["pool"])."""
    return F.max_pool1d(s, k, stride=1, padding=k // 2) if k > 1 else s


# ---- cell 6: precision-head plans ----
def per_token_target(budget, N, sink):
    """Average cost per non-sink token that makes total memory = budget (sinks cost 1 each)."""
    S = sink
    return max(0.0, (budget * N - S) / (N - S))


def solve_mu(cost_fn, target, iters=40):
    """Smallest mu >= 0 with cost_fn(mu) <= target (cost_fn decreases with mu)."""
    if cost_fn(0.0) <= target:
        return 0.0
    lo, hi = 0.0, 1.0
    while cost_fn(hi) > target and hi < 1e6:
        hi *= 2
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cost_fn(mid) > target else (lo, mid)
    return hi


def _pick(us, target):
    C = cost(us.device)
    mu = solve_mu(lambda m: C[(us - m * C).argmax(-1)].mean().item(), target)
    return (us - mu * C).argmax(-1)


def hard_plan(u, budget, sink, equal_layers=False):
    """Levels [NL, KVH, N] (-1 = sink, fp16) and memory used. equal_layers=True gives every layer and
    head the same memory (ablation: per-token choices only, no layer allocation)."""
    S, N = sink, u.shape[2]
    NL, KVH = u.shape[0], u.shape[1]
    us, target = u[:, :, S:], per_token_target(budget, N, S)
    if equal_layers:
        lv = torch.stack([torch.stack([_pick(us[l, h], target) for h in range(KVH)]) for l in range(NL)])
    else:
        lv = _pick(us, target)
    levels = torch.cat([torch.full_like(lv[:, :, :S], -1), lv], -1)
    return levels, (S + (N - S) * cost(u.device)[lv].mean().item()) / N


def soft_plan(u, budget, tau, sink):
    """Soft version for training: probabilities over levels [NL, KVH, N-S, 4], expected memory = budget."""
    S, N = sink, u.shape[2]
    C = cost(u.device)
    us = u[:, :, S:].detach()
    mu = solve_mu(lambda m: (((us - m * C) / tau).softmax(-1) * C).sum(-1).mean().item(),
                  per_token_target(budget, N, S))
    return ((u[:, :, S:] - mu * C) / tau).softmax(-1)


def levels_from_alloc(scores, alloc_lh, bits, sink):
    """Uneven memory per layer/head with ONE fixed precision: slot (l, h) gets average cost alloc_lh[l, h]
    per non-sink token, spent on its top tokens by `scores` at `bits`. Returns levels and memory used."""
    S, N = sink, scores.shape[-1]
    n = (alloc_lh / ratio(bits) * (N - S)).floor().long().clamp(0, N - S)            # tokens per slot
    order = scores[:, :, S:].argsort(-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(N - S, device=scores.device).expand_as(order))
    lv = torch.where(rank < n[..., None], LEVEL_BITS.index(bits), 0)
    levels = torch.cat([torch.full_like(lv[:, :, :S], -1), lv], -1)
    return levels, (S + (N - S) * cost(scores.device)[lv].mean().item()) / N


def fit_alloc(shape_lh, budget, N, bits, sink):
    """Scale a memory shape [NL, KVH] so its average equals the budget, capping each slot at 'every token
    kept at `bits`' and handing the excess to the other slots."""
    cap, target = ratio(bits), per_token_target(budget, N, sink)
    shape_lh = shape_lh.float().clamp(min=0) + 1e-9
    lo, hi = 0.0, 1.0
    while (hi * shape_lh).clamp(max=cap).mean().item() < target and hi < 1e9:
        hi *= 2
    for _ in range(60):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if (c * shape_lh).clamp(max=cap).mean().item() < target else (lo, c)
    return (lo * shape_lh).clamp(max=cap)


def pyramid_alloc(budget, N, bits, NL, KVH, beta, sink, device):
    """PyramidKV-style layer budgets: linear in depth, (1+beta)x average at layer 0 down to (1-beta)x at the
    last layer, scaled so the average equals the budget."""
    w = 1 + beta * (1 - 2 * torch.arange(NL, device=device) / (NL - 1))
    return fit_alloc(w[:, None].expand(NL, KVH), budget, N, bits, sink)


def global_levels(scores, budget, bits, sink):
    """Global top-k over ALL layers and KV heads at one precision: KVzip's native allocation (non-layerwise), and
    AdaKV-style head budgets extended across layers. Heads and layers whose tokens score higher keep more of them.
    Memory = budget up to one token of rounding (less if every token already fits)."""
    NL, KVH = scores.shape[0], scores.shape[1]
    S, N = sink, scores.shape[-1]
    rest = scores[:, :, S:].float()
    total = NL * KVH * N
    count = int(max(0.0, budget * total - NL * KVH * S) / ratio(bits))
    count = min(count, rest.numel())
    sel = torch.zeros(rest.numel(), dtype=torch.bool, device=scores.device)
    if count:
        sel[rest.flatten().topk(count).indices] = True
    lv = torch.where(sel.view_as(rest), LEVEL_OF[bits], 0)
    levels = torch.cat([torch.full_like(lv[:, :, :S], -1), lv], -1)
    return levels, (NL * KVH * S + count * ratio(bits)) / total
