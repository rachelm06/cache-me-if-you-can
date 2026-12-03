"""Diagnostic for sanity check e): is the batched-vs-single NLL gap on masked/quantized caches a kernel-numerics effect
or a bug in batching? Same document as the sanity checks (SQuAD train seed 100+). For several caches it compares
single-question asks with batched asks under: the default bf16 SDPA kernels, the math SDPA kernel, eager attention,
a single question right-padded to the batch's length, a batched rerun (determinism), and the whole model in fp32.

    python scripts/diag_batching.py            (GPU; ~5 min)
"""
import json
import sys
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import DynamicCache

from lkv.allocation import compress, hard_plan, pool
from lkv.config import load_config
from lkv.heads import load_heads
from lkv.masking import Masked, hard_cache
from lkv.passes import bundle
from lkv.runtime import Runtime
from lkv.tasks import make_task


def forward(rt, cache, N, chunk, pad_to=None):
    """Teacher-forced NLL/exact for a chunk of questions in one forward pass, right-padded to pad_to (or the longest)."""
    seqs = [c + a for c, a in chunk]
    B, L = len(seqs), max(pad_to or 0, max(map(len, seqs)))
    pad = rt.tok.pad_token_id if rt.tok.pad_token_id is not None else 0
    x = torch.full((B, L), pad, dtype=torch.long, device=rt.DEV)
    for j, s in enumerate(seqs):
        x[j, :len(s)] = torch.tensor(s, device=rt.DEV)
    past = DynamicCache.from_legacy_cache(tuple((k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in cache))
    pos = torch.arange(N, N + L, device=rt.DEV)[None].repeat(B, 1)
    logits = rt.model(x, past_key_values=past, position_ids=pos, use_cache=True).logits
    out = []
    for j, (c, a) in enumerate(chunk):
        lg = logits[j, len(c) - 1:len(c) + len(a) - 1].float()
        t = torch.tensor(a, device=rt.DEV)
        out.append((F.cross_entropy(lg, t).item(), bool((lg.argmax(-1) == t).all())))
    return out


def single(rt, cache, N, qs, pad_to=None):
    return [forward(rt, cache, N, [q], pad_to)[0] for q in qs]


def batched(rt, cache, N, qs, bs=8):
    return [r for i in range(0, len(qs), bs) for r in forward(rt, cache, N, qs[i:i + bs])]


def gap(a, b):
    rel = max(abs(x[0] - y[0]) / max(1.0, x[0]) for x, y in zip(a, b))
    flips = sum(x[1] != y[1] for x, y in zip(a, b))
    return rel, flips


@torch.no_grad()
def main():
    cfg = load_config("multihop")
    rt = Runtime(cfg)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    squad = make_task("squad", rt, cfg)
    for s in range(100, 120):
        b, _ = bundle(rt, squad, "train", s, squad.grade)
        if b and len(b["qs"]) >= 3:
            break
    cache, N, qs, S = b["cache"], b["N"], b["qs"], cfg["sink"]
    NL, KVH, DEV = rt.NL, rt.KVH, rt.DEV
    L = max(len(c) + len(a) for c, a in qs)
    print(f"document seed {s}: N={N}, {len(qs)} questions, longest {L} tokens", flush=True)
    _, alloc = load_heads(rt)
    caches = {"full": (cache, None),
              "int2 top 10%": (compress(rt, cache, pool(b["snap"], cfg["pool"]), 0.10, [(2, 1.0)])[0], None)}
    for seed in range(4):
        g = torch.Generator().manual_seed(seed)
        caches[f"random plan seed {seed}"] = hard_cache(cache, hard_plan(torch.randn(NL, KVH, N, 4, generator=g)
                                                                          .to(DEV), 0.10, S)[0])
    u = alloc(b["feats"])
    for bud in (0.05, 0.10, 0.15):
        caches[f"head plan {bud:g}"] = hard_cache(cache, hard_plan(u, bud, S)[0])

    modes = {
        "sdpa default": lambda: nullcontext(),
        "sdpa math": lambda: sdpa_kernel(SDPBackend.MATH),
        "eager": lambda: rt.attention_backend("eager"),
    }
    rows = []
    for name, (cc, bias) in caches.items():
        with (Masked(rt, bias, N) if bias is not None else nullcontext()):
            for mode, ctx in modes.items():
                with ctx():
                    one = single(rt, cc, N, qs)
                    many = batched(rt, cc, N, qs)
                    r = dict(cache=name, mode=mode, mean_nll=sum(x[0] for x in one) / len(one))
                    r["single_vs_batch"], r["flips"] = gap(one, many)
                    if mode == "sdpa default":
                        r["single_vs_single_padded"] = gap(one, single(rt, cc, N, qs, pad_to=L))[0]
                        r["batch_vs_batch_rerun"] = gap(many, batched(rt, cc, N, qs))[0]
                    rows.append(r)
                    print(json.dumps(r), flush=True)

    # the same comparison with the whole model, the cache and the biases in fp32
    rt.model.float()
    f32 = lambda c: tuple((k.float(), v.float()) for k, v in c)  # noqa: E731
    for name, (cc, bias) in caches.items():
        bias32 = [x.float() for x in bias] if bias is not None else None
        with (Masked(rt, bias32, N) if bias32 is not None else nullcontext()):
            one = single(rt, f32(cc), N, qs)
            many = batched(rt, f32(cc), N, qs)
        r = dict(cache=name, mode="fp32 model", mean_nll=sum(x[0] for x in one) / len(one))
        r["single_vs_batch"], r["flips"] = gap(one, many)
        rows.append(r)
        print(json.dumps(r), flush=True)

    import pandas as pd
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
