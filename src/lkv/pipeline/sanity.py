"""Sanity checks (v4 cell 7; stop if any assert fails). About 2 minutes on a T4.

a) asking on the stored cache == one plain forward pass over document + question
b) the full cache reproduces its own answers; keeping everything through compress() changes nothing
c) the fixed recipes and the precision plan land on the budget, at every budget of every tier
d) masking a token out == removing it, and hard_cache quantizes exactly like compress()
e) batching questions changes nothing: ask_batch == ask, question by question (exactly, in fp32)
f) global top-k with equal per-head ranks == the same budget split evenly per head
"""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from ..allocation import LEVEL_BITS, compress, global_levels, hard_plan, pool
from ..config import all_budgets
from ..grading import is_correct
from ..masking import Masked, hard_cache
from ..passes import answer_logits, ask, ask_batch, bundle
from ..quant import RECIPES


@torch.no_grad()
def run_sanity(rt, squad_task, log=print):
    cfg, DEV, NL, KVH = rt.cfg, rt.DEV, rt.NL, rt.KVH
    S = cfg["sink"]
    assert is_correct("Richard Ladner", "Ladner") and is_correct("the Normans.", "Normans")
    assert not is_correct("Paris", "Ladner")

    b, graded = None, []
    for s in range(100, 120):
        b, g = bundle(rt, squad_task, "train", s, squad_task.grade)
        graded += g
        if b and len(b["qs"]) >= 3:
            break
    cache, N, qs = b["cache"], b["N"], b["qs"]
    ids = rt.prefix_ids(squad_task.make_doc("train", s)[0])
    snapshot = cache[0][0].clone()

    # a)
    agree = []
    for ctx, ans in qs[:4]:
        ref = rt.model(torch.tensor([ids + ctx + ans], device=DEV)).logits[0, N + len(ctx) - 1:-1].float()
        got, _ = answer_logits(rt, cache, N, ctx, ans)
        agree += (ref.argmax(-1) == got.argmax(-1)).tolist()
    log(f"a) cached vs one-pass: top token agrees on {np.mean(agree):.0%} of answer positions")
    assert np.mean(agree) >= 0.9 and torch.equal(snapshot, cache[0][0])

    # b)
    same, _ = compress(rt, cache, b["snap"], 1.0, [(16, 1.0)])
    full_res = [ask(rt, cache, N, c_, a_)["exact"] for c_, a_ in qs]
    log(f"b) full cache reproduces {np.mean(full_res):.0%} of its own answers (teacher-forced)")
    assert np.mean(full_res) >= 0.9, "full cache should reproduce its own answers"
    assert [ask(rt, same, N, c_, a_)["exact"] for c_, a_ in qs] == full_res, "lossless compress changed answers"

    # c)
    for budget in all_budgets(cfg):
        mems = {name: compress(rt, cache, b["snap"], budget, [(bits, 1.0)])[1] for name, bits in RECIPES.items()}
        u = torch.randn(NL, KVH, N, 4, device=DEV)
        mems["head"] = hard_plan(u, budget, S)[1]
        mems["head-eq"] = hard_plan(u, budget, S, equal_layers=True)[1]
        for name, bits in RECIPES.items():
            mems[f"global-{name}"] = global_levels(b["snap"], budget, bits, S)[1]
        free = {"head": hard_plan(u, 1.0, S)[1], "head-eq": hard_plan(u, 1.0, S, equal_layers=True)[1]}
        ok = {k: abs(v - budget) < 0.005
              or (k.endswith(("int2", "int4")) and v < budget)
              or (k in free and v < budget and abs(v - free[k]) < 0.005)
              for k, v in mems.items()}
        assert all(ok.values()), [k for k, v in ok.items() if not v]
    log("c) every recipe and plan lands on the budget")

    # d)
    sc0, (ctx0, ans0) = pool(b["snap"], cfg["pool"]), qs[0]
    for bits in (16, 8, 2):
        comp, _ = compress(rt, cache, sc0, 0.10, [(bits, 1.0)])
        n_keep = comp[0][0].shape[2] - S
        lv = torch.zeros(NL, KVH, N, dtype=torch.long, device=DEV)
        lv.scatter_(2, sc0[:, :, S:].argsort(-1, descending=True)[..., :n_keep] + S,
                    3 if bits == 16 else LEVEL_BITS.index(bits))
        lv[:, :, :S] = -1
        if bits == 16:
            hc, hb = cache, [torch.where(lv[l] == 0, -1e4, 0.0).to(cache[0][0].dtype) for l in range(NL)]
        else:
            hc, hb = hard_cache(cache, lv)
        with Masked(rt, hb, N):
            x = ask(rt, hc, N, ctx0, ans0)
        y = ask(rt, comp, N, ctx0, ans0)
        log(f"d) {bits}-bit: masked {x['nll']:.4f} vs removed {y['nll']:.4f}")
        assert abs(x["nll"] - y["nll"]) < 0.05 * max(1.0, y["nll"]), "masked/hard cache does not match compress()"

    # e) Batching must be exact: checked with an fp32 copy of the model, where one-at-a-time and batched asks agree to
    # within 1e-3 (measured: 0.0000) on the full, int2 and masked caches. v4 checked this in bf16 with a 0.05 bound,
    # which held on its T4; on Ampere and newer GPUs, bf16 kernels round differently for different padded lengths and
    # degraded caches amplify that (scripts/diag_batching.py: up to 0.18 relative NLL on a random plan, ~1 exact flag
    # in 14 on head-chosen plans), so the bf16 numbers are only logged here. Their effect on results is the noise
    # floor that `prepare` measures (batch 8 vs 16) and `compare` uses.
    comp2, _ = compress(rt, cache, sc0, 0.10, [(2, 1.0)])
    gen = torch.Generator(device="cpu").manual_seed(0)
    hc, hb = hard_cache(cache, hard_plan(torch.randn(NL, KVH, N, 4, generator=gen).to(DEV), 0.10, S)[0])
    cases = {"full cache": (cache, None), "int2 top 10%": (comp2, None), "masked plan": (hc, hb)}

    def batching_gap(cases_):
        flips, gaps = 0, {}
        for name, (cc, bias) in cases_.items():
            with (Masked(rt, bias, N) if bias is not None else nullcontext()):
                one = [ask(rt, cc, N, c_, a_) for c_, a_ in qs]
                many = ask_batch(rt, cc, N, qs)
            flips += sum(x_["exact"] != y_["exact"] for x_, y_ in zip(one, many))
            gaps[name] = max(abs(x_["nll"] - y_["nll"]) / max(1.0, x_["nll"]) for x_, y_ in zip(one, many))
        return flips, gaps

    flips, gaps = batching_gap(cases)
    log(f"e) bf16 (as evaluated), batched vs one at a time: {flips} of {3 * len(qs)} exact flags differ; largest "
        "relative NLL gap " + ", ".join(f"{k} {v:.4f}" for k, v in gaps.items()) + " (numerics; logged only)")
    bf16_model = rt.model
    rt.model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32,
                                                    attn_implementation="sdpa").to(DEV).eval()
    try:
        f32 = lambda c: tuple((k.float(), v.float()) for k, v in c)  # noqa: E731
        flips32, gaps32 = batching_gap({k: (f32(cc), b_) for k, (cc, b_) in cases.items()})
    finally:
        del rt.model
        rt.model = bf16_model
        torch.cuda.empty_cache()
    log(f"e) fp32, batched vs one at a time: {flips32} exact flags differ; largest relative NLL gap "
        + ", ".join(f"{k} {v:.2e}" for k, v in gaps32.items()))
    assert flips32 == 0 and max(gaps32.values()) < 1e-3, "batched questions disagree with one-at-a-time (fp32)"

    # f)
    order = sc0[:, :, S:].argsort(-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(N - S, device=DEV).expand_as(order))
    even = torch.cat([sc0[:, :, :S], -rank.float()], -1)     # same rank values in every head -> near-equal counts
    for bits in (16, 4):
        lv, mem_g = global_levels(even, 0.10, bits, S)
        hc, hb = hard_cache(cache, lv)
        with Masked(rt, hb, N):
            x = ask(rt, hc, N, ctx0, ans0)
        comp, mem_u = compress(rt, cache, sc0, 0.10, [(bits, 1.0)])
        y = ask(rt, comp, N, ctx0, ans0)
        log(f"f) global top-k, {bits}-bit: {x['nll']:.4f} (memory {mem_g:.4f}) vs per-head {y['nll']:.4f} "
            f"(memory {mem_u:.4f})")
        assert abs(x["nll"] - y["nll"]) < 0.05 * max(1.0, y["nll"]) and abs(mem_g - mem_u) < 0.002

    torch.cuda.empty_cache()
    log(f"full model, graded leniently, on these documents: {np.mean([g[2] for g in graded]):.2f} correct")
    for gold, pred, ok_ in graded[:6]:
        log(f"   {'OK ' if ok_ else 'BAD'} gold: {gold!r:26} full model: {pred!r}")
    log("CHECKS PASSED")
    return True
