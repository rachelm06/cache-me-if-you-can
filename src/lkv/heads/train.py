"""Training the two heads (v4 cells 8 and 9). Needs an A100/L4-class GPU and about 6-7 hours.

Ranking head: one importance score per token (per layer and KV head), trained to predict which tokens the full model's
correct answers attended to.
Precision head, trained end-to-end: the compressed model must reproduce the full model's answer distributions (KL) on
ALL of each document's questions, plus the ranking loss as a helper. Each step uses a fresh document and a random
budget, so one head works at any budget. Choices are soft at first (temperature anneals alloc_tau[0] -> alloc_tau[1]);
the last alloc_hard_frac of steps use the hard, test-time choices in the forward pass with soft gradients
(straight-through). Learning curve: at each point in curve_points, the head is scored on held-out documents; the best
checkpoint is kept. Resumable (alloc_state.pt every 25 steps).
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..allocation import hard_plan, pool, soft_plan
from ..io import save_atomic
from ..masking import Masked, hard_cache, soft_cache
from ..passes import answer_logits, ask_batch, bundle
from ..tasks import make_task
from .checkpoints import heads_dir
from .models import AllocHead, RankHead, coverage, head_loss, keep_score, rank_scores


def train_heads(rt, log=print, out_dir=None):
    cfg, T = rt.cfg, rt.cfg["train"]
    DEV, NL, KVH, S = rt.DEV, rt.NL, rt.KVH, cfg["sink"]
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    out = Path(out_dir) if out_dir else heads_dir(cfg).with_name(heads_dir(cfg).name + "_retrained")
    out.mkdir(parents=True, exist_ok=True)
    squad = make_task("squad", rt, cfg)
    graded = []

    # ---- ranking head (cell 8) ----
    head = RankHead(rt.D, cfg["hidden"], NL * KVH).to(DEV)
    rank_path = out / "rank_head.pt"
    if rank_path.exists():
        head.load_state_dict(torch.load(rank_path, map_location=DEV, weights_only=True))
        head.eval()
        log(f"loaded the ranking head from {rank_path}")
    else:
        rank_data, t0 = [], time.time()
        for i in range(T["rank_train_docs"] + T["rank_val_docs"]):
            b, g = bundle(rt, squad, "train", 10_000 + i, squad.grade)
            graded += g
            if b:
                rank_data.append(dict(feats=b["feats"].half().cpu(), label=b["label"].cpu(), snap=b["snap"].cpu()))
            if i % 50 == 0:
                log(f"doc {i}: {time.time() - t0:.0f}s")
        log(f"full model, graded leniently: {np.mean([x[2] for x in graded]):.3f} correct ({len(graded)} questions); "
            f"{len(rank_data)} usable documents")
        nv = max(1, int(len(rank_data) * T["rank_val_docs"] / (T["rank_train_docs"] + T["rank_val_docs"])))
        tr, va = rank_data[:-nv], rank_data[-nv:]
        opt = torch.optim.AdamW(head.parameters(), lr=T["rank_lr"], weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T["rank_epochs"] * len(tr))
        best, best_state = float("inf"), None
        for ep in range(T["rank_epochs"]):
            head.train()
            for j in np.random.permutation(len(tr)):
                loss = head_loss(rank_scores(head, tr[j]["feats"].to(DEV).float(), NL, KVH), tr[j]["label"].to(DEV), S)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            head.eval()

            def val_row(d):
                s, y = rank_scores(head, d["feats"].to(DEV).float(), NL, KVH), d["label"].to(DEV)
                return (head_loss(s, y, S).item(), coverage(pool(s, cfg["pool"]), y, S),
                        coverage(pool(d["snap"].to(DEV), cfg["pool"]), y, S))
            with torch.no_grad():
                m = np.mean([val_row(d) for d in va], 0)
            log(f"epoch {ep}: val loss {m[0]:.3f} | label mass in top 10% of tokens: learned {m[1]:.3f}, "
                f"snapkv {m[2]:.3f}")
            if m[0] < best:
                best, best_state = m[0], {k: v.clone() for k, v in head.state_dict().items()}
        head.load_state_dict(best_state); head.eval()
        save_atomic(head.state_dict(), rank_path)
        del rank_data

    # ---- precision head (cell 9) ----
    alloc = AllocHead(rt.D, cfg["hidden"], NL, KVH).to(DEV)
    alloc_path, state_path = out / "alloc_head.pt", out / "alloc_state.pt"
    curve_set = [b for b in (bundle(rt, squad, "train", 90_000 + i, squad.grade)[0]
                             for i in range(T["curve_docs"] + 10)) if b][:T["curve_docs"]]

    def curve_score():
        with torch.no_grad():
            res = []
            for b in curve_set:
                hc, hb = hard_cache(b["cache"], hard_plan(alloc(b["feats"]), T["curve_budget"], S)[0])
                with Masked(rt, hb, b["N"]):
                    res += [r["exact"] for r in ask_batch(rt, hc, b["N"], b["qs"])]
        return np.mean(res)

    opt2 = torch.optim.AdamW(alloc.parameters(), lr=T["alloc_lr"], weight_decay=0.01)
    steps = T["alloc_train_docs"]
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, steps)
    soft_steps = int((1 - T["alloc_hard_frac"]) * steps)
    t0, train_log, curve, start, best_alloc = time.time(), [], [], 0, None

    def save_state(step):
        save_atomic(dict(step=step, alloc=alloc.state_dict(), opt=opt2.state_dict(), sched=sched2.state_dict(),
                         log=train_log, curve=curve, best=best_alloc, py=random.getstate(), np=np.random.get_state(),
                         torch=torch.get_rng_state()), state_path)

    if os.path.exists(state_path):                # resume an interrupted (or finished) run
        st = torch.load(state_path, map_location=DEV, weights_only=False)
        alloc.load_state_dict(st["alloc"]); opt2.load_state_dict(st["opt"]); sched2.load_state_dict(st["sched"])
        train_log, curve, best_alloc, start = st["log"], st["curve"], st["best"], st["step"]
        random.setstate(st["py"]); np.random.set_state(st["np"]); torch.set_rng_state(st["torch"].cpu())
        log(f"resuming precision-head training at step {start} of {steps}")
    for step in range(start, steps):
        hard = step >= soft_steps
        tau = T["alloc_tau"][0] + (T["alloc_tau"][1] - T["alloc_tau"][0]) * min(1.0, step / max(1, soft_steps))
        budget = random.uniform(*T["alloc_budget_range"])
        b, _ = bundle(rt, squad, "train", 20_000 + step, squad.grade, teacher=True)
        if b is not None:
            N = b["N"]
            u = alloc(b["feats"])
            p = soft_plan(u, budget, tau, S)
            if hard:                                # forward = exact test-time choices, backward = soft
                p = F.one_hot(hard_plan(u.detach(), budget, S)[0][:, :, S:], 4).float() + p - p.detach()
            scache, sbias = soft_cache(b["cache"], p, S)
            opt2.zero_grad()
            kl_total = 0.0
            with Masked(rt, sbias, N):
                for (ctx, a), tl in zip(b["qs"], b["teacher"]):   # one backward per question keeps memory low
                    lg, _ = answer_logits(rt, scache, N, ctx, a, attn=True)
                    kl = F.kl_div(lg.log_softmax(-1), tl, log_target=True, reduction="batchmean") / len(b["qs"])
                    kl.backward(retain_graph=True)
                    kl_total += kl.item()
            aux = head_loss(keep_score(u), b["label"], S)
            (T["alloc_aux"] * aux).backward()
            torch.nn.utils.clip_grad_norm_(alloc.parameters(), T["alloc_clip"])
            opt2.step()
            train_log.append((kl_total, aux.item(), *p.detach().reshape(-1, 4).mean(0).tolist()))
        sched2.step()
        if train_log and (step % 50 == 0 or step == steps - 1):
            m = np.mean(train_log[-50:], 0)
            log(f"step {step} ({time.time() - t0:.0f}s) {'hard' if hard else f'tau {tau:.2f}'} | KL {m[0]:.3f} "
                f"aux {m[1]:.3f} | share evict/int2/int4/int8 {m[2]:.2f}/{m[3]:.2f}/{m[4]:.2f}/{m[5]:.2f}")
        if step + 1 in T["curve_points"]:
            alloc.eval()
            curve.append((step + 1, curve_score()))
            alloc.train()
            if curve[-1][1] >= max(s for _, s in curve):
                best_alloc = {k: v.clone() for k, v in alloc.state_dict().items()}
            log(f"   learning curve: {step + 1} documents -> held-out score {curve[-1][1]:.3f} at budget "
                f"{T['curve_budget']}")
        if (step + 1) % 25 == 0 or step + 1 in T["curve_points"] or step == steps - 1:
            save_state(step + 1)
    alloc.load_state_dict(best_alloc)
    alloc.eval()
    log(f"using the checkpoint with the best held-out score: {max(curve, key=lambda x: x[1])}")
    save_atomic(alloc.state_dict(), alloc_path)
    (out / "learning_curve.json").write_text(json.dumps([(int(n), float(s)) for n, s in curve]))
    return head, alloc
