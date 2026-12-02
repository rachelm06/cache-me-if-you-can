"""`lkv prepare`: everything a run's array tasks share, done once before they start (v4 cells 7, 10 and 12).

1. sanity checks (cell 7)
2. RDKV calibration curves -> rd_curves.pt; the fixed average layer split for every budget -> fixed_split.pt
   (workers only read these files, so shards never race on them)
3. which KVPress methods with per-model artifacts exist for this model (cell 10)
4. with a reference run: the uploaded heads reproduce the reference's learned scores and utilities
5. roster memory check and timing on one document, a runtime projection (cell 12), and the noise floor:
   how many exact flags change when the same methods are rerun (batch 8 twice, and batch 16)
Writes logs/prepare_report.json.
"""
from __future__ import annotations

import collections
import json
import time

import numpy as np
import pandas as pd
import torch

from ..config import all_budgets, run_budgets, tier_budgets
from ..heads.models import rank_scores
from ..allocation import pool
from ..io import RunDir, runs_root, write_manifest
from ..passes import prefill
from .evaluate import candidate_seeds, run_unit
from .first_pass import Doc, load_rec
from .sanity import run_sanity


def _rank_corr(a, b):
    a = a.flatten().double().argsort().argsort().double()
    b = b.flatten().double().argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


@torch.no_grad()
def check_heads_against_reference(S, n_docs=2, log=print):
    """The uploaded heads must reproduce the reference run's stored `learned` scores and `utilities`."""
    ref = RunDir(runs_root(S.cfg) / S.cfg["reference_run"])
    rt, out = S.rt, []
    head, alloc = S.heads
    for task in S.tasks:
        for seed in candidate_seeds(task)[:n_docs]:
            p = ref.score_path(task.name, seed)
            if not p.exists():
                continue
            rec = torch.load(p, map_location="cpu", weights_only=False)
            if not rec.get("qs"):
                continue
            ids = rt.prefix_ids(task.make_doc("test", seed)[0])
            if len(ids) != rec["N"]:
                out.append(dict(dataset=task.name, seed=seed, error=f"N {len(ids)} != reference {rec['N']}"))
                continue
            feats = prefill(rt, ids)[1]
            learned = pool(rank_scores(head, feats, rt.NL, rt.KVH), S.cfg["pool"]).float().cpu()
            util = alloc(feats).float().cpu()
            r = dict(dataset=task.name, seed=seed,
                     learned_max_abs=float((learned - rec["scores"]["learned"]).abs().max()),
                     learned_rank_corr=_rank_corr(learned, rec["scores"]["learned"]),
                     utilities_max_abs=float((util - rec["utilities"]).abs().max()),
                     utilities_corr=float(np.corrcoef(util.flatten(), rec["utilities"].flatten())[0, 1]))
            out.append(r)
            log(f"heads vs {S.cfg['reference_run']} ({task.name} seed {seed}): learned rank corr "
                f"{r['learned_rank_corr']:.4f} (max |diff| {r['learned_max_abs']:.3f}), utilities corr "
                f"{r['utilities_corr']:.4f} (max |diff| {r['utilities_max_abs']:.3f})")
    bad = [r for r in out if "error" in r or r["learned_rank_corr"] < 0.98 or r["utilities_corr"] < 0.98]
    if bad:
        raise AssertionError(f"the heads do not reproduce the reference run: {bad}")
    return out


def first_usable(S, task):
    for seed in candidate_seeds(task):
        cached = S.run.score_path(task.name, seed).exists()
        t0 = time.time()
        rec = load_rec(S.rt, task, S.run, seed, S.heads)
        if rec["qs"]:
            return rec, (None if cached else time.time() - t0)
    raise RuntimeError(f"{task.name}: no usable document among the candidates")


def memory_check_and_timing(S, log=print):
    """Cell 12: build every method at every budget and check its memory; time every method at two budgets; measure
    the noise floor; project the run's GPU time."""
    task = S.tasks[0]
    rec0, first_pass_s = first_usable(S, task)
    d0 = Doc(S.rt, task, rec0)
    log(f"{task.name} document seed {rec0['seed']}: {d0.N} tokens, {len(d0.qs)} questions"
        + (f"; first pass (answers + all scores) took {first_pass_s:.0f}s" if first_pass_s else ""))
    gaps, bad, under = collections.defaultdict(float), [], []
    for budget in all_budgets(S.cfg):
        for u in S.roster:
            p = u.build(d0, budget)
            gap = p["mem"] - budget
            msg = f"{u.scorer}/{u.alloc}/{u.recipe} at {budget}: memory {p['mem']:.4f}, kept {p['kept']:.3f}"
            if gap > 0.005:
                bad.append(msg)
            elif gap < -0.005 and p["kept"] < 0.999:
                under.append(msg)
            if p["kept"] < 0.999:
                gaps[(u.alloc, u.recipe)] = max(gaps[(u.alloc, u.recipe)], abs(gap))
            del p
        torch.cuda.empty_cache()
    log("largest |memory - budget| by allocation/precision (excluding saturated cases): "
        + ", ".join(f"{a}/{r} {g:.4f}" for (a, r), g in sorted(gaps.items())))
    if under:
        log("WARNING, these leave more than 0.5 points of memory unused (handicapped, not favored):\n  "
            + "\n  ".join(under))
    assert not bad, "methods using more memory than the budget:\n" + "\n".join(bad)
    log(f"memory check passed: {len(S.roster)} methods x {len(all_budgets(S.cfg))} budgets")

    # timing and noise floor at the first two budgets of tier 1
    budgets = S.cfg["budget_tiers"][1][:2]
    timed, flags = [], {}
    rt = S.rt
    bs0 = rt.ask_batch_size
    for label, bs in (("batch8_a", 8), ("batch8_b", 8), ("batch16", 16)):
        rt.ask_batch_size = bs
        for budget in budgets:
            for u in S.roster:
                p, res, secs = run_unit(S, d0, u, budget)
                flags[(label, u.scorer, u.alloc, u.recipe, budget)] = [r["exact"] for r in res]
                if label == "batch8_a":
                    timed.append(dict(method=f"{u.scorer}/{u.alloc}/{u.recipe}", budget=budget, secs=secs))
                del p
    rt.ask_batch_size = bs0
    noise = {}
    for other in ("batch8_b", "batch16"):
        diff = tot = 0
        for (label, *k), v in flags.items():
            if label != "batch8_a":
                continue
            w = flags[(other, *k)]
            diff += sum(a != b for a, b in zip(v, w))
            tot += len(v)
        noise[other] = dict(flips=diff, flags=tot, agreement=1 - diff / max(tot, 1))
    log(f"noise floor on this document: rerun at batch 8 agrees on {noise['batch8_b']['agreement']:.2%} of exact "
        f"flags, batch 16 vs 8 on {noise['batch16']['agreement']:.2%}")

    timed = pd.DataFrame(timed)
    per_unit = timed.secs.mean()
    log(f"per method and budget on this document ({len(d0.qs)} questions): {per_unit:.2f}s")
    log("slowest methods: " + ", ".join(f"{r.method} {r.secs:.2f}s" for r in
                                         timed.groupby("method", as_index=False).secs.mean().nlargest(4, "secs")
                                         .itertuples()))
    fp_s = first_pass_s or 20.0
    proj, total = [], 0.0
    for tier in S.cfg["tiers"]:
        for t in S.tasks:
            n = int(t.tcfg["n_test_docs"])
            cands = len(candidate_seeds(t))
            hours = (n * len(tier_budgets(S.cfg, tier)) * len(S.roster) * per_unit + cands * fp_s) / 3600
            total += hours
            proj.append(dict(tier=tier, dataset=t.name, docs=n, candidates=cands, gpu_hours=round(hours, 2)))
            log(f"  tier {tier}, {t.name}: {n} documents ({cands} candidates to score) -> ~{hours:.1f} GPU-h")
    log(f"  total ~{total:.1f} GPU-h (scaled by question count it may differ; split across array tasks)")
    d0.release()
    return dict(noise_floor=noise, per_unit_secs=per_unit, first_pass_secs=first_pass_s, projection=proj,
                memory_gaps={f"{a}/{r}": g for (a, r), g in gaps.items()}, under_budget=under)


def run_prepare(S, sanity=True, timing=True, log=print):
    write_manifest(S.cfg, S.run, "prepare")
    report = dict(run=S.cfg["run_name"], config_hash=S.config_hash, roster=len(S.roster))
    if sanity:
        run_sanity(S.rt, S.ctx.squad_task, log)
        report["sanity"] = "passed"
    curves = S.ctx.rd_curves
    report["rd_curves"] = curves.cpu().tolist()
    log("RDKV normalized quantization error (K, V) at 0/2/4/8/16 bits: "
        + str([[round(x, 4) for x in row] for row in curves.cpu().tolist()]))
    if any(u.alloc == "fixed split" for u in S.roster):
        for b in sorted(set(all_budgets(S.cfg)) | set(run_budgets(S.cfg))):
            S.ctx.fixed_split(b)
        report["fixed_split_budgets"] = sorted(S.ctx._load_fixed())
    try:
        from ..scorers.kvpress_scorers import kvpress_availability
        report["kvpress_availability"] = kvpress_availability(S.cfg)
        for k, v in report["kvpress_availability"].items():
            log(f"{k}: {v}")
    except Exception as e:                                       # informative only
        log(f"kvpress availability not checked: {e!r}")
    if S.cfg.get("reference_run") and not S.replay and S.heads[0] is not None:
        report["heads_vs_reference"] = check_heads_against_reference(S, log=log)
    if timing:
        report.update(memory_check_and_timing(S, log))
    path = S.run.logs / "prepare_report.json"
    path.write_text(json.dumps(report, indent=1, default=str))
    log(f"prepare done: {path}")
    return report
