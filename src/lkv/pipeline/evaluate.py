"""Scoring and evaluation stages (v4 cells 11-13), sharded by document so SLURM array tasks never write the same
file, and resumable after preemption (every per-document file is written atomically; finished work is skipped).

Document set: like v4's sequential loop, the first `n_test_docs` candidate seeds (seed_base + 0, 1, ...) whose full
model answered at least one question correctly. `lkv score` computes first passes for all candidates
(n_test_docs + spare_docs); `lkv eval` then evaluates the usable ones.
"""
from __future__ import annotations

import os
import time

import pandas as pd
import torch

from ..allocation import compress, pool
from ..config import task_cfg, tier_budgets
from ..heads.models import coverage, keep_score
from ..io import csv_atomic, save_atomic
from ..masking import Masked
from ..methods import FULL_UNIT
from ..methods.builders import alloc_stats
from ..passes import ask_batch
from .first_pass import Doc, kept_fact_index, load_rec, rec_summary

COVERAGE_SCORERS = ["snapkv", "snapkv_full", "expected_attention", "kvzip", "learned"]   # v4's meta columns


def shard_of(items, shard):
    k, n = shard
    return [x for i, x in enumerate(items) if i % n == k]


def candidate_seeds(task):
    return task.candidate_seeds()


def usable_seeds(run, task, n_docs=None):
    """(the first n_docs usable seeds, candidates whose first pass is still missing before that point)."""
    n_docs = n_docs or int(task.tcfg["n_test_docs"])
    usable, missing = [], []
    for seed in candidate_seeds(task):
        if len(usable) == n_docs:
            break
        s = rec_summary(run, task.name, seed)
        if s is None:
            missing.append(seed)
            continue
        if s["n_qs"]:
            usable.append(seed)
    return usable, missing


def run_score(S, shard=(0, 1), log=print):
    """First passes for this shard's candidate seeds of every dataset."""
    for task in S.tasks:
        seeds = shard_of(candidate_seeds(task), shard)
        t0, done = time.time(), 0
        for seed in seeds:
            if S.run.score_path(task.name, seed).exists():
                continue
            rec = load_rec(S.rt, task, S.run, seed, S.heads)
            done += 1
            log(f"[score | {task.name}] seed {seed}: {rec['N']} tokens, {len(rec['qs'])}/{len(rec['graded'])} "
                f"questions kept | {time.time() - t0:.0f}s for {done} documents")
        log(f"[score | {task.name}] shard {shard[0]}/{shard[1]} done: {len(seeds)} candidates")


# ---- evaluation ----
def run_unit(S, d, unit, budget):
    t0 = time.time()
    p = unit.build(d, budget)
    if p["bias"] is None:
        res = ask_batch(S.rt, p["cache"], d.N, d.qs)
    else:
        with Masked(S.rt, p["bias"], d.N):
            res = ask_batch(S.rt, p["cache"], d.N, d.qs)
    return p, res, time.time() - t0


def unit_rows(d, unit, budget, tier, p, res, secs):
    base = dict(dataset=d.ds, doc=d.doc, seed=d.seed, scorer=unit.scorer, alloc=unit.alloc, recipe=unit.recipe,
                budget=budget, mem=p["mem"], kept=p["kept"], tier=tier, secs=secs)
    fact = kept_fact_index(d.rec)
    return [dict(base, q=j, type=f["type"], depth=f["depth"], exact=r["exact"], nll=r["nll"], fact=fact[j])
            for j, (f, r) in enumerate(zip(d.rec["facts"], res, strict=True))]


def meta_paths(S, d):
    kinds = ["graded", "coverage"] + (["control"] if S.cfg.get("no_doc_control", True) else [])
    return {k: S.run.meta_path(d.ds, d.seed, k) for k in kinds}


def save_meta(S, d):
    """Small per-document files for the analysis (no GPU needed there): the full model's grades on every question,
    how much of the answers' attention each ranking puts in its top 10% of tokens, and (new) whether each kept
    question is still answered with the document evicted entirely (sinks only)."""
    rt, rec, lab, sink = S.rt, d.rec, d.rec["label"], S.cfg["sink"]
    NL, KVH = rt.NL, rt.KVH
    paths = meta_paths(S, d)
    graded = pd.DataFrame(rec["graded"]).assign(dataset=d.ds, seed=d.seed, doc=d.doc)
    csv_atomic(graded, paths["graded"])
    cov = {s: coverage(rec["scores"][s], lab, sink) for s in COVERAGE_SCORERS if s in rec["scores"]}
    cov["surprisal"] = coverage(pool(rec["surp"].expand(NL, KVH, d.N).contiguous(), S.cfg["pool"]), lab, sink)
    cov["recent"] = coverage(torch.arange(d.N, dtype=torch.float).expand(NL, KVH, d.N), lab, sink)
    cov["random"] = coverage(d.score("random").cpu(), lab, sink)
    if "utilities" in rec:
        cov["precision head"] = coverage(pool(keep_score(rec["utilities"]), S.cfg["pool"]), lab, sink)
    for s in rec["scores"]:
        if s not in cov and s not in ("oracle", "rd_probe"):
            cov[s] = coverage(rec["scores"][s], lab, sink)
    csv_atomic(pd.DataFrame([dict(dataset=d.ds, seed=d.seed, doc=d.doc, **cov)]), paths["coverage"])
    if "control" in paths:
        empty, _ = compress(rt, d.cache, d.score("recent"), 0.0, [(16, 1.0)])     # sinks only
        res = ask_batch(rt, empty, d.N, d.qs)
        fact = kept_fact_index(rec)
        csv_atomic(pd.DataFrame([dict(dataset=d.ds, seed=d.seed, doc=d.doc, q=j, fact=fact[j], type=f["type"],
                                      exact=r["exact"], nll=r["nll"])
                                 for j, (f, r) in enumerate(zip(rec["facts"], res))]), paths["control"])


def save_alloc(S, d, allocs):
    path = S.run.alloc_path(d.ds, d.seed)
    A = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    A.update(allocs)
    save_atomic(A, path)


def alloc_budgets_have(S, d):
    path = S.run.alloc_path(d.ds, d.seed)
    return set(torch.load(path, weights_only=False)) if os.path.exists(path) else set()


def eval_doc(S, task, seed, tier, budgets, log=print):
    """Evaluate one document at one tier. Returns the number of (method, budget) runs done (0 = already complete).
    Write order: meta -> full rows, and alloc -> tier rows, so a kill never leaves a document that looks complete
    but is missing files."""
    run, roster = S.run, S.roster
    rec = load_rec(S.rt, task, run, seed, S.heads)
    if not rec["qs"]:
        return 0
    path, full_path = run.shard_path(task.name, seed, tier), run.full_path(task.name, seed)
    old = pd.read_csv(path) if os.path.exists(path) else None
    have = set() if old is None else set(zip(old.scorer, old.alloc, old.recipe, old.budget.round(6)))
    todo = [(u, b) for b in budgets for u in roster if (u.scorer, u.alloc, u.recipe, round(b, 6)) not in have]
    d = Doc(S.rt, task, rec)
    need_meta = not full_path.exists() or not all(p.exists() for p in meta_paths(S, d).values())
    head_budgets = {round(b, 6) for b in budgets} if any(u.alloc == "head-chosen" for u in roster) else set()
    missing_alloc = head_budgets - alloc_budgets_have(S, d) if head_budgets else set()
    if not todo and not need_meta and not missing_alloc:
        return 0
    if need_meta:
        save_meta(S, d)
        if not full_path.exists():
            res = ask_batch(S.rt, d.cache, d.N, d.qs)
            csv_atomic(pd.DataFrame(unit_rows(d, FULL_UNIT, 1.0, 0, dict(mem=1.0, kept=1.0), res, 0.0)), full_path)
    rows, allocs = [], {}
    for u, b in todo:
        p, res, secs = run_unit(S, d, u, b)
        rows += unit_rows(d, u, b, tier, p, res, secs)
        if "alloc" in p:
            allocs[round(b, 6)] = p["alloc"]
        del p
    for b in missing_alloc - set(allocs):          # rows already saved but the alloc file missed this budget
        allocs[b] = alloc_stats(d.head_plan(b)[0], S.cfg["sink"])
    if allocs:
        save_alloc(S, d, allocs)
    if rows:
        new = pd.DataFrame(rows)
        csv_atomic(new if old is None else pd.concat([old, new], ignore_index=True), path)
    d.release()
    torch.cuda.empty_cache()
    return len(todo)


def run_eval(S, shard=(0, 1), log=print):
    for tier in S.cfg["tiers"]:
        budgets = tier_budgets(S.cfg, tier)
        for task in S.tasks:
            (run_dir := S.run.rows / task.name).mkdir(parents=True, exist_ok=True)
            n_docs = int(task.tcfg["n_test_docs"])
            usable, missing = usable_seeds(S.run, task, n_docs)
            while len(usable) < n_docs and missing:       # first passes not done yet (score stage incomplete)
                load_rec(S.rt, task, S.run, missing[0], S.heads)
                usable, missing = usable_seeds(S.run, task, n_docs)
            if len(usable) < n_docs:
                log(f"[tier {tier} | {task.name}] only {len(usable)} usable documents among "
                    f"{len(candidate_seeds(task))} candidates (wanted {n_docs}); raise spare_docs")
            mine = shard_of(usable, shard)
            t_start, worked = time.time(), 0
            for k, seed in enumerate(mine):
                n = eval_doc(S, task, seed, tier, budgets, log)
                if n:
                    worked += 1
                    el = time.time() - t_start
                    log(f"[tier {tier} | {task.name}] document {k + 1}/{len(mine)} (seed {seed}): {n} runs | "
                        f"{el / 60:.0f} min so far, ~{el / worked * (len(mine) - k - 1) / 60:.0f} min left")
            log(f"[tier {tier} | {task.name}] shard {shard[0]}/{shard[1]} finished: {len(mine)} documents "
                f"({time.time() - t_start:.0f}s)")
