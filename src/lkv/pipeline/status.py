"""`lkv status`: what a run has and what is missing, from its files only (no GPU)."""
from __future__ import annotations

import os

import pandas as pd
import torch

from ..config import tier_budgets
from ..io import RunDir
from .evaluate import candidate_seeds, usable_seeds


def roster_keys(cfg):
    keys = []
    for e in cfg["roster_units"]:
        scorers = e["scorer"] if isinstance(e["scorer"], list) else [e["scorer"]]
        recipes = e["recipe"] if isinstance(e["recipe"], list) else [e["recipe"]]
        keys += [(s, e["alloc"], r) for s in scorers for r in recipes]
    return keys


def run_status(cfg, tasks, log=print):
    """Returns the number of missing items (documents to score + (doc, tier) results incomplete)."""
    run = RunDir.for_config(cfg)
    keys = roster_keys(cfg)
    has_head = any(k[1] == "head-chosen" for k in keys)
    missing_total = 0
    for task in tasks:
        n = int(task.tcfg["n_test_docs"])
        usable, unscored = usable_seeds(run, task, n)
        scored = sum(run.score_path(task.name, s).exists() for s in candidate_seeds(task))
        log(f"[{task.name}] scored {scored}/{len(candidate_seeds(task))} candidates; {len(usable)}/{n} usable "
            f"documents" + (f"; {len(unscored)} candidates still to score" if unscored and len(usable) < n else ""))
        if len(usable) < n:
            missing_total += n - len(usable)
        for tier in cfg["tiers"]:
            budgets = [round(b, 6) for b in tier_budgets(cfg, tier)]
            want = {(*k, b) for k in keys for b in budgets}
            incomplete = []
            for seed in usable:
                path = run.shard_path(task.name, seed, tier)
                miss = []
                if not run.full_path(task.name, seed).exists():
                    miss.append("full")
                for kind in ["graded", "coverage"] + (["control"] if cfg.get("no_doc_control", True) else []):
                    if not run.meta_path(task.name, seed, kind).exists():
                        miss.append(f"meta:{kind}")
                if os.path.exists(path):
                    df = pd.read_csv(path, usecols=["scorer", "alloc", "recipe", "budget"])
                    have = set(zip(df.scorer, df.alloc, df.recipe, df.budget.round(6)))
                    lack = want - have
                    if lack:
                        miss.append(f"{len(lack)} runs")
                else:
                    miss.append("rows")
                if has_head:
                    ap = run.alloc_path(task.name, seed)
                    got = set(torch.load(ap, weights_only=False)) if ap.exists() else set()
                    if set(budgets) - got:
                        miss.append("alloc")
                if miss:
                    incomplete.append(f"{seed}({', '.join(miss)})")
            missing_total += len(incomplete)
            log(f"  tier {tier}: {len(usable) - len(incomplete)}/{len(usable)} documents complete"
                + (f"; incomplete: {' '.join(incomplete[:12])}{' ...' if len(incomplete) > 12 else ''}"
                   if incomplete else ""))
    return missing_total
