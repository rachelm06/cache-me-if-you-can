"""Summary exports (v4 cell 16) and the text report (v4 cell 14's printed tables).

    lkv analyze --runs runs/<run> [runs/<other> ...] --tiers 1 --out runs/<run>
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd

from ..io import _check_writable
from .groups import ABLATIONS, DS_LABEL, GROUPS, ORACLE, OTHER, OURS, WINDOW
from .stats import Results, fmt_ci, paired


def summarize(R: Results):
    lo_t, hi_t = R.head_train_range
    out = dict(
        CURVES=R.curves({**GROUPS, **ORACLE, **OTHER}),
        AUC_ALL=R.auc_vs_ours({**GROUPS, **OTHER}),
        AUC_TRAIN=R.auc_vs_ours({**GROUPS, **OTHER}, lo_t, hi_t),
        ABL=R.curves(ABLATIONS),
        WIN=R.curves(WINDOW),
    )
    out["VAR"] = R.variability()
    return out


def export(R: Results, out_dir, summaries=None, all_results=True):
    out_dir = Path(out_dir)
    _check_writable(out_dir / "summary_curves.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    s = summaries or summarize(R)
    s["CURVES"].assign(kind="main").to_csv(out_dir / "summary_curves.csv", index=False)
    pd.concat([s["ABL"].assign(kind="allocation ablation"), s["WIN"].assign(kind="SnapKV window")]).to_csv(
        out_dir / "summary_ablations.csv", index=False)
    pd.concat([s["AUC_ALL"].assign(range="all finished budgets"),
               s["AUC_TRAIN"].assign(range="head training range")]).to_csv(out_dir / "summary_auc.csv", index=False)
    if len(s["VAR"]):
        s["VAR"].to_csv(out_dir / "summary_allocation_variability.csv", index=False)
    if all_results:
        R.ALL.to_csv(out_dir / "all_results.csv.gz", index=False)
    return s


def control_table(roots, R: Results):
    """Kept questions the model still answers with the whole document evicted (meta/*_control.csv)."""
    files = [f for r in roots for f in sorted(glob.glob(f"{r}/meta/*_control.csv"))]
    if not files:
        return None
    C = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return C


def report(R: Results, s=None, log=print, roots=None):
    """The v4 cell 14 printout: what was run, the main table, paired differences, OOD standing, ablations, coverage."""
    s = s or summarize(R)
    DATASETS, FULL, COMP = R.DATASETS, R.FULL, R.COMP
    lbl = lambda d: DS_LABEL.get(d, d)  # noqa: E731
    roots = roots or R.roots
    meta = [f for r in roots for f in sorted(glob.glob(f"{r}/meta/*_graded.csv"))]
    GRADES = pd.concat([pd.read_csv(f) for f in meta], ignore_index=True) if meta else pd.DataFrame()
    for ds in DATASETS:
        f = FULL[FULL.dataset == ds]
        g = GRADES[GRADES.dataset == ds] if len(GRADES) else GRADES
        by_type = (", ".join(f"{t} {v:.2f}" for t, v in g.groupby("type").ok.mean().items())
                   if len(g) and g.type.nunique() > 1 else "")
        log(f"{lbl(ds):26} full model correct {g.ok.mean() if len(g) else float('nan'):.3f}"
            + (f" ({by_type})" if by_type else "")
            + f" | {len(f)} questions kept in {f.doc.nunique()} documents | full cache reproduces {f.exact.mean():.3f}"
            + f" | budgets done: {', '.join(f'{b:g}' for b in R.budgets_of(ds))}")
    CURVES = s["CURVES"]
    log("\nshare of the full model's correct answers kept at equal memory (best option per method at each budget):")
    for ds in DATASETS:
        t = CURVES[CURVES.dataset == ds].pivot_table(index="budget", columns="group", values="score")
        log(f"\n{lbl(ds)}")
        log(t.reindex(columns=[c for c in [*GROUPS, *ORACLE, *OTHER] if c in t.columns]).round(3).to_string())
    log("\nours minus each method at each budget, paired over documents, 95% CI:")
    for ds in DATASETS:
        log(f"\n{lbl(ds)}")
        for b in R.budgets_of(ds):
            docs = R.docs_with(ds, b, {**GROUPS, **OTHER})
            ours, _ = R.pick(ds, b, GROUPS[OURS], docs)
            if ours is None:
                continue
            cells = []
            for name, cands in {**GROUPS, **OTHER}.items():
                x, lab = R.pick(ds, b, cands, docs)
                if x is not None and name != OURS:
                    cells.append(f"{name} ({lab.split(' / ')[-1]}) {fmt_ci(*paired(ours, x))}")
            log(f"  {b:g}: " + " | ".join(cells))
    lo_t, hi_t = R.head_train_range
    for label, A in [("all finished budgets", s["AUC_ALL"]),
                     (f"budgets inside the head's training range {lo_t}-{hi_t}", s["AUC_TRAIN"])]:
        if A.empty:
            continue
        has = "ours_minus_this" in A.columns
        A = A.assign(cell=[fmt_ci(r.ours_minus_this, r.lo, r.hi) if has and pd.notna(r.ours_minus_this)
                           else f"average score {r.auc:.3f}" for r in A.itertuples()])
        log(f"\nOOD standing [{label}] (ours minus each method, average score over budgets):")
        log(A.pivot_table(index="group", columns="dataset", values="cell", aggfunc="first")
            .reindex(columns=DATASETS).reindex([g for g in [*GROUPS, *OTHER] if g in set(A.group)]).to_string())
    for title, cv, groups in [("allocation ablations", s["ABL"], ABLATIONS), ("SnapKV observation window", s["WIN"], WINDOW)]:
        log(f"\n{title}:")
        for ds in DATASETS:
            t = cv[cv.dataset == ds].pivot_table(index="budget", columns="group", values="score")
            log(f"  {lbl(ds)}\n" + t.reindex(columns=[c for c in groups if c in t.columns]).round(3).to_string())
    covf = [f for r in roots for f in sorted(glob.glob(f"{r}/meta/*_coverage.csv"))]
    if covf:
        COV = pd.concat([pd.read_csv(f) for f in covf], ignore_index=True)
        COV = COV[COV.dataset.isin(DATASETS)]
        log("\nshare of the answers' attention in each ranking's top 10% of tokens:")
        log(COV.drop(columns=["seed", "doc"]).groupby("dataset").mean().T
            .reindex(columns=DATASETS).sort_values(DATASETS[0], ascending=False).round(3).to_string())
    C = control_table(roots, R)
    if C is not None:
        C = C[C.dataset.isin(DATASETS)]
        log("\nkept questions answered with the whole document evicted (answered from memory):")
        log(C.groupby("dataset").exact.agg(["mean", "sum", "count"]).round(3).to_string())
    if len(s["VAR"]):
        log("\nallocation variability across documents:")
        log(s["VAR"].round(3).to_string(index=False))


def analyze(roots, out_dir, tiers=None, head_train_range=(0.04, 0.16), log=print, exclude_memory=False):
    roots = [str(r) for r in roots]
    R = Results.load(roots, tiers=tiers, head_train_range=head_train_range)
    s = export(R, out_dir, all_results=True)
    report(R, s, log=log, roots=roots)
    if exclude_memory:
        C = control_table(roots, R)
        if C is not None and C.exact.any():
            X = C[C.exact][["dataset", "seed", "fact"]]
            R2 = Results.load(roots, tiers=tiers, head_train_range=head_train_range, exclude=X)
            sub = os.path.join(out_dir, "excluding_memory")
            export(R2, sub, all_results=False)
            log(f"\nsummaries without the {len(X)} questions answered from memory: {sub}")
    return R, s
