"""`lkv compare --ref runs/v4_colab --new runs/<run> --tiers 1`: does a rerun reproduce a reference run?

Report (runs/<new>/compare/report.md, with CSVs next to it):
 1. inputs: same token count N per document, identical kept-question token ids, agreeing full-model grades
 2. score tensors (when the new run computed its own): rank correlation and top-10% overlap per stored scorer,
    correlation of the precision head's per-slot allocation, max |diff| of rd_curves / fixed_split
 3. per-question agreement on `exact` per (scorer, alloc, recipe, budget); `random` is left out (v4 drew it from a
    CUDA generator whose stream depends on the GPU type)
 4. curves: new minus reference per (dataset, group, budget), with a paired bootstrap CI over documents
 5. paper claims: "ours minus X" has the same sign and the same CI-excludes-0 status in both runs
Questions are aligned by (dataset, seed, fact): fact = the question's index among all asked questions.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..io import RunDir, _check_writable
from .groups import GROUPS, ORACLE, OTHER, OURS, ABLATIONS
from .stats import Results, paired_diff, row_files

KEY = ["dataset", "seed", "scorer", "alloc", "recipe", "budget", "fact"]


def _rec(run, ds, seed):
    p = run.score_path(ds, seed)
    return torch.load(p, map_location="cpu", weights_only=False) if p.exists() else None


def _fact_map(recs):
    """(dataset, seed, q) -> fact, from each record's grades."""
    m = {}
    for (ds, seed), rec in recs.items():
        kept = [i for i, g in enumerate(rec["graded"]) if g["ok"]]
        for q, f in enumerate(kept):
            m[(ds, seed, q)] = f
    return m


def _with_fact(df, fmap):
    if "fact" in df.columns and df["fact"].notna().all():
        return df
    df = df.copy()
    df["fact"] = [fmap.get((d, s, q)) for d, s, q in zip(df.dataset, df.seed, df.q)]
    return df


def _topk_overlap(a, b, frac=0.1):
    k = max(1, int(frac * a.shape[-1]))
    ta, tb = a.topk(k, -1).indices, b.topk(k, -1).indices
    inter = [(len(np.intersect1d(x, y)) / k) for x, y in zip(ta.reshape(-1, k).numpy(), tb.reshape(-1, k).numpy())]
    return float(np.mean(inter))


def _rank_corr(a, b):
    a = a.reshape(-1, a.shape[-1]).double().argsort(-1).argsort(-1).double()
    b = b.reshape(-1, b.shape[-1]).double().argsort(-1).argsort(-1).double()
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return float(((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)).mean())


def compare(ref_root, new_root, tiers=(1,), out_dir=None, log=print, noise_floor=None):
    ref, new = RunDir(ref_root), RunDir(new_root)
    out_dir = Path(out_dir or new.root / "compare")
    for run in (ref, new):
        if not run.scores.is_dir():
            raise FileNotFoundError(f"{run.root} has no scores/: compare needs both runs' first passes. A results/ "
                                    "snapshot leaves them out; its compare/ folder holds the report from the full run.")
    _check_writable(out_dir / "report.md")
    out_dir.mkdir(parents=True, exist_ok=True)
    Rn = Results.load([new.root], tiers=list(tiers))
    Rr = Results.load([ref.root], tiers=list(tiers), datasets=Rn.DATASETS)
    lines = [f"# Reproduction report: `{new.root.name}` vs `{ref.root.name}` (tiers {list(tiers)})", ""]
    same_scores = new.scores.resolve() == ref.scores.resolve()

    # 1-2. inputs and score tensors
    docs = sorted(set(zip(Rn.FULL.dataset, Rn.FULL.seed)) | set(zip(Rr.FULL.dataset, Rr.FULL.seed)))
    rrecs, nrecs, rows_in, rows_sc = {}, {}, [], []
    for ds, seed in docs:
        a, b = _rec(ref, ds, seed), _rec(new, ds, seed)
        if a is not None:
            rrecs[(ds, seed)] = a
        if b is not None:
            nrecs[(ds, seed)] = b
        if a is None or b is None:
            rows_in.append(dict(dataset=ds, seed=seed, in_ref=a is not None, in_new=b is not None))
            continue
        ga, gb = [g["ok"] for g in a["graded"]], [g["ok"] for g in b["graded"]]
        rows_in.append(dict(dataset=ds, seed=seed, in_ref=True, in_new=True, same_N=a["N"] == b["N"],
                            same_qs=a["qs"] == b["qs"], kept_ref=sum(ga), kept_new=sum(gb),
                            grades_agree=float(np.mean([x == y for x, y in zip(ga, gb)])) if len(ga) == len(gb) else np.nan))
        if same_scores or a["N"] != b["N"] or not a.get("qs") or not b.get("qs"):
            continue
        for s in a["scores"]:
            if s in b["scores"]:
                rows_sc.append(dict(dataset=ds, seed=seed, tensor=s, rank_corr=_rank_corr(a["scores"][s], b["scores"][s]),
                                    top10_overlap=_topk_overlap(a["scores"][s], b["scores"][s])))
        if "utilities" in a and "utilities" in b:
            ua, ub = a["utilities"].flatten().numpy(), b["utilities"].flatten().numpy()
            rows_sc.append(dict(dataset=ds, seed=seed, tensor="utilities", rank_corr=float(np.corrcoef(ua, ub)[0, 1]),
                                top10_overlap=np.nan))
    INP = pd.DataFrame(rows_in)
    INP.to_csv(out_dir / "inputs.csv", index=False)
    both = INP[INP.get("in_new", True) & INP.get("in_ref", True)] if len(INP) else INP
    lines += ["## 1. Inputs", "",
              f"- documents in both runs: {len(both)} (only reference: {int((~INP.in_new).sum()) if len(INP) else 0}, "
              f"only new: {int((~INP.in_ref).sum()) if len(INP) else 0})"]
    if "same_N" in both:
        lines += [f"- same token count N: {both.same_N.mean():.1%} of documents",
                  f"- identical kept-question token ids: {both.same_qs.mean():.1%} of documents "
                  f"(kept questions: reference {int(both.kept_ref.sum())}, new {int(both.kept_new.sum())})",
                  f"- full-model grades agree on {both.grades_agree.mean():.1%} of asked questions"]
    lines.append("")
    if rows_sc:
        SC = pd.DataFrame(rows_sc)
        SC.to_csv(out_dir / "score_tensors.csv", index=False)
        t = SC.groupby("tensor")[["rank_corr", "top10_overlap"]].agg(["mean", "min"]).round(4)
        lines += ["## 2. Score tensors (new first pass vs reference)", "", "```", t.to_string(), "```", ""]
    else:
        lines += ["## 2. Score tensors", "", "Skipped: the new run replays the reference's stored scores." if same_scores
                  else "No overlapping score tensors.", ""]
    extra = []
    for name in ("rd_curves.pt", "fixed_split.pt"):
        pa, pb = ref.root / name, new.root / name
        if pa.exists() and pb.exists():
            A, B = torch.load(pa, map_location="cpu", weights_only=False), torch.load(pb, map_location="cpu", weights_only=False)
            if isinstance(A, dict):
                common = sorted(set(A) & set(B))
                d = max(float((A[k] - B[k]).abs().max()) for k in common) if common else float("nan")
            else:
                d = float((A - B).abs().max())
            extra.append(f"- {name}: max |new - reference| = {d:.3g}")
    if extra:
        lines += extra + [""]

    # 3. per-question agreement
    fmap_r, fmap_n = _fact_map(rrecs), _fact_map(nrecs)
    A = _with_fact(Rr.COMP, fmap_r)[KEY + ["exact"]]
    B = _with_fact(Rn.COMP, fmap_n)[KEY + ["exact"]]
    M = A.merge(B, on=KEY, suffixes=("_ref", "_new"))
    M["agree"] = M.exact_ref == M.exact_new
    AG = M.groupby(["dataset", "scorer", "alloc", "recipe", "budget"]).agg(
        agreement=("agree", "mean"), questions=("agree", "size"), ref=("exact_ref", "mean"),
        new=("exact_new", "mean")).reset_index()
    AG.to_csv(out_dir / "agreement.csv", index=False)
    nonrandom = M[M.scorer != "random"]
    overall = nonrandom.agree.mean() if len(nonrandom) else float("nan")
    lines += ["## 3. Per-question agreement on `exact` (random excluded)", "",
              f"- overall: {overall:.2%} of {len(nonrandom)} (question, method, budget) results"]
    by_ds = nonrandom.groupby("dataset").agree.mean()
    lines += [f"- {ds}: {v:.2%}" for ds, v in by_ds.items()]
    by_rc = nonrandom.groupby("recipe").agg(agree=("agree", "mean"), n=("agree", "size"),
                                            net=("exact_new", "sum")).assign(
        net=lambda t: t.net - nonrandom.groupby("recipe").exact_ref.sum())
    lines += ["- by precision recipe (net = questions new minus reference; flips with no net direction are numerics): "
              + "; ".join(f"{r} {x.agree:.2%} of {x.n} (net {int(x.net):+d})" for r, x in by_rc.iterrows())]
    worst = AG[AG.scorer != "random"].nsmallest(8, "agreement")
    lines += ["", "Lowest-agreement methods:", "", "```", worst.round(3).to_string(index=False), "```", ""]

    # 4. curves
    groups = {**GROUPS, **ORACLE, **OTHER}
    rows_cv = []
    for ds in Rn.DATASETS:
        for b in Rn.budgets_of(ds):
            for kind, G in (("main", groups), ("ablation", ABLATIONS)):
                docs = Rn.docs_with(ds, b, G) & Rr.docs_with(ds, b, G)      # the documents both runs have
                if not docs:
                    continue
                for name, cands in G.items():
                    sn, ln = Rn.pick(ds, b, cands, docs)
                    sr, lr = Rr.pick(ds, b, cands, docs)
                    if sn is None or sr is None:
                        continue
                    dn, dr = sn.groupby(level="doc").mean(), sr.groupby(level="doc").mean()
                    dn, dr = dn.align(dr, join="inner")
                    m, lo, hi = paired_diff((dn - dr).values) if len(dn) > 1 else (np.nan, np.nan, np.nan)
                    rows_cv.append(dict(dataset=ds, kind=kind, group=name, budget=b, ref=sr.mean(), new=sn.mean(),
                                        diff=sn.mean() - sr.mean(), doc_diff=m, lo=lo, hi=hi, pick_ref=lr, pick_new=ln))
    CV = pd.DataFrame(rows_cv).drop_duplicates(["dataset", "group", "budget"])
    CV.to_csv(out_dir / "curves.csv", index=False)
    big = CV[CV["diff"].abs() > 0.05]
    lines += ["## 4. Curves (new minus reference)", "",
              f"- largest |difference|: {CV['diff'].abs().max():.3f}; {len(big)} of {len(CV)} cells differ by more "
              "than 5 points", "", "```",
              CV[["dataset", "group", "budget", "ref", "new", "diff", "lo", "hi"]].round(3).to_string(index=False),
              "```", ""]
    expected = CV[(CV.pick_ref.str.startswith("random")) | (CV.pick_new.str.startswith("random"))]
    if len(expected):
        lines += ["Cells whose pick involves `random` (GPU-dependent in v4, not expected to match): "
                  + ", ".join(f"{r.dataset}/{r.group}/{r.budget:g}" for r in expected.itertuples()), ""]

    # 5. claims
    rows_cl = []
    for ds in Rn.DATASETS:
        for b in Rn.budgets_of(ds):
            docs = Rr.docs_with(ds, b, {**GROUPS, **OTHER}) & Rn.docs_with(ds, b, {**GROUPS, **OTHER})
            if len(docs) < 2:
                continue
            for R, side in ((Rr, "ref"), (Rn, "new")):
                ours, _ = R.pick(ds, b, GROUPS[OURS], docs)
                if ours is None:
                    continue
                for name, cands in {**GROUPS, **OTHER}.items():
                    if name == OURS:
                        continue
                    x, _ = R.pick(ds, b, cands, docs)
                    if x is None:
                        continue
                    A_, B_ = ours.align(x, join="inner")
                    m, lo, hi = paired_diff((A_ - B_).groupby(level="doc").mean().values)
                    rows_cl.append(dict(dataset=ds, budget=b, vs=name, side=side, diff=m, lo=lo, hi=hi))
    CL = pd.DataFrame(rows_cl)
    if len(CL):
        W = CL.pivot_table(index=["dataset", "budget", "vs"], columns="side", values=["diff", "lo", "hi"]).dropna()
        sig = lambda s: np.where(W[("lo", s)] > 0, "ours better", np.where(W[("hi", s)] < 0, "ours worse", "n.s."))  # noqa
        W = W.assign(ref_claim=sig("ref"), new_claim=sig("new"))
        W["same"] = W.ref_claim == W.new_claim
        W.to_csv(out_dir / "claims.csv")
        changed = W[~W.same]
        lines += ["## 5. Paper claims (ours minus each method; 95% CI over documents)", "",
                  f"- {int(W.same.sum())} of {len(W)} claims unchanged"]
        if len(changed):
            lines += ["", "Changed:", "", "```", changed[["ref_claim", "new_claim"]].to_string(), "```"]
        lines.append("")
    else:
        W = pd.DataFrame()

    # verdict
    verdict = dict(per_question_agreement=overall, max_abs_curve_diff=float(CV["diff"].abs().max()) if len(CV) else None,
                   cells_over_5_points=int(len(big)), claims_changed=int((~W.same).sum()) if len(W) else None,
                   noise_floor=noise_floor)
    if noise_floor is not None:
        verdict["agreement_pass"] = bool(overall >= noise_floor - 0.01)
    verdict["curves_pass"] = bool(len(big) == 0)
    verdict["claims_pass"] = bool(len(W) and W.same.all())
    lines += ["## Verdict", "", "```", json.dumps(verdict, indent=1, default=str), "```"]
    (out_dir / "report.md").write_text("\n".join(lines))
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=1, default=str))
    log("\n".join(lines))
    return verdict
