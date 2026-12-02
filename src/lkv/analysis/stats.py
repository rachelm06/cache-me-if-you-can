"""Tables and statistics (v4 cell 14; the variability table from cell 15). A verbatim port: given the same rows it
reproduces v4's summary files byte for byte (tests/test_golden_analysis.py).

    R = Results.load(["runs/v4_colab"], tiers=[1])
    R.curves({**GROUPS, **ORACLE, **OTHER})
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from .groups import ABLATIONS, DATASET_ORDER, GROUPS, OURS

_trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy >= 2 renamed it


def row_files(run_root, ds, tiers=None):
    """A run's per-document row files for one dataset, sorted (v4 order). tiers=None: all tiers."""
    files = sorted(glob.glob(f"{run_root}/rows/{ds}/*.csv"))
    if tiers is None:
        return files
    keep = ("_full.csv",) + tuple(f"_t{t}.csv" for t in tiers)
    return [f for f in files if f.endswith(keep)]


def datasets_in(roots):
    found = {d for r in roots for d in os.listdir(f"{r}/rows") if glob.glob(f"{r}/rows/{d}/*.csv")} \
        if roots else set()
    return [d for d in DATASET_ORDER if d in found] + sorted(found - set(DATASET_ORDER))


def boot_ci(s, n=2000, seed=0):
    """95% CI of the question-weighted mean, resampling documents."""
    per = s.groupby(level="doc").agg(["sum", "count"])
    r = np.random.default_rng(seed).integers(0, len(per), (n, len(per)))
    m = per["sum"].values[r].sum(1) / per["count"].values[r].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def paired_diff(d, n=2000, seed=0):
    """Mean of per-document differences and its 95% bootstrap CI over documents."""
    d = np.asarray(d, dtype=float)
    r = np.random.default_rng(seed).choice(d, (n, len(d))).mean(1)
    return d.mean(), np.percentile(r, 2.5), np.percentile(r, 97.5)


def paired(a, b):
    A, B = a.align(b, join="inner")
    return paired_diff((A - B).groupby(level="doc").mean().values)


def fmt_ci(m, lo, hi):
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


class Results:
    def __init__(self, ALL: pd.DataFrame, roots=(), head_train_range=(0.04, 0.16), datasets=None):
        self.roots = list(roots)
        ALL = ALL.copy()
        ALL["budget"] = ALL.budget.round(6)
        self.ALL = ALL
        self.DATASETS = datasets or [d for d in DATASET_ORDER if d in set(ALL.dataset)] + \
            sorted(set(ALL.dataset) - set(DATASET_ORDER))
        self.FULL = ALL[ALL.scorer == "full"]
        COMP = ALL[ALL.scorer != "full"].copy()
        COMP["sa"] = COMP.scorer + "|" + COMP.alloc
        self.COMP = COMP
        self.BY = {k: g for k, g in COMP.groupby(["dataset", "budget"])}
        self.head_train_range = tuple(head_train_range)
        self._alloc = None

    @classmethod
    def load(cls, roots, tiers=None, head_train_range=(0.04, 0.16), datasets=None, exclude=None):
        """Rows of one or more runs (each dataset must come from one run). tiers=None: every tier found.
        exclude: optional DataFrame of (dataset, seed, fact) questions to drop (e.g. answerable without the doc)."""
        roots = [str(r) for r in roots]
        dss = datasets or datasets_in(roots)
        frames, owner = [], {}
        for d in dss:
            for r in roots:
                files = row_files(r, d, tiers)
                if not files:
                    continue
                if d in owner:
                    raise ValueError(f"dataset {d} has rows in both {owner[d]} and {r}")
                owner[d] = r
                frames += [pd.read_csv(f) for f in files]
        ALL = pd.concat(frames, ignore_index=True)
        if exclude is not None and len(exclude):
            key = ["dataset", "seed", "fact"]
            ALL = ALL.merge(exclude[key].drop_duplicates().assign(_x=1), on=key, how="left")
            ALL = ALL[ALL._x.isna()].drop(columns="_x")
        R = cls(ALL, roots, head_train_range, [d for d in dss if d in owner])
        R.owner = owner
        return R

    # ---- cell 14 ----
    def pick(self, ds, b, cands, docs=None):
        """Per-question exact scores [(doc, q)] of the best (variant, precision) among `cands`, and its label."""
        g = self.BY.get((ds, b))
        if g is None:
            return None, None
        g = g[g.sa.isin(cands)]
        if docs is not None:
            g = g[g.doc.isin(docs)]
        if g.empty:
            return None, None
        sa, r = g.groupby(["sa", "recipe"]).exact.mean().idxmax()
        s = g[(g.sa == sa) & (g.recipe == r)].set_index(["doc", "q"]).exact.astype(float)
        return s, f"{sa.replace('|', ' / ')} / {r}"

    def docs_with(self, ds, b, groups):
        """Documents that every group with any results at this budget has."""
        g = self.BY.get((ds, b))
        if g is None:
            return set()
        sets = [set(g[g.sa.isin(c)].doc) for c in groups.values()]
        sets = [s for s in sets if s]
        return set.intersection(*sets) if sets else set()

    def budgets_of(self, ds):
        return sorted(self.COMP[self.COMP.dataset == ds].budget.unique())

    def curves(self, groups):
        recs = []
        for ds in self.DATASETS:
            for b in self.budgets_of(ds):
                docs = self.docs_with(ds, b, groups)
                for name, cands in groups.items():
                    s, lab = self.pick(ds, b, cands, docs)
                    if s is None:
                        continue
                    lo, hi = boot_ci(s)
                    recs.append(dict(dataset=ds, group=name, budget=b, score=s.mean(), lo=lo, hi=hi, pick=lab,
                                     questions=len(s), docs=s.index.get_level_values("doc").nunique()))
        return pd.DataFrame(recs)

    def auc_vs_ours(self, groups, lo_b=None, hi_b=None):
        """Area under each method's score-vs-memory curve (trapezoid over the finished budgets, divided by the budget
        range, so it reads as an average score), per document; and our minus theirs with a CI over documents."""
        recs = []
        for ds in self.DATASETS:
            bs = [b for b in self.budgets_of(ds)
                  if (lo_b is None or b >= lo_b - 1e-9) and (hi_b is None or b <= hi_b + 1e-9)]
            if len(bs) < 2:
                continue
            docs = set.intersection(*[self.docs_with(ds, b, groups) for b in bs])
            per = {}
            for name, cands in groups.items():
                cols = {}
                for b in bs:
                    s, _ = self.pick(ds, b, cands, docs)
                    if s is None:
                        break
                    cols[b] = s.groupby(level="doc").mean()
                else:
                    M = pd.DataFrame(cols).dropna()
                    per[name] = pd.Series(_trapz(M.values, np.array(bs), axis=1) / (bs[-1] - bs[0]), index=M.index)
            for name, a in per.items():
                row = dict(dataset=ds, group=name, auc=a.mean(), budgets=f"{bs[0]:g}-{bs[-1]:g} ({len(bs)} points)",
                           docs=len(a))
                if name != OURS and OURS in per:
                    row.update(zip(("ours_minus_this", "lo", "hi"), paired_diff((per[OURS] - a).dropna().values)))
                recs.append(row)
        return pd.DataFrame(recs)

    # ---- cell 15: how much the precision head's allocation varies across documents ----
    def load_alloc(self):
        if self._alloc is None:
            import torch
            A = {}
            for r in self.roots:
                for f in sorted(glob.glob(f"{r}/alloc/*.pt")):
                    ds, seed = os.path.basename(f)[:-3].rsplit("_", 1)
                    if getattr(self, "owner", {}).get(ds, r) != r:
                        continue
                    A[(ds, int(seed))] = torch.load(f, weights_only=False)
            self._alloc = A
        return self._alloc

    def per_slot(self, ds, b):
        """[documents, NL, KVH] memory the head gave each slot at budget b."""
        ALLOC = self.load_alloc()
        P = [A[b]["per_slot"] for (d, _), A in sorted(ALLOC.items()) if d == ds and b in A]
        return np.stack(P) if P else np.zeros((0, 1, 1))

    def variability(self):
        ALLOC = self.load_alloc()
        VAR = []
        for ds in self.DATASETS:
            for b in self.budgets_of(ds):
                P = self.per_slot(ds, b)
                if len(P) < 2:
                    continue
                flat = P.reshape(len(P), -1)
                C = np.corrcoef(flat)
                live = flat.mean(0) > 1e-3
                row = dict(dataset=ds, budget=b, docs=len(P),
                           pairwise_r=C[np.triu_indices(len(P), 1)].mean(),
                           slot_cv_median=np.median(flat[:, live].std(0) / flat[:, live].mean(0)),
                           share_evicted=np.mean([ALLOC[k][b]["evict"] for k in ALLOC if k[0] == ds and b in ALLOC[k]]))
                ref = self.per_slot("squad", b)
                if ds != "squad" and len(ref):
                    m = ref.reshape(len(ref), -1).mean(0)
                    row["r_vs_squad_mean"] = np.mean([np.corrcoef(p, m)[0, 1] for p in flat])
                docs = self.docs_with(ds, b, ABLATIONS)
                fixed, _ = self.pick(ds, b, ["learned|fixed split"], docs)
                split, _ = self.pick(ds, b, ["learned|head split"], docs)
                ours, _ = self.pick(ds, b, GROUPS[OURS], docs)
                if fixed is not None and split is not None:
                    row["fixed_minus_per_doc_split"] = fmt_ci(*paired(fixed, split))
                if fixed is not None and ours is not None:
                    row["ours_minus_fixed_split"] = fmt_ci(*paired(ours, fixed))
                VAR.append(row)
        return pd.DataFrame(VAR)
