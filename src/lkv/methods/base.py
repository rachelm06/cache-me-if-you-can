from __future__ import annotations

import collections
import os

import torch

from ..allocation import cost, hard_plan
from ..io import save_atomic

Unit = collections.namedtuple("Unit", "scorer alloc recipe build")
FULL_UNIT = Unit("full", "none", "fp16", None)

ALLOCS: dict[str, tuple] = {}            # name -> (factory, requires_heads)


def register_alloc(name, requires_heads=False):
    def deco(factory):
        ALLOCS[name] = (factory, requires_heads)
        return factory
    return deco


class MethodContext:
    """What builders need beyond the document: the runtime, the run folder (fixed split, RD curves) and, for
    computing a missing fixed split in `prepare`, the precision head and a SQuAD task."""

    def __init__(self, rt, run, alloc_head=None, squad_task=None, allow_write=False):
        self.rt, self.run, self.sink = rt, run, rt.cfg["sink"]
        self.alloc_head, self.squad_task, self.allow_write = alloc_head, squad_task, allow_write
        self._fixed = None
        self._fixed_u = []
        self._rd = None

    # ---- fixed average layer split (v4 cell 10) ----
    def _load_fixed(self):
        if self._fixed is None:
            p = self.run.fixed_split
            self._fixed = torch.load(p, weights_only=False) if os.path.exists(p) else {}
        return self._fixed

    @torch.no_grad()
    def fixed_split(self, budget):
        """The precision head's memory per (layer, KV head) at this budget, averaged over SQuAD training documents
        (never test documents). Used as ONE allocation for every test document, with the learned ranking.
        Workers only read fixed_split.pt (written by `prepare`), so array tasks never race on it."""
        FIXED, key = self._load_fixed(), round(float(budget), 6)
        if key not in FIXED:
            if not self.allow_write:
                raise RuntimeError(f"fixed_split.pt has no entry for budget {key}: run `lkv prepare` first")
            rt = self.rt
            from ..passes import prefill
            if not self._fixed_u:
                for i in range(rt.cfg["fixed_split_docs"]):
                    feats = prefill(rt, rt.prefix_ids(self.squad_task.make_doc("train", 90_000 + i)[0]))[1]
                    self._fixed_u.append(self.alloc_head(feats).cpu())
            S, C = self.sink, cost(rt.DEV)
            FIXED[key] = torch.stack([C[hard_plan(u.to(rt.DEV), budget, S)[0][:, :, S:]].mean(-1)
                                      for u in self._fixed_u]).mean(0).cpu()
            save_atomic(FIXED, self.run.fixed_split)
        return FIXED[key].to(self.rt.DEV)

    # ---- RDKV calibration curves (v4 cell 10) ----
    @property
    def rd_curves(self):
        if self._rd is None:
            from .rdkv import rd_calibrate
            self._rd = rd_calibrate(self)
        return self._rd


def make_roster(units_cfg, ctx, heads_ok=True, log=print):
    """Expand roster YAML entries into Units, scorers outermost then recipes (v4's make_roster order). Without trained
    heads (and no stored head outputs), methods that need them are dropped with a warning."""
    from ..scorers import SCORERS
    U, dropped = [], []
    for e in units_cfg:
        scorers = e["scorer"] if isinstance(e["scorer"], list) else [e["scorer"]]
        recipes = e["recipe"] if isinstance(e["recipe"], list) else [e["recipe"]]
        factory, alloc_needs_heads = ALLOCS[e["alloc"]]
        for s in scorers:
            for r in recipes:
                spec = SCORERS.get("rd_probe" if s == "rdkv" else s)
                needs = alloc_needs_heads or (spec is not None and spec.requires_heads)
                if needs and not heads_ok:
                    dropped.append(f"{s}/{e['alloc']}/{r}")
                    continue
                U.append(Unit(s, e["alloc"], r, factory(ctx, s, r)))
    if dropped:
        log(f"no trained heads for {ctx.rt.cfg['model']}: dropped {len(dropped)} methods ({', '.join(dropped)})")
    return U
