"""Per-document first pass (v4 cell 11): the full model's graded answers (targets kept as token ids) and every stored
scorer's token scores, saved once to scores/<ds>_<seed>.pt and reused by every tier and budget. `Doc` is one test
document ready to evaluate: its full-precision cache (re-prefilled lazily) plus the saved scores."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch

from ..allocation import hard_plan
from ..io import ReadOnlyRun, save_atomic
from ..passes import answer_logits, attn_to_doc, full_model_questions, prefill
from ..scorers import SCORERS

# v4's stored scorers, in its order (new scorers are appended after these).
V4_ORDER = ["snapkv", "snapkv_full", "expected_attention", "kvzip", "learned", "oracle", "rd_probe"]


@dataclass
class FirstPass:
    """What a first-pass scorer may use."""
    rt: object
    ids: list
    N: int
    cache: tuple
    feats: torch.Tensor
    snap: torch.Tensor
    surp: torch.Tensor
    label: torch.Tensor
    head: object = None
    alloc: object = None


def stored_scorer_names(heads_ok=True):
    names = [n for n, s in SCORERS.items() if s.kind == "first_pass" and (heads_ok or not s.requires_heads)]
    return [n for n in V4_ORDER if n in names] + [n for n in names if n not in V4_ORDER]


def _compute(fp, names):
    out, done = {}, set()
    for n in names:
        spec = SCORERS[n]
        if id(spec) in done:
            continue
        done.add(id(spec))
        res = spec.fn(fp)
        if isinstance(res, dict):
            out.update(res)
        else:
            out[n] = res
    return {n: out[n] for n in names}


@torch.no_grad()
def first_pass(rt, task, run, seed, heads=(None, None)):
    head, alloc = heads
    body, facts = task.make_doc("test", seed)
    ids = rt.prefix_ids(body)
    N = len(ids)
    cache, feats, snap, surp, channels = prefill(rt, ids, qnorm=True)
    kept, qs, grades = full_model_questions(rt, facts, cache, N, task.grade)
    rec = dict(dataset=task.name, seed=seed, N=N, qs=qs,
               graded=[dict(type=f["type"], gold=g, pred=p, ok=ok) for f, (g, p, ok) in zip(facts, grades)],
               facts=[dict(type=f["type"], depth=f["depth"]) for f in kept])
    if qs:
        label = 0
        for ctx, a in qs:                           # oracle: attention the correct answers paid to each token
            _, out = answer_logits(rt, cache, N, ctx, a, attn=True)
            label = label + attn_to_doc(rt, out, N)
            del out
        fp = FirstPass(rt, ids, N, cache, feats, snap, surp, label, head, alloc)
        names = stored_scorer_names(heads_ok=head is not None)
        sc = _compute(fp, names)
        rec.update(scores={k: v.float().cpu() for k, v in sc.items()}, label=label.float().cpu(),
                   surp=surp.float().cpu(), rd_channels=channels.float().cpu(),
                   score_versions={k: SCORERS[k].version for k in sc})
        if alloc is not None:
            rec["utilities"] = alloc(feats).float().cpu()
    save_atomic(rec, run.score_path(task.name, seed))
    _write_summary(run, rec)
    del cache
    torch.cuda.empty_cache()
    return rec


def _write_summary(run, rec):
    try:
        p = run.score_summary_path(rec["dataset"], rec["seed"])
        tmp = f"{p}.tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(dict(N=rec["N"], n_qs=len(rec["qs"]), n_facts=len(rec["graded"])), f)
        os.replace(tmp, p)
    except OSError:
        pass                                        # read-only (replayed) scores: summaries are optional


def rec_summary(run, ds, seed):
    """{N, n_qs} of a scored document without loading its tensors (falls back to the full record); None if absent."""
    p = run.score_summary_path(ds, seed)
    if p.exists():
        return json.loads(p.read_text())
    sp = run.score_path(ds, seed)
    if sp.exists():
        rec = torch.load(sp, map_location="cpu", weights_only=False)
        return dict(N=rec["N"], n_qs=len(rec["qs"]), n_facts=len(rec["graded"]))
    return None


def load_rec(rt, task, run, seed, heads=(None, None), compute=True):
    p = run.score_path(task.name, seed)
    if os.path.exists(p):
        return torch.load(p, map_location="cpu", weights_only=False)
    if not compute:
        return None
    return first_pass(rt, task, run, seed, heads)


@torch.no_grad()
def ensure_scores(rt, task, run, rec, names, heads=(None, None)):
    """Compute stored scorers that are missing from `rec` (or stale: another version) and merge them in."""
    if not rec.get("qs"):
        return rec
    vers = rec.get("score_versions", {})
    missing = [n for n in names if SCORERS[n].kind == "first_pass"
               and (n not in rec["scores"] or vers.get(n, 1) != SCORERS[n].version)]
    if not missing:
        return rec
    if run.readonly or run.scores.is_symlink():
        raise ReadOnlyRun(f"{task.name} seed {rec['seed']}: scorers {missing} are missing from replayed scores")
    ids = rt.prefix_ids(task.make_doc("test", rec["seed"])[0])
    assert len(ids) == rec["N"], "the document changed since its scores were saved"
    cache, feats, snap, surp, _ = prefill(rt, ids)
    fp = FirstPass(rt, ids, rec["N"], cache, feats, snap, surp, rec["label"].to(rt.DEV), *heads)
    new = _compute(fp, missing)
    rec["scores"].update({k: v.float().cpu() for k, v in new.items()})
    rec.setdefault("score_versions", {}).update({k: SCORERS[k].version for k in new})
    save_atomic(rec, run.score_path(task.name, rec["seed"]))
    return rec


def kept_fact_index(rec):
    """Index (among all asked questions) of each kept question: rec["qs"][j] is fact kept_fact_index(rec)[j]."""
    return [i for i, g in enumerate(rec["graded"]) if g["ok"]]


class Doc:
    """One test document ready to evaluate: its full-precision cache (prefilled on first use) plus the saved scores."""

    def __init__(self, rt, task, rec):
        self.rt, self.task, self.rec = rt, task, rec
        self.N, self.qs = rec["N"], rec["qs"]
        self.ds, self.seed = rec["dataset"], rec["seed"]
        self.doc = self.seed - task.seed_base
        self._cache, self._scores, self._plans = None, {}, {}

    @property
    def cache(self):
        if self._cache is None:
            ids = self.rt.prefix_ids(self.task.make_doc("test", self.seed)[0])
            assert len(ids) == self.N, "the document changed since its scores were saved"
            self._cache = prefill(self.rt, ids)[0]
        return self._cache

    def score(self, name):
        if name not in self._scores:
            spec = SCORERS.get(name)
            if spec is not None and spec.kind == "doc":
                s = spec.fn(self)
            else:
                s = self.rec["scores"][name].to(self.rt.DEV)
            self._scores[name] = s
        return self._scores[name]

    def head_plan(self, budget, equal_layers=False):
        key = (round(budget, 6), equal_layers)
        if key not in self._plans:
            self._plans[key] = hard_plan(self.rec["utilities"].to(self.rt.DEV), budget, self.rt.cfg["sink"],
                                         equal_layers=equal_layers)
        return self._plans[key]

    def release(self):
        self._cache, self._scores, self._plans = None, {}, {}
