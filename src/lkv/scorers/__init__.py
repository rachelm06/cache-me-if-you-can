"""Token scorers: each gives every document token an importance score per layer and KV head, [NL, KVH, N].
All are query-agnostic: like the learned heads, they score the document before any question.

Two kinds:
  "first_pass": computed once per document in the first pass and stored in scores/<ds>_<seed>.pt (rec["scores"]).
  "doc":        cheap, recomputed from the stored record whenever needed (random, recent, surprisal).

Add one with:

    @register_scorer("my_scorer", version=1)
    def my_scorer(fp):                  # fp: FirstPass context (rt, ids, N, cache, feats, snap, surp, label, heads...)
        return scores                   # [NL, KVH, N] tensor

then list it in a roster YAML. Bump `version` when its definition changes: stored scores with another version are
recomputed. Records written by the v4 notebook count as version 1.
"""
from .base import SCORERS, ScorerSpec, first_pass_scorers, register_scorer  # noqa: F401
from . import simple, kvpress_scorers, learned  # noqa: F401  (register the built-in scorers)
