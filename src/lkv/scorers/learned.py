"""The learned ranking head's scores (pooled like SnapKV)."""
from ..allocation import pool
from ..heads.models import rank_scores
from .base import register_scorer


@register_scorer("learned", requires_heads=True)
def learned(fp):
    rt = fp.rt
    return pool(rank_scores(fp.head, fp.feats, rt.NL, rt.KVH), rt.cfg["pool"])
