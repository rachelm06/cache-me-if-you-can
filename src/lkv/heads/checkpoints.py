"""Trained heads live in <heads_dir>/<model slug>/{rank_head,alloc_head}.pt (state dicts)."""
from __future__ import annotations

from pathlib import Path

import torch

from ..config import REPO, model_slug
from .models import AllocHead, RankHead


def heads_dir(cfg) -> Path:
    d = Path(cfg.get("heads_dir", "checkpoints"))
    return (d if d.is_absolute() else REPO / d) / model_slug(cfg["model"])


def heads_available(cfg) -> bool:
    d = heads_dir(cfg)
    return (d / "rank_head.pt").exists() and (d / "alloc_head.pt").exists()


def load_heads(rt):
    """(ranking head, precision head) on rt.DEV in eval mode, or raise FileNotFoundError."""
    d = heads_dir(rt.cfg)
    head = RankHead(rt.D, rt.cfg["hidden"], rt.NL * rt.KVH).to(rt.DEV)
    alloc = AllocHead(rt.D, rt.cfg["hidden"], rt.NL, rt.KVH).to(rt.DEV)
    for m, name in ((head, "rank_head.pt"), (alloc, "alloc_head.pt")):
        p = d / name
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Put the trained heads there, or train them with "
                                    "`python -m lkv train-heads`.")
        m.load_state_dict(torch.load(p, map_location=rt.DEV, weights_only=True))
        m.eval()
    return head, alloc
