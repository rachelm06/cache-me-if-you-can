from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ScorerSpec:
    name: str
    fn: Callable
    kind: str = "first_pass"          # "first_pass" (stored) or "doc" (recomputed from the record)
    version: int = 1
    requires_heads: bool = False
    provides: tuple = field(default_factory=tuple)   # joint scorers: names this one call fills in


SCORERS: dict[str, ScorerSpec] = {}


def register_scorer(name, kind="first_pass", version=1, requires_heads=False, provides=None):
    """Register fn(fp) -> tensor [NL, KVH, N] (or, with provides=(a, b), a dict {a: tensor, b: tensor})."""
    def deco(fn):
        names = tuple(provides) if provides else (name,)
        spec = ScorerSpec(name, fn, kind, version, requires_heads, names)
        for n in names:
            SCORERS[n] = spec
        return fn
    return deco


def first_pass_scorers(names=None, heads=True):
    """Stored scorers to compute, in registration order (v4's order for the built-in ones)."""
    out = []
    for n, s in SCORERS.items():
        if s.kind != "first_pass" or (names is not None and n not in names) or (s.requires_heads and not heads):
            continue
        out.append(n)
    return out
