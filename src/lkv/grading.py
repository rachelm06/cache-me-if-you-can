"""Grading the full model's answers against gold (v4 cell 4), plus a stricter mode for the multi-hop tasks.

mode "lenient" (v4, SQuAD and needles): correct if the normalized answer contains the normalized gold, or token-F1
    >= 0.5.
mode "word" (multi-hop): like lenient, but the gold (or any alias) must appear on word boundaries, so a short alias
    like "us" doesn't match "business".
"""
import collections
import re
import string

_PUNCT = set(string.punctuation)


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    return " ".join(w for w in s.split() if w not in {"a", "an", "the"})


def _f1_ok(p, g):
    common = sum((collections.Counter(p.split()) & collections.Counter(g.split())).values())
    if common == 0:
        return False
    prec, rec = common / len(p.split()), common / len(g.split())
    return 2 * prec * rec / (prec + rec) >= 0.5


def is_correct(pred, gold):
    """SQuAD-style lenient grading: correct if the answer contains the gold answer or token-F1 >= 0.5. (v4)"""
    p, g = norm(pred), norm(gold)
    if not p:
        return False
    if g in p:
        return True
    return _f1_ok(p, g)


def is_correct_word(pred, gold, aliases=()):
    p = norm(pred)
    if not p:
        return False
    for a in [gold, *aliases]:
        g = norm(a)
        if not g:
            continue
        if re.search(rf"(?:^| ){re.escape(g)}(?: |$)", p) or _f1_ok(p, g):
            return True
    return False


def grader(mode: str):
    """(pred, fact) -> bool for a task's grading mode."""
    if mode == "lenient":
        return lambda pred, f: is_correct(pred, f["value"])
    if mode == "word":
        return lambda pred, f: is_correct_word(pred, f["value"], f.get("aliases", ()))
    raise ValueError(f"unknown grading mode {mode!r}")
