"""SQuAD documents (v4 cell 3, make_squad_doc): ~4k tokens of SQuAD Wikipedia paragraphs; questions spread across the
paragraphs (one per paragraph), so nothing marks in advance which text will be asked about. Train documents come from
SQuAD train, test documents from SQuAD validation (different articles)."""
from __future__ import annotations

import random

from .base import Task, register_task

_SQ = {}


def load_squad(split):
    if split not in _SQ:
        from datasets import load_dataset
        by_ctx = {}
        for ex in load_dataset("rajpurkar/squad", split=split):
            a = ex["answers"]["text"][0].strip()
            if len(a.split()) <= 5:
                by_ctx.setdefault(ex["context"], []).append((ex["question"].strip(), a))
        _SQ[split] = list(by_ctx.items())
    return _SQ[split]


@register_task("squad")
class SquadTask(Task):
    SPLITS = {"train": "train", "test": "validation"}

    def make_doc(self, split, seed):
        tok, CFG = self.tok, self.cfg
        r, P = random.Random(seed), load_squad(self.SPLITS[split])
        blocks, n, used = [], 0, set()
        while n < CFG["doc_tokens"]:
            j = r.randrange(len(P))
            if j not in used:
                used.add(j)
                blocks.append(j)
                n += len(tok(P[j][0], add_special_tokens=False).input_ids)
        r.shuffle(blocks)
        facts = []
        for pos in sorted(r.sample(range(len(blocks)), min(CFG["questions_per_doc"], len(blocks)))):
            q, a = r.choice(P[blocks[pos]][1])
            facts.append(dict(type="squad", value=a, a="Answer:", depth=pos / len(blocks),
                              q=q + " Answer with a short phrase copied from the document."))
        return "\n\n".join(P[j][0] for j in blocks), facts
