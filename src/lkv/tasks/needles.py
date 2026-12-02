"""Needle documents (v4 cell 3).
needles:      templated facts (secret code, home city, favourite colour) hidden in WikiText; "color" is never seen in
              training. Out of distribution for the SQuAD-trained heads.
hard_needles: 96 facts in ~4k tokens (about 29% of the tokens), only 16 asked, and the filler keeps paragraphs with
              digits, so the codes are not the only numbers. The heads must choose between facts."""
from __future__ import annotations

import random
import re

from .base import Task, register_task

FIRST = "Ada Boris Celia Dmitri Elena Farid Greta Hugo Ines Jonas Kira Luca Mira Nadia Oscar Petra Quinn Rosa Stefan Tara Umar Vera Wanda Xavier Yuki Zane Alma Bruno Cora Dario".split()
LAST = "Abbott Brennan Castillo Dvorak Eklund Ferreira Galloway Hartmann Ivanova Jansen Kowalski Lindqvist Moreau Novak Okafor Pereira Quintero Rasmussen Sato Tanaka Ulrich Varga Whitfield Yilmaz Zeller".split()
CITIES = "Lisbon Oslo Nairobi Lima Hanoi Quito Dublin Prague Seoul Austin Denver Perth Tunis Krakow Porto Bergen Leeds Kyoto Dakar Cusco Malmo Graz Turin Ghent".split()
COLORS = "crimson teal amber violet olive maroon indigo coral turquoise lavender beige magenta ochre scarlet cobalt emerald mustard charcoal ivory salmon".split()
TEMPLATES = {
    "code":  dict(fact="The secret code of {n} is {v}.", q="What is the secret code of {n}?",
                  a="The secret code of {n} is", val=lambda r: "".join(r.choice("0123456789") for _ in range(5))),
    "city":  dict(fact="{n} lives in the city of {v}.", q="In which city does {n} live?",
                  a="{n} lives in the city of", val=lambda r: r.choice(CITIES)),
    "color": dict(fact="The favorite color of {n} is {v}.", q="What is the favorite color of {n}?",
                  a="The favorite color of {n} is", val=lambda r: r.choice(COLORS)),
}
TYPES = {"train": ["code", "city"], "test": ["code", "city", "color"]}
NAMES = [f"{a} {b}" for a in FIRST for b in LAST]

_WIKI = {}


def wikitext(digits):
    """WikiText-103 paragraphs for the needles filler, loaded on first use (test = last 30% of paragraphs).
    digits=False drops paragraphs containing digits (needles); digits=True keeps them (hard needles)."""
    if digits not in _WIKI:
        if "raw" not in _WIKI:
            from datasets import load_dataset
            _WIKI["raw"] = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]
        clean = lambda t: t.strip().replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")  # noqa: E731
        paras = [clean(t) for t in _WIKI["raw"]
                 if len(t) > 300 and not t.lstrip().startswith("=") and (digits or not re.search(r"\d", t))]
        _WIKI[digits] = {"train": paras[:int(0.7 * len(paras))], "test": paras[int(0.7 * len(paras)):]}
    return _WIKI[digits]


@register_task("needles")
class NeedlesTask(Task):
    def make_doc(self, split, seed):
        tok, CFG = self.tok, self.cfg
        r, P = random.Random(seed), wikitext(False)[split]
        i, text = r.randrange(len(P)), ""
        while len(text) < 8 * CFG["doc_tokens"]:
            text += P[i % len(P)] + " "
            i += 1
        sents = re.split(r"(?<=[.!?]) ", tok.decode(tok(text, add_special_tokens=False).input_ids[:CFG["doc_tokens"]]))
        facts, types = [], TYPES[split]
        for k, n in enumerate(r.sample(NAMES, CFG["questions_per_doc"])):
            T = TEMPLATES[types[k % len(types)]]
            v = T["val"](r)
            facts.append(dict(type=types[k % len(types)], value=v, fact=T["fact"].format(n=n, v=v),
                              q=T["q"].format(n=n), a=T["a"].format(n=n)))
        r.shuffle(facts)
        slots = sorted(r.choices(range(1, len(sents)), k=len(facts)))
        for f, s in zip(facts, slots):
            f["depth"] = s / len(sents)
        for f, s in sorted(zip(facts, slots), key=lambda x: -x[1]):
            sents.insert(s, f["fact"])
        return " ".join(sents), facts


@register_task("hard_needles")
class HardNeedlesTask(Task):
    def make_doc(self, split, seed):
        """Like needles, with n_facts facts in ~doc_tokens tokens; returns only the asked facts."""
        tok, CFG, H = self.tok, self.cfg, self.tcfg
        r, P = random.Random(seed), wikitext(H["digits"])[split]
        facts, types = [], TYPES[split]
        for k, n in enumerate(r.sample(NAMES, H["n_facts"])):
            T = TEMPLATES[types[k % len(types)]]
            v = T["val"](r)
            facts.append(dict(type=types[k % len(types)], value=v, fact=T["fact"].format(n=n, v=v),
                              q=T["q"].format(n=n), a=T["a"].format(n=n)))
        fact_tokens = sum(len(tok(" " + f["fact"], add_special_tokens=False).input_ids) for f in facts)
        i, text = r.randrange(len(P)), ""
        while len(text) < 8 * CFG["doc_tokens"]:
            text += P[i % len(P)] + " "
            i += 1
        keep = max(256, CFG["doc_tokens"] - fact_tokens)
        sents = re.split(r"(?<=[.!?]) ", tok.decode(tok(text, add_special_tokens=False).input_ids[:keep]))
        r.shuffle(facts)
        slots = sorted(r.choices(range(1, len(sents)), k=len(facts)))
        for f, s in zip(facts, slots):
            f["depth"] = s / len(sents)
        for f, s in sorted(zip(facts, slots), key=lambda x: -x[1]):
            sents.insert(s, f["fact"])
        asked = sorted(r.sample(range(len(facts)), min(H["asked"], len(facts))))
        return " ".join(sents), [facts[j] for j in asked]
