"""Multi-hop QA documents: many questions packed into ~doc_tokens of Wikipedia paragraphs, compressed before any
question is seen (same setting as SQuAD), but each answer needs 2-4 paragraphs.

Building documents (ParagraphPoolTask):
  * One seeded permutation of the filtered question pool is packed into documents in order, so no question is asked in
    two documents (keeps the document-level bootstrap honest). Document i is seed_base + i.
  * A document takes questions (with ALL their supporting paragraphs) while supporting-paragraph tokens stay within
    gold_frac_max * doc_tokens and there are at most questions_per_doc. A question that doesn't fit is deferred to the
    next document.
  * The rest, up to doc_tokens (like SQuAD, the last paragraph may overshoot), is filled with the questions' own
    distractor paragraphs, then paragraphs are shuffled so the hops are not adjacent.
  * Paragraphs are "Title: text" and deduplicated by (title, text): MuSiQue reuses titles for different paragraphs.

Adapters: HotpotQA (distractor setting; yes/no answers dropped by default) and MuSiQue-Ans (answerable only; answer
aliases used in grading). Fact type: bridge/comparison (HotpotQA) or 2hop/3hop/4hop (MuSiQue).
"""
from __future__ import annotations

import random

from .base import Task, register_task

SUFFIX = " Answer with a short phrase copied from the document."


class ParagraphPoolTask(Task):
    SPLITS = {"train": "train_split", "test": "test_split"}

    def __init__(self, rt, cfg, tcfg):
        super().__init__(rt, cfg, tcfg)
        self._pools, self._packs, self._ntok = {}, {}, {}

    # ---- adapters implement these ----
    def load_examples(self, hf_split):
        """-> list of dict(qid, question, answer, aliases, type, gold=[(title, text)], distractors=[(title, text)])"""
        raise NotImplementedError

    # ---- shared machinery ----
    def keep(self, ex):
        return 0 < len(ex["answer"].split()) <= int(self.tcfg.get("max_answer_words", 5))

    def pool(self, split):
        if split not in self._pools:
            hf_split = self.tcfg[self.SPLITS[split]]
            self._pools[split] = [ex for ex in self.load_examples(hf_split) if self.keep(ex)]
        return self._pools[split]

    def ntok(self, para):
        if para not in self._ntok:
            self._ntok[para] = len(self.tok(_fmt(para), add_special_tokens=False).input_ids)
        return self._ntok[para]

    def _pack_until(self, split, i):
        """Question indices (into pool) of documents 0..i of this split, computed once and cached."""
        P = self.pool(split)
        st = self._packs.setdefault(split, dict(docs=[], order=None, cursor=0, deferred=[]))
        if st["order"] is None:
            st["order"] = random.Random(int(self.tcfg.get("perm_seed", 0))).sample(range(len(P)), len(P))
        budget = float(self.tcfg.get("gold_frac_max", 0.6)) * self.cfg["doc_tokens"]
        max_q, patience = int(self.cfg["questions_per_doc"]), 8
        while len(st["docs"]) <= i:
            cand = st["deferred"] + st["order"][st["cursor"]:]
            if not cand:
                raise IndexError(f"{self.name}: question pool exhausted after {len(st['docs'])} documents")
            chosen, gold, gold_tokens, deferred, misses, used = [], set(), 0, [], 0, 0
            for q in cand:
                used += 1
                need = [p for p in P[q]["gold"] if p not in gold]
                t = sum(self.ntok(p) for p in need)
                if sum(self.ntok(p) for p in P[q]["gold"]) > budget:
                    continue                                   # can never fit: dropped
                if gold_tokens + t <= budget:
                    chosen.append(q)
                    gold.update(need)
                    gold_tokens += t
                    misses = 0
                    if len(chosen) == max_q:
                        break
                else:
                    deferred.append(q)
                    misses += 1
                    if misses >= patience:
                        break
            n_def = len(st["deferred"])
            if used <= n_def:                                  # stopped inside the deferred list
                rest_def = [q for q in st["deferred"][used:]]
                st["deferred"] = deferred + rest_def
            else:
                st["cursor"] += used - n_def
                st["deferred"] = deferred
            st["docs"].append(chosen)
        return st["docs"]

    def make_doc(self, split, seed):
        P, tok, CFG = self.pool(split), self.tok, self.cfg
        i = seed - self.seed_base if split == "test" else seed
        qidx = self._pack_until(split, i)[i]
        r = random.Random(seed)
        paras, seen = [], set()
        for q in qidx:
            for p in P[q]["gold"]:
                if p not in seen:
                    seen.add(p)
                    paras.append(p)
        n = sum(self.ntok(p) + 2 for p in paras)              # +2 ~ the "\n\n" separator
        fill = []
        for q in qidx:
            fill += [p for p in P[q]["distractors"] if p not in seen]
        r.shuffle(fill)
        extra = None
        while n < CFG["doc_tokens"]:
            if not fill:                                      # borrow distractors from random other questions
                extra = extra or r.sample(range(len(P)), min(len(P), 200))
                if not extra:
                    break
                fill = [p for p in P[extra.pop()]["distractors"] if p not in seen]
                continue
            p = fill.pop()
            if p in seen:
                continue
            seen.add(p)
            paras.append(p)
            n += self.ntok(p) + 2
        r.shuffle(paras)
        pos = {p: k for k, p in enumerate(paras)}
        facts = []
        for q in qidx:
            ex = P[q]
            last = max(pos[p] for p in ex["gold"])
            facts.append(dict(type=ex["type"], value=ex["answer"], aliases=list(ex.get("aliases", [])), a="Answer:",
                              depth=last / len(paras), q=ex["question"] + SUFFIX, qid=ex["qid"],
                              hops=len(ex["gold"])))
        facts.sort(key=lambda f: f["depth"])
        return "\n\n".join(_fmt(p) for p in paras), facts

    def packing_stats(self, split="test", n_docs=10):
        docs = self._pack_until(split, n_docs - 1)[:n_docs]
        P = self.pool(split)
        gold = [sum(self.ntok(p) for q in d for p in P[q]["gold"]) for d in docs]
        return dict(questions_per_doc=[len(d) for d in docs], gold_tokens=gold, pool_size=len(P))


def _fmt(para):
    title, text = para
    return f"{title}: {text}"


@register_task("hotpotqa")
class HotpotQATask(ParagraphPoolTask):
    def keep(self, ex):
        if self.tcfg.get("exclude_yesno", True) and ex["answer"].strip().lower() in {"yes", "no"}:
            return False
        return super().keep(ex)

    def load_examples(self, hf_split):
        from datasets import load_dataset
        ds = load_dataset(self.tcfg.get("hf_id", "hotpotqa/hotpot_qa"), self.tcfg.get("hf_config", "distractor"),
                          split=hf_split)
        out = []
        for ex in ds:
            ctx = {t: "".join(s).strip() for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])}
            sup = list(dict.fromkeys(ex["supporting_facts"]["title"]))
            if not sup or any(t not in ctx for t in sup):
                continue
            gold = [(t, ctx[t]) for t in sup]
            dis = [(t, x) for t, x in ctx.items() if t not in sup]
            out.append(dict(qid=ex["id"], question=ex["question"].strip(), answer=ex["answer"].strip(), aliases=[],
                            type=ex["type"], gold=gold, distractors=dis))
        return out


@register_task("musique")
class MuSiQueTask(ParagraphPoolTask):
    def keep(self, ex):
        return ex.get("answerable", True) and super().keep(ex)

    def load_examples(self, hf_split):
        from datasets import load_dataset
        ds = load_dataset(self.tcfg.get("hf_id", "bdsaglam/musique"), self.tcfg.get("hf_config", "answerable"),
                          split=hf_split)
        out = []
        for ex in ds:
            paras = [(p["title"].strip(), p["paragraph_text"].strip()) for p in ex["paragraphs"]]
            sup = [p["is_supporting"] for p in ex["paragraphs"]]
            gold = list(dict.fromkeys(p for p, s in zip(paras, sup) if s))
            dis = list(dict.fromkeys(p for p, s in zip(paras, sup) if not s and p not in gold))
            if not gold:
                continue
            out.append(dict(qid=ex["id"], question=ex["question"].strip(), answer=ex["answer"].strip(),
                            aliases=[a.strip() for a in (ex.get("answer_aliases") or [])],
                            type=ex["id"].split("__")[0][:4], gold=gold, distractors=dis,
                            answerable=ex.get("answerable", True)))
        return out
