"""Multi-hop document packing: deterministic, no question reused, every supporting paragraph present, near
doc_tokens."""
import pytest

from lkv.config import load_config
from lkv.runtime import Runtime
from lkv.tasks import make_task
from lkv.tasks.multihop import _fmt

N_DOCS = 12


@pytest.fixture(scope="module")
def mh():
    c = load_config("multihop")
    rt = Runtime(c, load_model=False)
    return c, rt, {n: make_task(n, rt, c) for n in ("hotpotqa", "musique")}


@pytest.mark.parametrize("name", ["hotpotqa", "musique"])
def test_packing(mh, name):
    cfg, rt, tasks = mh
    t = tasks[name]
    P = t.pool("test")
    assert P, "empty pool"
    if name == "hotpotqa":
        assert not any(ex["answer"].lower() in {"yes", "no"} for ex in P)
    seen_q, lens = set(), []
    for i in range(N_DOCS):
        seed = t.seed_base + i
        body, facts = t.make_doc("test", seed)
        assert (body, facts) == t.make_doc("test", seed), "not deterministic"
        assert 1 <= len(facts) <= cfg["questions_per_doc"]
        qids = [f["qid"] for f in facts]
        assert not (set(qids) & seen_q), "question reused across documents"
        seen_q |= set(qids)
        paras = body.split("\n\n")
        assert len(paras) == len(set(paras)), "duplicate paragraph"
        by_id = {ex["qid"]: ex for ex in P}
        gold_tok = 0
        for f in facts:
            ex = by_id[f["qid"]]
            for p in ex["gold"]:
                assert _fmt(p) in paras, f"supporting paragraph missing for {f['qid']}"
            assert f["q"].startswith(ex["question"]) and f["value"] == ex["answer"]
            assert 0 < f["depth"] <= 1
        gold_tok = sum(t.ntok(p) for p in {p for f in facts for p in by_id[f["qid"]]["gold"]})
        assert gold_tok <= cfg["tasks"][name]["gold_frac_max"] * cfg["doc_tokens"]
        lens.append(len(rt.prefix_ids(body)))
    assert min(lens) >= 0.9 * cfg["doc_tokens"], lens
    assert max(lens) <= cfg["doc_tokens"] + 1200, lens
    assert sorted(f["depth"] for f in facts) == [f["depth"] for f in facts]


def test_musique_hops_and_dedup(mh):
    _, _, tasks = mh
    P = tasks["musique"].pool("test")
    assert {ex["type"] for ex in P} <= {"2hop", "3hop", "4hop"}
    for ex in P[:500]:
        assert len(ex["gold"]) == len(set(ex["gold"]))
        assert not set(ex["gold"]) & set(ex["distractors"])
        assert len(ex["gold"]) >= 2
