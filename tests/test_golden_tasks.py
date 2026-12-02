"""The ported tasks rebuild every v4 test document exactly: same token count N and the same kept questions (token
ids), for all 120 documents of squad, needles and hard_needles (Instruct chat template)."""
import pytest
import torch

from conftest import V4

from lkv.tasks import make_task


@pytest.mark.data
@pytest.mark.parametrize("ds", ["squad", "needles", "hard_needles"])
def test_documents_match_v4(cfg, rt, ds):
    task = make_task(ds, rt, cfg)
    seeds = [task.seed_base + i for i in range(40)]
    bad = []
    for seed in seeds:
        rec = torch.load(V4 / "scores" / f"{ds}_{seed}.pt", map_location="cpu", weights_only=False)
        body, facts = task.make_doc("test", seed)
        if len(rt.prefix_ids(body)) != rec["N"]:
            bad.append((seed, "N"))
            continue
        if [f["value"] for f in facts] != [g["gold"] for g in rec["graded"]]:
            bad.append((seed, "gold answers"))
            continue
        want = [rt.question_ids(f) for f, g in zip(facts, rec["graded"]) if g["ok"]]
        if want != [list(c) for c, _ in rec["qs"]]:
            bad.append((seed, "kept question ids"))
    assert not bad, bad
