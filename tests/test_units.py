"""Fast CPU checks of the pure functions (budgets, quantization, grading, config, run-folder guards)."""
import pytest
import torch

from lkv.allocation import LEVEL_BITS, cost, fit_alloc, global_levels, hard_plan, plan, pool, pyramid_alloc
from lkv.config import all_budgets, config_hash, load_config, tier_budgets
from lkv.grading import grader, is_correct, is_correct_word
from lkv.io import ReadOnlyRun, RunDir, save_atomic
from lkv.quant import GROUP, RECIPES, fake_quant, ratio

S = 4
NL, KVH, N = 3, 2, 600


def test_ratio_and_levels():
    assert ratio(16) == 1.0                                   # fp16: no scales/zeros
    assert ratio(4) == pytest.approx((0.5 + 0.125) / 2)
    assert LEVEL_BITS[0] == 0 and cost("cpu")[0] == 0


def test_fake_quant_shape_and_error():
    x = torch.randn(1, 2, 64, 128)
    for bits in (2, 4, 8):
        for dim in (2, 3):                                     # keys per channel (2), values per token (3)
            y = fake_quant(x, bits, dim)
            assert y.shape == x.shape and y.dtype == x.dtype
    assert fake_quant(x, 16, 2) is x
    e4, e2 = (fake_quant(x, 4, 3) - x).abs().mean(), (fake_quant(x, 2, 3) - x).abs().mean()
    assert e4 < e2
    assert GROUP == 32


@pytest.mark.parametrize("budget", [0.02, 0.05, 0.10, 0.15, 0.3125])
def test_plans_land_on_budget(budget):
    for name, bits in RECIPES.items():
        steps = plan(budget, [(bits, 1.0)], N, S)
        assert steps, name
    u = torch.randn(NL, KVH, N, 4)
    _, mem = hard_plan(u, budget, S)
    assert abs(mem - budget) < 0.005 or mem < budget
    _, mem = hard_plan(u, budget, S, equal_layers=True)
    assert abs(mem - budget) < 0.005 or mem < budget
    sc = torch.randn(NL, KVH, N)
    for bits in (16, 4):
        _, mem = global_levels(sc, budget, bits, S)
        assert abs(mem - budget) < 0.005
    shape = torch.rand(NL, KVH) + 0.1
    alloc = fit_alloc(shape, budget, N, 16, S)
    assert alloc.shape == (NL, KVH)
    pa = pyramid_alloc(budget, N, 16, NL, KVH, 0.8, S, "cpu")
    assert pa.shape == (NL, KVH)


def test_pool_preserves_shape():
    s = torch.randn(NL, KVH, N)
    assert pool(s, 7).shape == s.shape


def test_lenient_grading_v4_cases():
    assert is_correct("Richard Ladner", "Ladner") and is_correct("the Normans.", "Normans")
    assert not is_correct("Paris", "Ladner")
    assert not is_correct("", "Ladner")


def test_word_grading():
    assert not is_correct_word("business", "us")
    assert is_correct_word("the US", "us")
    assert is_correct_word(" New York City.", "Big Apple", aliases=["New York City"])
    assert is_correct_word("Barack Obama", "Obama")
    assert not is_correct_word("Obamacare", "Obama")
    g = grader("word")
    assert g(" Paris", dict(value="Paris", aliases=[]))
    assert grader("lenient")(" the Normans", dict(value="Normans"))


def test_config_tiers_and_hash():
    c = load_config("v4_repro_fresh")
    assert tier_budgets(c, 1) == [0.05, 0.10, 0.15]
    assert len(all_budgets(c)) == 10
    assert c["legacy_cuda_rng"] is True and c["ask_batch_size"] == 8
    assert set(c["tasks"]) >= {"squad", "needles", "hard_needles"}
    c2 = load_config("v4_repro_fresh", ["n_test_docs=3"])
    assert config_hash(c) != config_hash(c2)
    sm = load_config("v4_repro_fresh", smoke=True)
    assert sm["run_name"].endswith("_smoke") and tier_budgets(sm, 1) == [0.05, 0.10]


def test_full_roster_has_48_variants():
    from lkv.pipeline.status import roster_keys
    keys = roster_keys(load_config("multihop"))
    assert len(keys) == 48 and len(set(keys)) == 48
    assert ("learned", "head-chosen", "mixed") in keys or any(k[1] == "head-chosen" for k in keys)


def test_readonly_guard(tmp_path):
    run = RunDir(tmp_path / "runs" / "ref")
    run.make()
    save_atomic({"a": 1}, run.root / "x.pt")
    (run.root / "READONLY").touch()
    with pytest.raises(ReadOnlyRun):
        save_atomic({"a": 2}, run.root / "x.pt")
    with pytest.raises(ReadOnlyRun):
        save_atomic({"a": 2}, run.scores / "y.pt")
