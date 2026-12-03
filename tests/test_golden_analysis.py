"""The ported analysis (v4 cells 14-16) reproduces v4's summary files byte for byte from its tier-1 rows."""
import gzip
import hashlib

import pytest

from conftest import REPO, V4

GOLDEN = REPO / "tests" / "golden"
FILES = ["summary_curves.csv", "summary_ablations.csv", "summary_auc.csv", "summary_allocation_variability.csv"]


@pytest.mark.results
def test_summaries_identical(tmp_path):
    from lkv.analysis.export import analyze
    analyze([V4], tmp_path, tiers=[1], log=lambda *a: None)
    for f in FILES:
        assert (tmp_path / f).read_text() == (GOLDEN / f).read_text(), f
    md5 = lambda p: hashlib.md5(gzip.open(p).read()).hexdigest()  # noqa: E731
    assert md5(tmp_path / "all_results.csv.gz") == md5(V4 / "all_results.csv.gz")


@pytest.mark.results
def test_refuses_to_write_into_readonly_run():
    from lkv.analysis.export import export
    from lkv.analysis.stats import Results
    from lkv.io import ReadOnlyRun
    R = Results.load([V4], tiers=[1], datasets=["needles"])
    with pytest.raises(ReadOnlyRun):
        export(R, V4, summaries={})
