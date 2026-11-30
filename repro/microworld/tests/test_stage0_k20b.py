import pytest

from src.eval import k20b


@pytest.mark.parametrize("task,expected", [("zen", True), ("excl", False), ("ref", True)])
def test_k20b_position_level_leak_is_detected_only_for_exclusion(task, expected):
    r = k20b.run(task, n_fit_groups=600, n_eval=1500)
    assert r["ok"] is expected
    if not expected:
        assert r["classifier_acc"] > r["listed_reader_acc"] + r["tolerance"]
