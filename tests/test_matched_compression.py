from fractions import Fraction as F

from results.round5_matched_protocol.run_matched_comparison import (
    compress_distribution, matched_layers, tail,
)
from src.stochastic_tree import distribution_step, distribution_moments


def test_compression_retains_absent_and_present_separable_pairs():
    distribution = {None: F(1,3), F(0): F(2,3)}
    assert compress_distribution(distribution) == distribution
    assert tail(distribution, F(0)) == F(2,3)
    assert compress_distribution({None: F(1)}) == {None: F(1)}


def test_equal_moments_do_not_order_quality_tails():
    original = {F(1,5): F(1,2), F(4,5): F(1,2)}
    full = distribution_step((original,)*2, F(1))
    collapsed = distribution_step((compress_distribution(original),)*2, F(1))
    assert distribution_moments(full) == distribution_moments(collapsed) == (F(5,8), F(1,2))
    assert tail(full, F(1,2)) == F(99,200) < tail(collapsed, F(1,2)) == F(5,8)
    assert tail(full, F(17,20)) == F(99,200) > tail(collapsed, F(17,20)) == 0
    assert tail(collapsed, F(4,5)) == F(5,8)
    assert tail(collapsed, F(4,5)+F(1,10000)) == 0


def test_recursive_compression_differs_only_after_records_become_nontrivial():
    cases = list(matched_layers(3, F(3,5), 3))
    for case in cases:
        full, before, after = (case[key] for key in (
            "full_history", "compressed_children", "presence_only"))
        assert distribution_moments(full) == distribution_moments(before) == distribution_moments(after)
        if case["depth"] <= 2:
            assert full == before
    last = next(case for case in cases if case["geometry"] == "cavity" and case["depth"] == 3)
    assert last["full_history"] != last["compressed_children"]
    thresholds = set(last["full_history"]) | set(last["compressed_children"])
    assert any(tail(last["full_history"], h) != tail(last["compressed_children"], h)
               for h in thresholds if h is not None)
