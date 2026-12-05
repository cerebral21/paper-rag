import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from agreement import stratified_total  # noqa: E402
from draw_sample import largest_remainder  # noqa: E402


def test_largest_remainder_sums_and_is_proportional():
    # 55 over 277/126/141 (pool 544): quotas 28.006, 12.739, 14.256 -> 28, 13, 14
    got = largest_remainder(55, {"a": 277, "p": 126, "n": 141})
    assert got == {"a": 28, "p": 13, "n": 14}
    assert sum(got.values()) == 55


def test_largest_remainder_tie_broken_by_name():
    # quotas 1.5 and 1.5 for total 3 -> one extra seat, to the alphabetically first
    assert largest_remainder(3, {"b": 1, "a": 1}) == {"a": 2, "b": 1}


def _stratum(pool_size, flags):
    return {"pool_size": pool_size, "pairs": [{"f": f} for f in flags]}


def test_stratified_total_hand_computed():
    # stratum A: N=100, n=4, 1 flagged -> p=.25, estimate 25,
    #   var = 100^2 * (1 - 4/100) * .25*.75 / 3 = 600
    # stratum B (census): N=3, n=3, 1 flagged -> estimate 1, var 0
    strata = {"A": _stratum(100, [1, 0, 0, 0]), "B": _stratum(3, [1, 0, 0])}
    est, lo, hi = stratified_total(strata, lambda x: x["f"])
    assert est == pytest.approx(26.0)
    half = 1.96 * 600 ** 0.5
    assert lo == max(0.0, 26 - half) == 0.0          # 26 - 48.0 < 0: clipped
    assert hi == pytest.approx(26 + half)


def test_stratified_total_lower_bound_clipped_at_zero():
    est, lo, hi = stratified_total({"A": _stratum(1000, [1, 0])}, lambda x: x["f"])
    assert est == pytest.approx(500) and lo == 0.0
