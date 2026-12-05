import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from agreement import bonferroni_wilson_bound, stratified_agresti_coull, wilson  # noqa: E402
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


def flag(x):
    return x["f"]


def test_wilson_known_values():
    # 5/10 at z=1.96: textbook Wilson interval (0.2366, 0.7634)
    lo, hi = wilson(5, 10, 1.96)
    assert (lo, hi) == (pytest.approx(0.23659, abs=1e-4), pytest.approx(0.76341, abs=1e-4))
    # 0/n: lower 0, upper z^2/(n + z^2); n=10, z=1.96 -> 3.8416/13.8416 = 0.27754
    lo, hi = wilson(0, 10, 1.96)
    assert lo == 0.0 and hi == pytest.approx(0.27754, abs=1e-4)
    # n/n mirrors 0/n
    lo, hi = wilson(10, 10, 1.96)
    assert hi == 1.0 and lo == pytest.approx(1 - 0.27754, abs=1e-4)


def test_bonferroni_wilson_hand_computed():
    # One random stratum (H=1 -> z = 1.95996) and one census stratum.
    # A: N=100, n=4, k=1. Wilson(1, 4): p=.25, z^2/n=.9604, centre=(.25+.4802)/1.9604=.37247,
    #    half = 1.96*sqrt(.046875 + .060025)/1.9604 = .32689 -> [.04558, .69936]
    # B (census): N=3, n=3, k=1 -> exactly 1
    # estimate = 100*.25 + 1 = 26; interval = [100*.04558 + 1, 100*.69936 + 1] = [5.56, 70.94]
    strata = {"A": _stratum(100, [1, 0, 0, 0]), "B": _stratum(3, [1, 0, 0])}
    est, lo, hi = bonferroni_wilson_bound(strata, flag)
    assert est == pytest.approx(26.0)
    assert lo == pytest.approx(5.56, abs=0.01)
    assert hi == pytest.approx(70.94, abs=0.01)


def test_zero_disagreements_still_give_an_upper_bound():
    # The old normal-approximation interval gave [0, 0] here. Wilson at H=1:
    # upper = N * z^2/(n + z^2) = 277 * 3.8415/(28 + 3.8415) = 33.42
    est, lo, hi = bonferroni_wilson_bound({"A": _stratum(277, [0] * 28)}, flag)
    assert est == 0.0 and lo == 0.0
    assert hi == pytest.approx(33.42, abs=0.01)
    assert hi > 0


def test_bonferroni_widens_with_more_strata():
    one = bonferroni_wilson_bound({"A": _stratum(277, [0] * 28)}, flag)[2]
    seven = bonferroni_wilson_bound({c: _stratum(277, [0] * 28) for c in "ABCDEFG"}, flag)[2] / 7
    # H=7: z = 2.6901 -> 277 * 7.2366/(28 + 7.2366) = 56.89 per stratum, wider than 33.42
    assert seven == pytest.approx(56.89, abs=0.05)
    assert seven > one


def test_census_only_is_exact():
    est, lo, hi = bonferroni_wilson_bound({"B": _stratum(3, [1, 1, 0])}, flag)
    assert est == lo == hi == 2.0


# ---- primary interval: stratified Agresti-Coull with finite-population correction

def test_agresti_coull_hand_computed():
    # A: N=100, n=4, k=1 -> p~ = 3/8 = .375, var = .375*.625/8 = .0292969,
    #    fpc = (100-4)/(100-1) = .969697 -> var = .0284091; N^2 var = 284.091
    # B (census): N=3, n=3, k=1 -> exactly 1, no variance
    # centre = 100*.375 + 1 = 38.5; sd = sqrt(284.091) = 16.8550
    # half = 1.959964 * 16.8550 = 33.0352 -> [5.4648, 71.5352]; point estimate 26
    strata = {"A": _stratum(100, [1, 0, 0, 0]), "B": _stratum(3, [1, 0, 0])}
    est, lo, hi = stratified_agresti_coull(strata, flag)
    assert est == pytest.approx(26.0)
    assert lo == pytest.approx(5.4648, abs=1e-3)
    assert hi == pytest.approx(71.5352, abs=1e-3)


def test_agresti_coull_zero_disagreements():
    # N=277, n=28, k=0 -> p~ = 2/32 = .0625, var = .0625*.9375/32 = .00183105,
    # fpc = 249/276 = .902174 -> .00165193; N^2 var = 76729 * .00165193 = 126.751
    # centre = 277*.0625 = 17.3125; half = 1.959964 * 11.2584 = 22.0661
    # -> lower 17.3125 - 22.0661 < 0, clipped to 0; upper 39.3786
    est, lo, hi = stratified_agresti_coull({"A": _stratum(277, [0] * 28)}, flag)
    assert est == 0.0 and lo == 0.0
    assert hi == pytest.approx(39.3786, abs=1e-3)


def test_agresti_coull_fpc_shrinks_with_sampling_fraction():
    # Same k/n, bigger sampling fraction -> smaller variance -> narrower interval.
    small = stratified_agresti_coull({"A": _stratum(1000, [1, 0] * 5)}, flag)
    large = stratified_agresti_coull({"A": _stratum(12, [1, 0] * 5)}, flag)
    assert (large[2] - large[1]) / 12 < (small[2] - small[1]) / 1000


def test_agresti_coull_census_only_is_exact_and_clipped_to_pool():
    assert stratified_agresti_coull({"B": _stratum(3, [1, 1, 0])}, flag) == (2.0, 2.0, 2.0)
    # all-disagree random stratum: upper bound cannot exceed the pool size
    est, lo, hi = stratified_agresti_coull({"A": _stratum(10, [1] * 9)}, flag)
    assert est == pytest.approx(10.0) and hi <= 10.0


def test_primary_is_narrower_than_conservative_bound():
    strata = {c: _stratum(277, [1] + [0] * 27) for c in "ABCDEFG"}
    _, lo, hi = stratified_agresti_coull(strata, flag)
    _, clo, chi = bonferroni_wilson_bound(strata, flag)
    assert clo <= lo and hi <= chi
