import pytest

from src.metrics import (binary_kappa, cohen_kappa, confusion_matrix, raw_agreement,
                         weighted_kappa)


def test_cohen_kappa_binary_hand_computed():
    # a = 1,1,0,0  b = 1,0,0,0 : p_o = 3/4
    # p(a=1) = 1/2, p(b=1) = 1/4 -> p_e = 1/2*1/4 + 1/2*3/4 = 1/2
    # kappa = (3/4 - 1/2) / (1 - 1/2) = 1/2
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0], (0, 1)) == pytest.approx(0.5)


def test_binary_kappa_thresholds():
    a, b = [2, 1, 0, 0], [2, 0, 0, 0]
    assert binary_kappa(a, b, 1) == pytest.approx(0.5)      # same as test above
    assert binary_kappa(a, b, 2) == pytest.approx(1.0)      # only the 2s: identical


def test_quadratic_weighted_kappa_hand_computed():
    # a = 0,1,2  b = 0,2,2 ; weights (i-j)^2/4
    # observed disagreement = w(1,2)/3 = 0.25/3
    # expected = sum w_ij * p_a(i) * p_b(j), p_a = 1/3 each, p_b = (1/3, 0, 2/3)
    #          = [ (0 + .25 + 1) * 1/3 + (1 + .25 + 0) * 2/3 ] * 1/3 = 3.75/9
    # kappa = 1 - (0.25/3) / (3.75/9) = 1 - 0.2 = 0.8
    assert weighted_kappa([0, 1, 2], [0, 2, 2]) == pytest.approx(0.8)


def test_weighted_penalises_far_disagreements_more():
    near = weighted_kappa([0, 1, 2, 2], [0, 1, 2, 1])
    far = weighted_kappa([0, 1, 2, 2], [0, 1, 2, 0])
    assert near > far


def test_perfect_and_undefined():
    assert weighted_kappa([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
    assert cohen_kappa([0, 0], [0, 0], (0, 1)) is None   # no variation: undefined


def test_raw_agreement_and_confusion():
    assert raw_agreement([0, 1, 2, 2], [0, 1, 1, 2]) == pytest.approx(0.75)
    assert confusion_matrix([0, 1, 2, 2], [0, 1, 1, 2]) == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]
    with pytest.raises(ValueError):
        raw_agreement([0], [0, 1])
