import pytest

from fbk.metrics import bias, mape_nonzero, wape


def test_wape_known_value():
    assert wape([10, 20], [12, 16]) == pytest.approx((2 + 4) / 30)


def test_wape_zero_actuals_rejected():
    with pytest.raises(ValueError):
        wape([0, 0], [1, 1])


def test_wape_handles_zero_days():
    assert wape([0, 10], [0, 10]) == 0.0


def test_mape_excludes_zero_days():
    m, excluded = mape_nonzero([0, 10, 20], [5, 12, 18])
    assert excluded == 1
    assert m == pytest.approx((0.2 + 0.1) / 2)


def test_mape_all_zero_rejected():
    with pytest.raises(ValueError):
        mape_nonzero([0], [1])


def test_bias_sign():
    assert bias([10, 10], [12, 12]) > 0
    assert bias([10, 10], [8, 8]) < 0


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        wape([1], [1, 2])
