"""The leakage regression test: the reason this kit exists.

Corrupt every demand value at or after the origin. If the feature
pipeline is leak-free, every prediction for the horizon must be
identical, because no post-origin information may reach the model.
The original per-target-day lag features failed this: 193 of 210
predictions changed. The origin-anchored SQL features must pass.
"""

from fbk.datagen import PanelSpec, generate_panel
from fbk.features import PanelStore
from fbk.models import LightGBMForecaster, MovingAverage, SeasonalNaive

ORIGIN = 350
HORIZON = 14


def _stores():
    panel = generate_panel(PanelSpec(n_skus=12, n_days=380))
    corrupted = [dict(r) for r in panel]
    for r in corrupted:
        if r["day"] >= ORIGIN:
            r["demand"] = 9999
    return PanelStore(panel), PanelStore(corrupted)


def test_no_prediction_changes_when_future_is_corrupted():
    clean, corrupted = _stores()
    train = clean.train_features(before_day=ORIGIN)
    test_clean = clean.test_features(asof=ORIGIN - 1, horizon=HORIZON)
    test_corr = corrupted.test_features(asof=ORIGIN - 1, horizon=HORIZON)

    for model in (SeasonalNaive(), MovingAverage(), LightGBMForecaster(n_estimators=60)):
        model.fit(train)
        p_clean = model.predict(test_clean)
        p_corr = model.predict(test_corr)
        changed = sum(1 for a, b in zip(p_clean, p_corr, strict=True) if abs(a - b) > 1e-9)
        assert changed == 0, f"{model.name}: {changed} predictions leaked future data"


def test_train_features_never_cross_origin():
    clean, _ = _stores()
    train = clean.train_features(before_day=ORIGIN)
    assert train
    assert all(r["day"] < ORIGIN for r in train)
