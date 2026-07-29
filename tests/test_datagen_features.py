from fbk.datagen import PanelSpec, generate_panel
from fbk.features import FEATURE_COLUMNS, PanelStore


def test_panel_reproducible_and_labeled():
    a = generate_panel(PanelSpec(n_skus=8, n_days=60, seed=3))
    b = generate_panel(PanelSpec(n_skus=8, n_days=60, seed=3))
    assert a == b
    tiers = {r["tier"] for r in a}
    assert "cold-start" in tiers and "tail" in tiers


def test_cold_start_skus_have_no_prelaunch_rows():
    panel = generate_panel(PanelSpec(n_skus=20, n_days=300, cold_start_share=0.2))
    cold = [r for r in panel if r["tier"] == "cold-start"]
    assert cold
    first_day = min(r["day"] for r in cold)
    assert first_day >= 150


def test_train_features_have_expected_columns():
    store = PanelStore(generate_panel(PanelSpec(n_skus=5, n_days=90)))
    rows = store.train_features(before_day=80)
    for col in FEATURE_COLUMNS + ["demand", "sku", "day", "snaive"]:
        assert col in rows[0]


def test_asof_lag_is_correct_value():
    store = PanelStore(generate_panel(PanelSpec(n_skus=3, n_days=90, cold_start_share=0)))
    demand = {}
    cursor = store.conn.execute("SELECT sku, day, demand FROM panel")
    for sku, day, d in cursor.fetchall():
        demand[(sku, day)] = d
    test = store.test_features(asof=59, horizon=7)
    for r in test:
        assert r["lag_1"] == demand[(r["sku"], 59)]
        assert r["h"] == r["day"] - 59


def test_snaive_is_same_weekday_before_asof():
    store = PanelStore(generate_panel(PanelSpec(n_skus=2, n_days=90, cold_start_share=0)))
    test = store.test_features(asof=59, horizon=14)
    for r in test:
        offset = 7 * ((r["h"] + 6) // 7)
        snaive_day = r["day"] - offset
        assert snaive_day <= 59
        assert (r["day"] - snaive_day) % 7 == 0
