from fbk.backtest import rolling_backtest
from fbk.datagen import PanelSpec, generate_panel
from fbk.features import PanelStore
from fbk.models import MovingAverage, SeasonalNaive


def test_backtest_produces_segment_results():
    store = PanelStore(generate_panel(PanelSpec(n_skus=10, n_days=200)))
    report = rolling_backtest(
        store, [SeasonalNaive(), MovingAverage()],
        first_origin=150, last_origin=185, step_days=28, horizon=14,
    )
    assert report.origins == [150, 178]
    models = {s.model for s in report.segments}
    assert models == {"seasonal-naive", "moving-average-28"}
    all_rows = [s for s in report.segments if s.segment == "all"]
    assert all(0 <= s.wape < 2 for s in all_rows)


def test_backtest_rejects_bad_origins():
    import pytest

    store = PanelStore(generate_panel(PanelSpec(n_skus=3, n_days=100)))
    with pytest.raises(ValueError):
        rolling_backtest(store, [SeasonalNaive()], first_origin=90, last_origin=80)


def test_cli_end_to_end(tmp_path):
    from fbk.cli import main

    out = tmp_path / "report.json"
    assert main(["--skus", "8", "--days", "220", "--step", "28", "-o", str(out)]) == 0
    import json

    data = json.loads(out.read_text())
    assert data["segments"]
    lgbm_all = [s for s in data["segments"]
                if s["model"] == "lightgbm" and s["segment"] == "all"]
    assert lgbm_all and 0 <= lgbm_all[0]["wape"] < 2
