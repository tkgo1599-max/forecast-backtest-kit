"""Benchmark: backtest wall time as the panel scales.

Measures the full pipeline (SQL feature building at 4 training horizons
per origin, 3 models, 6 origins, horizon 14) at three panel sizes.
Usage: python benchmark/bench.py
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

from fbk.backtest import rolling_backtest
from fbk.datagen import PanelSpec, generate_panel
from fbk.features import PanelStore
from fbk.models import LightGBMForecaster, MovingAverage, SeasonalNaive


def bench(n_skus: int, n_days: int = 400) -> dict:
    panel = generate_panel(PanelSpec(n_skus=n_skus, n_days=n_days))
    store = PanelStore(panel)
    t0 = time.perf_counter()
    report = rolling_backtest(
        store,
        [SeasonalNaive(), MovingAverage(), LightGBMForecaster()],
        first_origin=n_days - 6 * 28,
        last_origin=n_days - 14,
        step_days=28,
        horizon=14,
    )
    wall = time.perf_counter() - t0
    lgbm = next(s for s in report.segments if s.model == "lightgbm" and s.segment == "all")
    naive = next(s for s in report.segments if s.model == "seasonal-naive" and s.segment == "all")
    return {
        "skus": n_skus,
        "panel_rows": len(panel),
        "origins": len(report.origins),
        "wall_s": round(wall, 2),
        "lgbm_wape": lgbm.wape,
        "naive_wape": naive.wape,
        "relative_improvement_pct": round(100 * (1 - lgbm.wape / naive.wape), 1),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skus", type=int, default=None,
                        help="run a single panel size and merge into results")
    args = parser.parse_args()

    out = Path(__file__).parent / "results" / "results.json"
    existing = {}
    if out.exists():
        for row in json.loads(out.read_text()).get("rows", []):
            existing[row["skus"]] = row

    sizes = [args.skus] if args.skus else [20, 40, 80]
    for k in sizes:
        existing[k] = bench(k)
        print(f"done: {k} skus")
    rows = [existing[k] for k in sorted(existing)]
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "conditions": "full backtest: sql features x4 horizons, 3 models, 6 origins, h=14",
        "rows": rows,
    }
    out = Path(__file__).parent / "results" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print("| skus | panel rows | wall (s) | lgbm WAPE | naive WAPE | improvement |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['skus']} | {r['panel_rows']:,} | {r['wall_s']} | {r['lgbm_wape']} "
              f"| {r['naive_wape']} | {r['relative_improvement_pct']}% |")
    print(f"\nresults written to {out}")


if __name__ == "__main__":
    main()
