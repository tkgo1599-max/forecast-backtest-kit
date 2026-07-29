"""fbk CLI: generate the panel, run the rolling backtest, print the leaderboard."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from fbk import __version__
from fbk.backtest import rolling_backtest
from fbk.datagen import PanelSpec, generate_panel
from fbk.features import build_features
from fbk.models import LightGBMForecaster, MovingAverage, SeasonalNaive


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fbk", description=__doc__)
    parser.add_argument("--version", action="version", version=f"fbk {__version__}")
    parser.add_argument("--skus", type=int, default=60)
    parser.add_argument("--days", type=int, default=540)
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--step", type=int, default=28)
    parser.add_argument("-o", "--output", default="results/backtest.json")
    args = parser.parse_args(argv)

    panel = generate_panel(PanelSpec(n_skus=args.skus, n_days=args.days))
    features = build_features(panel)
    first_origin = args.days - 6 * args.step
    report = rolling_backtest(
        features,
        models=[SeasonalNaive(), MovingAverage(), LightGBMForecaster()],
        first_origin=first_origin,
        last_origin=args.days - args.horizon,
        step_days=args.step,
        horizon=args.horizon,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"origins": report.origins, "segments": [asdict(s) for s in report.segments]},
        indent=2) + "\n")

    print("| model | segment | n | WAPE | MAPE(nonzero) | excluded | bias |")
    print("|---|---|---|---|---|---|---|")
    for s in sorted(report.segments, key=lambda s: (s.segment, s.wape)):
        print(f"| {s.model} | {s.segment} | {s.n_forecasts} | {s.wape:.3f} "
              f"| {s.mape_nonzero_pct:.1f}% | {s.mape_excluded_days} | {s.bias:+.3f} |")
    print(f"\nfull report written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
