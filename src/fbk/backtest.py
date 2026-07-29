"""Rolling-origin backtesting.

For each origin day O (stepped by `step_days`), models train on all
feature rows with day < O and forecast the horizon [O, O + horizon).
Errors aggregate per model and per SKU tier. The protocol never lets a
model see any row at or after its origin, and features themselves only
look backward (see sql/features.sql), so there are two independent
walls against leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fbk.logutil import get_logger
from fbk.metrics import bias, mape_nonzero, wape

log = get_logger("fbk.backtest")


@dataclass
class SegmentResult:
    model: str
    segment: str
    n_forecasts: int
    wape: float
    mape_nonzero_pct: float
    mape_excluded_days: int
    bias: float


@dataclass
class BacktestReport:
    origins: list[int] = field(default_factory=list)
    segments: list[SegmentResult] = field(default_factory=list)


def rolling_backtest(
    features: list[dict],
    models: list,
    first_origin: int,
    last_origin: int,
    step_days: int = 28,
    horizon: int = 14,
) -> BacktestReport:
    if first_origin >= last_origin:
        raise ValueError("first_origin must be < last_origin")
    report = BacktestReport()
    collected: dict[tuple[str, str], tuple[list[float], list[float]]] = {}

    origin = first_origin
    while origin <= last_origin:
        train = [r for r in features if r["day"] < origin]
        test = [r for r in features if origin <= r["day"] < origin + horizon]
        if not train or not test:
            origin += step_days
            continue
        report.origins.append(origin)
        for model in models:
            model.fit(train)
            preds = model.predict(test)
            for row, pred in zip(test, preds, strict=True):
                for segment in ("all", row["tier"]):
                    key = (model.name, segment)
                    actuals, forecasts = collected.setdefault(key, ([], []))
                    actuals.append(float(row["demand"]))
                    forecasts.append(pred)
        origin += step_days

    for (model_name, segment), (actuals, forecasts) in sorted(collected.items()):
        m, excluded = mape_nonzero(actuals, forecasts)
        report.segments.append(
            SegmentResult(
                model=model_name,
                segment=segment,
                n_forecasts=len(actuals),
                wape=round(wape(actuals, forecasts), 4),
                mape_nonzero_pct=round(100 * m, 2),
                mape_excluded_days=excluded,
                bias=round(bias(actuals, forecasts), 4),
            )
        )
    log.info(
        "backtest complete",
        extra={"ctx_origins": len(report.origins), "ctx_segments": len(report.segments)},
    )
    return report
