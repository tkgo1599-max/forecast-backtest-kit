"""Forecast error metrics.

WAPE is the headline metric: sum of absolute errors over sum of actuals,
well-defined with zero-demand days and volume-weighted, which is what
inventory planning actually cares about. MAPE is reported only over
days with nonzero actuals, with the exclusion count shown, because
naive MAPE on intermittent demand divides by zero or explodes.
"""

from __future__ import annotations


def wape(actuals: list[float], forecasts: list[float]) -> float:
    if len(actuals) != len(forecasts):
        raise ValueError("length mismatch")
    denom = sum(abs(a) for a in actuals)
    if denom == 0:
        raise ValueError("wape undefined: all actuals are zero")
    return sum(abs(a - f) for a, f in zip(actuals, forecasts, strict=True)) / denom


def mape_nonzero(actuals: list[float], forecasts: list[float]) -> tuple[float, int]:
    """MAPE over nonzero actuals; returns (mape, n_excluded)."""
    if len(actuals) != len(forecasts):
        raise ValueError("length mismatch")
    pairs = [(a, f) for a, f in zip(actuals, forecasts, strict=True) if a != 0]
    excluded = len(actuals) - len(pairs)
    if not pairs:
        raise ValueError("mape undefined: no nonzero actuals")
    return sum(abs(a - f) / abs(a) for a, f in pairs) / len(pairs), excluded


def bias(actuals: list[float], forecasts: list[float]) -> float:
    """Mean signed error over mean actual: positive means over-forecasting."""
    denom = sum(actuals)
    if denom == 0:
        raise ValueError("bias undefined: all actuals are zero")
    return sum(f - a for a, f in zip(actuals, forecasts, strict=True)) / denom
