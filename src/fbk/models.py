"""Forecasters: two honest baselines and a LightGBM model.

Every forecaster sees only feature rows whose lags stop before the
forecast day; the SQL feature builder enforces that boundary.
"""

from __future__ import annotations

import numpy as np

from fbk.features import FEATURE_COLUMNS


class SeasonalNaive:
    """Forecast = last known same-weekday demand (snaive column, as-of anchored)."""

    name = "seasonal-naive"

    def fit(self, rows: list[dict]) -> None:
        pass

    def predict(self, rows: list[dict]) -> list[float]:
        out = []
        for r in rows:
            if r["snaive"] is not None:
                out.append(float(r["snaive"]))
            elif r["lag_1"] is not None:
                out.append(float(r["lag_1"]))
            else:
                out.append(0.0)
        return out


class MovingAverage:
    """Forecast = trailing 28-day mean (excludes current day by construction)."""

    name = "moving-average-28"

    def fit(self, rows: list[dict]) -> None:
        pass

    def predict(self, rows: list[dict]) -> list[float]:
        out = []
        for r in rows:
            if r["roll_28"] is not None:
                out.append(float(r["roll_28"]))
            elif r["roll_7"] is not None:
                out.append(float(r["roll_7"]))
            else:
                out.append(0.0)
        return out


class LightGBMForecaster:
    name = "lightgbm"

    def __init__(self, **params) -> None:
        self.params = {
            "objective": "poisson",
            "n_estimators": 300,
            "learning_rate": 0.06,
            "num_leaves": 31,
            "min_child_samples": 30,
            "verbosity": -1,
            "seed": 7,
        }
        self.params.update(params)
        self._model = None

    @staticmethod
    def _matrix(rows: list[dict]) -> np.ndarray:
        data = [[(-1.0 if r[c] is None else float(r[c])) for c in FEATURE_COLUMNS] for r in rows]
        return np.asarray(data, dtype=np.float64)

    def fit(self, rows: list[dict]) -> None:
        import lightgbm as lgb

        x = self._matrix(rows)
        y = np.asarray([float(r["demand"]) for r in rows])
        self._model = lgb.LGBMRegressor(**self.params)
        self._model.fit(x, y)

    def predict(self, rows: list[dict]) -> list[float]:
        if self._model is None:
            raise RuntimeError("fit before predict")
        preds = self._model.predict(self._matrix(rows))
        return [max(0.0, float(p)) for p in preds]
