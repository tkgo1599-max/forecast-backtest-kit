"""Synthetic demand panel with realistic structure.

SKUs come in volume tiers (head/torso/tail), carry weekly seasonality,
a mild trend, promo spikes, and integer noise. A configurable share of
SKUs are cold starts that launch partway through the history. The
generator is seeded and documented: this is a synthetic panel for
exercising the backtest protocol, not a claim about any real business.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class PanelSpec:
    n_skus: int = 60
    n_days: int = 540
    cold_start_share: float = 0.15
    promo_prob: float = 0.03
    seed: int = 17


def generate_panel(spec: PanelSpec) -> list[dict]:
    """Return rows: sku, day (0-based), dow, promo, tier, demand."""
    rng = random.Random(spec.seed)
    rows: list[dict] = []
    n_cold = int(spec.n_skus * spec.cold_start_share)
    for s in range(spec.n_skus):
        tier = "head" if s % 10 == 0 else ("torso" if s % 3 == 0 else "tail")
        base = {"head": 120.0, "torso": 25.0, "tail": 4.0}[tier]
        base *= rng.uniform(0.7, 1.4)
        launch_day = 0
        if s < n_cold:
            hi = max(spec.n_days // 2, spec.n_days - 90)
            launch_day = rng.randint(spec.n_days // 2, hi)
        trend = rng.uniform(-0.0003, 0.0008)
        weekly = [1.0, 0.95, 0.9, 0.95, 1.1, 1.35, 1.25]
        for d in range(spec.n_days):
            if d < launch_day:
                continue
            dow = d % 7
            promo = 1 if rng.random() < spec.promo_prob else 0
            mu = base * weekly[dow] * (1 + trend * (d - launch_day))
            if promo:
                mu *= rng.uniform(1.8, 2.6)
            lam = max(0.05, mu)
            demand = _poissonish(rng, lam)
            rows.append(
                {"sku": f"sku-{s:03d}", "day": d, "dow": dow, "promo": promo,
                 "tier": "cold-start" if launch_day > 0 else tier, "demand": demand}
            )
    return rows


def _poissonish(rng: random.Random, lam: float) -> int:
    """Poisson for small lambda, normal approximation above."""
    if lam < 30:
        threshold = math.exp(-lam)
        k, p = 0, 1.0
        while True:
            p *= rng.random()
            if p <= threshold:
                return k
            k += 1
    return max(0, int(rng.gauss(lam, math.sqrt(lam)) + 0.5))
