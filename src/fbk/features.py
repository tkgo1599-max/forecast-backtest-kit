"""Origin-anchored feature building on SQLite.

sql/features.sql is the single source of truth for the leakage boundary:
every lag, rolling window, and the seasonal-naive column are anchored at
the as-of day, never the target day. See the leakage regression test:
corrupting all post-origin demand must not change a single prediction.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

_SQL_PATH = Path(__file__).resolve().parents[2] / "sql" / "features.sql"
_NAME_RE = re.compile(r"^--\s*name:\s*(\w+)\s*$", re.MULTILINE)

FEATURE_COLUMNS = ["dow", "promo", "h", "lag_1", "lag_7", "lag_14", "lag_28",
                   "roll_7", "roll_28", "history_days"]

TRAIN_HORIZON_MIX = (1, 4, 8, 14)


def load_queries() -> dict[str, str]:
    parts = _NAME_RE.split(_SQL_PATH.read_text(encoding="utf-8"))
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


class PanelStore:
    def __init__(self, rows: list[dict]) -> None:
        self.queries = load_queries()
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(self.queries["create_panel"])
        self.conn.executemany(
            self.queries["insert_row"],
            [(r["sku"], r["day"], r["dow"], r["promo"], r["tier"], r["demand"]) for r in rows],
        )
        self.conn.commit()

    def _run(self, sql: str, params: dict) -> list[dict]:
        cursor = self.conn.execute(sql, params)
        columns = [c[0] for c in cursor.description]
        return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]

    def train_features(self, before_day: int) -> list[dict]:
        """Training rows (target day < before_day) with a mix of horizons."""
        out: list[dict] = []
        for h in TRAIN_HORIZON_MIX:
            rows = self._run(self.queries["features_train_h"], {"h": h})
            out.extend(r for r in rows if r["day"] < before_day)
        return out

    def test_features(self, asof: int, horizon: int) -> list[dict]:
        """Forecast rows for days (asof, asof+horizon], anchored at asof."""
        return self._run(self.queries["features_test_asof"], {"asof": asof, "horizon": horizon})

    def close(self) -> None:
        self.conn.close()
