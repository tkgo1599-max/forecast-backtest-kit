"""Feature building: the panel goes into SQLite, features come out of SQL.

The SQL in sql/features.sql is the single source of truth for the
leakage boundary: every lag and rolling window ends at the row before
the target day.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

_SQL_PATH = Path(__file__).resolve().parents[2] / "sql" / "features.sql"
_NAME_RE = re.compile(r"^--\s*name:\s*(\w+)\s*$", re.MULTILINE)

FEATURE_COLUMNS = ["dow", "promo", "lag_1", "lag_7", "lag_14", "lag_28",
                   "roll_7", "roll_28", "history_days"]


def load_queries() -> dict[str, str]:
    parts = _NAME_RE.split(_SQL_PATH.read_text(encoding="utf-8"))
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def build_features(rows: list[dict]) -> list[dict]:
    """Return one dict per (sku, day) with features and target."""
    queries = load_queries()
    conn = sqlite3.connect(":memory:")
    conn.execute(queries["create_panel"])
    conn.executemany(
        queries["insert_row"],
        [(r["sku"], r["day"], r["dow"], r["promo"], r["tier"], r["demand"]) for r in rows],
    )
    cursor = conn.execute(queries["features"])
    columns = [c[0] for c in cursor.description]
    out = [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
    conn.close()
    return out
