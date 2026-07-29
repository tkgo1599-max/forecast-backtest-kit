-- Lag and rolling features built in SQL window functions over the panel.
-- Every feature is anchored strictly before the target day: LAG(...) looks
-- backward only, and rolling means exclude the current row, which is the
-- leakage boundary the backtest depends on.

-- name: create_panel
CREATE TABLE IF NOT EXISTS panel (
    sku    TEXT NOT NULL,
    day    INTEGER NOT NULL,
    dow    INTEGER NOT NULL,
    promo  INTEGER NOT NULL,
    tier   TEXT NOT NULL,
    demand INTEGER NOT NULL,
    PRIMARY KEY (sku, day)
);

-- name: insert_row
INSERT OR REPLACE INTO panel (sku, day, dow, promo, tier, demand)
VALUES (?, ?, ?, ?, ?, ?);

-- name: features
SELECT
    sku, day, dow, promo, tier, demand,
    LAG(demand, 1)  OVER w AS lag_1,
    LAG(demand, 7)  OVER w AS lag_7,
    LAG(demand, 14) OVER w AS lag_14,
    LAG(demand, 28) OVER w AS lag_28,
    AVG(demand) OVER (PARTITION BY sku ORDER BY day
                      ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)  AS roll_7,
    AVG(demand) OVER (PARTITION BY sku ORDER BY day
                      ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING) AS roll_28,
    COUNT(*) OVER (PARTITION BY sku ORDER BY day
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS history_days
FROM panel
WINDOW w AS (PARTITION BY sku ORDER BY day)
ORDER BY sku, day;
