-- Origin-anchored feature queries.
--
-- The leakage rule: a forecast for target day T made with information
-- through day A (the "as-of" day) may only use demand at days <= A.
-- Both queries below anchor every lag and rolling window at the as-of
-- day, never at the target day. h = T - A is a model feature, so one
-- model serves the whole horizon (direct multi-horizon forecasting).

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

-- name: features_train_h
-- Features for every target day, as-of (day - :h). Filter day < origin
-- in the caller to form a training set for a given origin.
SELECT
    p.sku, p.day, p.dow, p.promo, p.tier, p.demand,
    :h AS h,
    l1.demand  AS lag_1,
    l7.demand  AS lag_7,
    l14.demand AS lag_14,
    l28.demand AS lag_28,
    sn.demand  AS snaive,
    (SELECT AVG(q.demand) FROM panel q
     WHERE q.sku = p.sku AND q.day BETWEEN p.day - :h - 6 AND p.day - :h)  AS roll_7,
    (SELECT AVG(q.demand) FROM panel q
     WHERE q.sku = p.sku AND q.day BETWEEN p.day - :h - 27 AND p.day - :h) AS roll_28,
    (SELECT COUNT(*) FROM panel q
     WHERE q.sku = p.sku AND q.day <= p.day - :h) AS history_days
FROM panel p
LEFT JOIN panel l1  ON l1.sku = p.sku AND l1.day = p.day - :h
LEFT JOIN panel l7  ON l7.sku = p.sku AND l7.day = p.day - :h - 6
LEFT JOIN panel l14 ON l14.sku = p.sku AND l14.day = p.day - :h - 13
LEFT JOIN panel l28 ON l28.sku = p.sku AND l28.day = p.day - :h - 27
LEFT JOIN panel sn  ON sn.sku = p.sku AND sn.day = p.day - 7 * ((:h + 6) / 7)
WHERE p.day - :h >= 0
ORDER BY p.sku, p.day;

-- name: features_test_asof
-- Features for target days in (:asof, :asof + :horizon], all anchored
-- at :asof. h varies per row.
SELECT
    p.sku, p.day, p.dow, p.promo, p.tier, p.demand,
    (p.day - :asof) AS h,
    l1.demand  AS lag_1,
    l7.demand  AS lag_7,
    l14.demand AS lag_14,
    l28.demand AS lag_28,
    sn.demand  AS snaive,
    (SELECT AVG(q.demand) FROM panel q
     WHERE q.sku = p.sku AND q.day BETWEEN :asof - 6 AND :asof)  AS roll_7,
    (SELECT AVG(q.demand) FROM panel q
     WHERE q.sku = p.sku AND q.day BETWEEN :asof - 27 AND :asof) AS roll_28,
    (SELECT COUNT(*) FROM panel q
     WHERE q.sku = p.sku AND q.day <= :asof) AS history_days
FROM panel p
LEFT JOIN panel l1  ON l1.sku = p.sku AND l1.day = :asof
LEFT JOIN panel l7  ON l7.sku = p.sku AND l7.day = :asof - 6
LEFT JOIN panel l14 ON l14.sku = p.sku AND l14.day = :asof - 13
LEFT JOIN panel l28 ON l28.sku = p.sku AND l28.day = :asof - 27
LEFT JOIN panel sn  ON sn.sku = p.sku AND sn.day = p.day - 7 * (((p.day - :asof) + 6) / 7)
WHERE p.day > :asof AND p.day <= :asof + :horizon
ORDER BY p.sku, p.day;
