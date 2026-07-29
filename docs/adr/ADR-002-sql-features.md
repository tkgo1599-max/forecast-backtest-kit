# ADR-002: Feature engineering in SQL window functions, not pandas

## Context

Lag and rolling features need a leakage boundary that reviewers can
verify. The team convention this repo imitates is pandas pipelines,
where the boundary lives in method-chain details (shift before rolling,
closed='left', groupby ordering) that reviewers routinely misread.

## Options considered

1. pandas with careful shift/rolling discipline.
2. Hand-rolled Python loops over per-SKU arrays.
3. SQLite with the feature queries in a versioned .sql file.

## Decision

SQL in SQLite (option 3), the boring choice. The entire leakage
boundary is expressed as arithmetic on day indexes in two queries
(anchor day = target - h; every window ends at the anchor), reviewable
by anyone who reads SQL, and testable by the corruption probe. SQLite
adds zero infrastructure, and the same queries port to the warehouse
dialect where a production version of this would actually run, which
is not true of pandas chains. Option 2 was the fallback if window
functions proved too slow; measured wall times kept it unnecessary.

## Consequences

- Correlated subqueries for rolling means are O(window) per row;
  acceptable at benchmark scale (measured), and the first thing to
  rewrite as a window frame if panels grow 10x.
- Features are limited to what SQL expresses comfortably; encoder-style
  features (target encoding, embeddings) would move to Python and need
  their own leakage tests.
