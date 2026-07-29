# ADR-001: Direct multi-horizon forecasting with h as a feature, not recursive

## Context

A 14-day horizon must be forecast from data through the origin. The
first implementation computed lag features per target day, which
silently fed actuals from inside the forecast window to the model (the
leakage war story in the README). The fix required choosing a
multi-step strategy.

## Options considered

1. Recursive: forecast day 1, feed the prediction back as a lag for
   day 2, and so on.
2. One model per horizon step (14 models).
3. Direct multi-horizon: one model, features anchored at the as-of day,
   with h (steps ahead) as an input feature, trained on a mix of h
   values.

## Decision

Direct multi-horizon (option 3). Recursive forecasting compounds
errors (each step's mistake becomes the next step's feature) and makes
the leakage test awkward, since predictions legitimately depend on
other predictions. Fourteen separate models multiply training cost and
operational surface for no measured benefit at this scale. The direct
approach keeps one model, makes the leakage boundary a property of the
feature query alone (auditable in sql/features.sql), and lets the model
learn horizon-dependent uncertainty through the h feature. Training
mixes h in {1, 4, 8, 14} so the model sees the staleness patterns it
will face.

## Consequences

- Features are staler for large h (lag_1 is h days old at prediction
  time); this is reality, not an artifact, and it is exactly what the
  first implementation was hiding.
- The training set is 4x the panel (one copy per h in the mix); wall
  time scales accordingly and is measured in the benchmark.
