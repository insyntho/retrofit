# Retrofit

**Mechanistic ODE structure discovery from sparse, noisy time-series data.**

Retrofit reads the qualitative geometry of 10–30 sparse measurements—without trusting raw neural-network softmax scores as truth—to propose candidate dynamical equations, verify them with SciPy `Radau` integration, report parameter identifiability, and output runnable **Antimony** models.

## Layout

- `lib/` — Core string geometry, compositional Runes, ODE objects, verification, I/O, and plotting (`lib.curve`, `lib.runes`, `lib.objects`, `lib.verify`, `lib.io`, `lib.viz`)
- `src/model/` — 12-channel string/ride `ObjectMoE` ranker
- `src/gen/` — Synthetic curve and feature-box generator (`src.gen`)
- `eval/` — Pin-convergence & real-data (`Theoph`, `Indometh`) benchmarks, Modal runners, and diagnostics
- `test/` — Unit and end-to-end test suite

## Pipeline (Pins → String → Runes → Parameters)

1. **Zero-Preserving Contract (`lib.io`):** Normalizes time to `[0, 1]` and scales concentration by `max(y)` so `0` stays true zero (`NaN` cells allowed for sparse input species like initial `Glucose`).
2. **Build the String & Ride (`lib.curve`):** the canonical workbench - pins -> straight-line polyline -> drop nodes the measured noise cannot resolve (tolerance bisected, never tuned) -> cubic B-spline corner rounding -> analytic Rollercoaster + 2-axis Butterworth Gondola -> pull the string taut (variable stroke width / orthogonal TLS ruler strip).
3. **Stage 1 — Fit Shape on the String (`lib.runes`, optional `src.model`):** Views the continuous string across the 5 Savant coordinate charts (`plain`, `log-x`, `log-y`, `log-log`, `logit`) and fits compositional `Rune(y, x, m, osc)` / `RuneCombo` shapes directly on the string (global + per Ruler window) to propose ODE structures even from 6 sparse pins.
4. **Stage 2 — Fit Parameters Later (`lib.objects`, `lib.verify`):** Initializes `theta0` from the string's landmarks (inflections, peaks, slopes, log-rates), optimizes parameters against the string shape anchored by the observed pins, verifies with SciPy `Radau` integration, outputs runnable **Antimony** models, and recommends the next pin `t*`.

## Quickstart

### Local (`uv`)

```bash
uv sync
uv run pytest -v
uv run python eval/eval_demo.py --samples-per-object 200 --random-cases 4
```
