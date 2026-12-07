# Retrofit

**Mechanistic ODE structure discovery from sparse, noisy time-series data.**

Retrofit reads the qualitative geometry of 10–30 sparse measurements—without trusting raw neural-network softmax scores as truth—to propose candidate dynamical equations, verify them with SciPy `Radau` integration, report parameter identifiability, and output runnable **Antimony** models.

## Layout

- `lib/` — Core geometry, ODE objects, verification, I/O, and plotting (`lib.curve`, `lib.objects`, `lib.verify`, `lib.io`, `lib.viz`)
- `src/model/` — 12-channel Curve `ObjectMoE` with calibrated abstention (`underdetermined`) head
- `src/gen/` — Synthetic curve generator and rival-fit ground-truth labeler (`src.gen`, `src.gen.labeler`)
- `eval/` — Evaluation suites, Modal runners, and diagnostic scripts
- `test/` — Unit and end-to-end test suite

## Pipeline

1. **Zero-Preserving Contract (`lib.io`):** Normalizes time to `[0, 1]` and scales concentration by `max(y)` so `0` stays true zero (`NaN` cells allowed for sparse input species like initial `Glucose`).
2. **Adaptive Cubic B-Spline & Tracer (`lib.curve`):** Talbot-banked cubic B-spline + analytic Rollercoaster + 2-axis Butterworth Gondola + orthogonal Total-Least-Squares Ruler strip.
3. **Verdict-Trained ObjectMoE (`src.model`):** 12-channel Curve encoder + per-Object experts + calibrated identifiability head (`type` vs `underdetermined` contender shortlist).
4. **SciPy `Radau` Verification (`lib.verify`):** Bounded log-space `least_squares` + full `Radau` integration, finite-sample `AICc` Akaike weights, log-Jacobian SVD sloppiness diagnostics, OOD rejection (`none_found`), and active next-sample `t*` (multi-model divergence with largest-jump fallback).

## Quickstart

### Local (`uv`)

```bash
uv sync
uv run pytest -v
uv run python eval/eval_demo.py --samples-per-object 200 --random-cases 4
```
