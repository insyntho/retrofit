# Retrofit

**Mechanistic ODE structure discovery from sparse, noisy time-series data.**

Retrofit reads the qualitative geometry of 10–30 sparse measurements—without trusting raw neural-network softmax scores as truth—to propose candidate dynamical equations, verify them with SciPy `Radau` integration, report parameter identifiability, and output runnable **Antimony** models.

## Pipeline

1. **Zero-Preserving Contract (`retrofit.io`):** Normalizes time to `[0, 1]` and scales concentration by `max(y)` so `0` stays true zero (`NaN` cells allowed for sparse input species like initial `Glucose`).
2. **3-State Kalman RTS Trajectory (`retrofit.trajectory`):** Forward–backward Rauch–Tung–Striebel smoother estimating `[u, u', u'']`, measurement noise via profile REML (or replicates), and uncertainty bands in unmeasured gaps—plus a direct `log(u)` curvature pass.
3. **Line-Follower Scanner (`retrofit.scanner`):** Bidirectional T-head lookahead + Gustafsson PI breadcrumb car producing non-overlapping `Alpha` episodes, `Theta` transition/periodic envelopes, and tight `Beta` bend boxes.
4. **Agnostic Per-Object MoE (`retrofit.ml`):** Regime-routed (`flat_ramp`, `monotonic_bend`, `composite_pulse`, `multi_wave`) Mixture-of-Experts with one dedicated expert per registered `Object`, trained symmetrically across any list of `Objects`.
5. **SciPy `Radau` Verification (`retrofit.verify`):** Bounded log-space `least_squares` + full `Radau` integration, finite-sample `AICc` Akaike weights, log-Jacobian SVD sloppiness diagnostics, OOD rejection (`none_found`), and active next-sample `t*`.

## Quickstart

### Local (`uv`)

```bash
uv sync
uv run pytest -v
uv run python scripts/eval_demo.py --samples-per-object 200 --random-cases 4
```

### Google Colab

Open [`notebooks/retrofit_colab.ipynb`](notebooks/retrofit_colab.ipynb) directly in Google Colab to generate symmetric datasets in parallel (`n_jobs=-1`), train `ObjectMoE` on GPU, inspect the confusion matrix, and visually verify `Alpha / Theta / Beta` marks against ground-truth reality on curated and random graphs.
