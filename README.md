# Retrofit · `hadron`

**Strictly-ML 2D Vector Causal FK/IK Organism & Zero-Curve-Fitting NEAT Neuroevolution.**

`hadron` lives on its own dedicated branch (leaving `helium` and `neon` untouched). There is **zero Bezier endpoint teleportation**, **zero whole-curve `y_true` fitting**, **zero pixel grids**, and **zero ODE template memorization**.

---

## Core Physics (`hadron/spine.py`)

In canonical positive-quadrant dimensionless space $(x, y) \in [0, 1]^2$ (`hadron/gauge.py`):

1. **Strict Dot-by-Dot Causality:** Starting at $P_0$, the organism at joint $P_k$ sees **only** its already-grown body $[P_0, P_k]$ behind it and the **single next dot** $P_{k+1}$ via the 1D reference vector $\vec{T}_k = P_{k+1} - P_k$ (unit direction $\hat{T}_k$, length $L_k$). Dots $P_{k+2} \dots P_{N-1}$ do not exist until $P_{k+1}$ is reached alive.
2. **Real 2D Vector Open-Space Steering (FK):** The growing tip moves forward in continuous arc-length micro-steps $\Delta s$ with a real unit velocity vector $\hat{\mathbf{v}} = (v_x, v_y)$ ($v_x \ge 0.015 > 0$, strict forward time) and turning inertia (curvature $\kappa$). At every step, its NEAT Steering Brain senses pure 2D vector projections ($\hat{\mathbf{v}}\cdot\hat{\mathbf{r}}$, $\hat{\mathbf{v}}\times\hat{\mathbf{r}}$, $\hat{\mathbf{v}}\cdot\hat{T}_k$, $\hat{\mathbf{v}}\times\hat{T}_k$, lateral offset off $\vec{T}_k$, progress along $\vec{T}_k$, height $y$, vertical velocity $v_y$, past chord bend $\hat{T}_{k-1}\times\hat{T}_k$) and outputs finite steering-wheel jerk $u = d\kappa/ds$. Roundness emerges physically from inertia.
3. **Real Misses & Floor Deaths:** If the growing head slams into $y < 0$, flies off into space, or crosses $x = \tau_{k+1}$ outside the checkpoint gate around $P_{k+1}$, **it dies right there** and never unlocks $P_{k+2}$.
4. **Pinned-Joint Backward Tail-Bending IK:** Each time $P_{k+1}$ unlocks at joint $P_k$, the NEAT Neck/IK Brain rotates its launch vector $\hat{\mathbf{v}}_k$ toward $\hat{T}_k$ (or triggers a discrete $C^0$ hinge break). Any smooth neck twist propagates a damped elastic bending wave **backward down all already-grown trails** $j = k-1 \to \dots \to 0$, flexing earlier paths while keeping every reached joint $P_0 \dots P_k$ pinned in place.

---

## Pure Dot-by-Dot Survival NEAT (`hadron/neat.py`, `hadron/evolve.py`)

- Every organism starts in **Generation 0 with 0 hidden neurons** across two co-evolving NEAT DAG circuits:
  - **2D Vector Steering Brain** (`12 vector sensors -> 1 jerk u`)
  - **Neck & Tail IK Reflex** (`10 vector sensors -> 4 actions`)
- **Zero `y_true` Curve Fitting:** Fitness is strictly dot-by-dot survival (checkpoints reached alive + bullseye gate precision + smooth low-jerk/zero-fishtail steering + full-track completion without crashing into $y < 0$).
- The 6-test Gauntlet (`exp(-3t)`, zero-cliff, hidden PK peak `03_biexp_pk`, noisy line, masked `04_decay_wave`, `Remifentanil` $C^0$ switch) is evaluated strictly **zero-shot** after evolution.
- Live unsupervised slime-mold pruning fuses surviving NEAT species into the continuous Analog Object $f^*(\tau)$ + non-Gaussian Valley of Uncertainty.

---

## Quickstart

```bash
uv sync
uv run ruff check hadron test
uv run pytest -v

# Run CPU dot-by-dot survival NEAT evolution + zero-shot Gauntlet + Evolution Studio HTML
uv run python -m hadron.cli --pop 160 --gens 150 --tracks 24 --workers 4 --out-dir artifacts/hadron_v2

# Optional: export 2x3 dark-mode timelapse GIF
uv run python -m hadron.render_video artifacts/hadron_v2/evolution_replay.json --out artifacts/hadron_v2/evolution.gif
```
