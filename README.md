# Retrofit · `hadron`

**Strictly-ML Evolutionary Causal FK/IK Analog Object & Valley of Uncertainty.**

`hadron` lives on its own dedicated branch (leaving `helium` and `neon` untouched) and explores the core Retrofit hypothesis: can a tiny, genuinely growing neuroevolutionary organism — with **zero pixel grids**, **zero Transformers**, and **zero ODE template memorization** — construct a continuous, positive ($y \ge 0$), strict-forward-time Analog Object and non-Gaussian Valley of Uncertainty by *literally growing dot-by-dot through dimensionless space*?

---

## Core Architecture

### 1. Real Joints, Fake Elastic Bones (`hadron/spine.py`)
- Input observations $(t_i, y_i) \in \mathbb{R}_{\ge 0}^2$ are projected into Retrofit's exact dilation-invariant canonical gauge slice $(\tau_i, \tilde{y}_i) \in [0, 1]^2$ (`hadron/gauge.py`).
- **Real Joints:** Observed dots $P_0, \dots, P_{N-1}$ act as articulated joints (pinned on clean data, with an optional causal elastic socket to damp high-frequency measurement jitter).
- **Fake Elastic Bones:** Each span between joint $j$ and $j+1$ is an infinite-resolution cubic Bézier elastic curve parameterized by joint tangent angles $(\theta_j^{\text{out}}, \theta_{j+1}^{\text{in}})$ and handle tautness $\alpha_j$, with horizontal handle projections capped at $0.48\,\Delta\tau_j$ — mathematically guaranteeing strict forward time ($x'(u) > 0$) even on steep 70× PK absorption cliffs (`Theoph`).
- **Strict Causality (FK/IK):** The organism grows strictly **one dot at a time** ($k = 1 \to 2 \to \dots \to N - 2$). At step $k$, it sees **only** the newly revealed next dot $P_{k+1}$ and its own already-grown body $0 \dots k$:
  - **FK Head Reflex:** bends joint $k$ from its inherited inertia toward $P_{k+1}$, predicts arrival curvature at $P_{k+1}$, and decides whether to fire a discrete **$C^0$ Hinge Gate** (for sharp regime switches like `Remifentanil` or hard $y=0$ floor landings).
  - **IK Tail Ripple:** turning the head launches an elastic torque wave **backward down the already-grown tail** ($k-1 \to k-2 \to \dots \to 0$), flexing earlier bones smoothly — and stopping dead at any $C^0$ hinge or floor danger zone.

### 2. True NEAT Structural Growth + Hybrid Slime-Mold Ecosystem (`hadron/neat.py`, `hadron/evolve.py`)
- Every organism starts in **Generation 0 with 0 hidden neurons** across two co-evolving NEAT DAG circuits:
  - **Head Steering Cortex** (`12 causal inputs -> 5 actions`)
  - **Tail IK Reflex** (`8 local tail inputs -> 3 actions`)
- Across generations, authentic NEAT mutations (`add_node` splits, `add_connection`, weight/bias mutations, homologous crossover, speciation with explicit fitness sharing) literally grow hidden neurons and behavioral species on a **procedural geometric survival arena** (`hadron/arena.py` — 8 diverse regimes with masked invisible checkpoints, zero ODE catalog memorization).
- At inference time, the surviving multi-species ecosystem grows simultaneously across the input dots, prunes crashing/ringing shoots via unsupervised geometric slime-mold weights, and fuses survivors into the **Analog Object** $f^*(\tau)$ + **non-Gaussian Valley of Uncertainty** `[lower, upper]`.

### 3. Hadron Evolution Studio (`hadron/visualize.py`, `hadron/render_video.py`)
Generates a single self-contained HTML5 Canvas app with three interactive views:
1. **Evolution Timelapse (`Gen 0 -> Gen N`):** Watch the population swarm race/grow simultaneously, crash red into $y < 0$, sprout hidden NEAT neurons live, and compare honestly against Cubic Spline, PCHIP, and Helium Tension Spline.
2. **Causal FK/IK Growth Replay:** Slow-motion dot-by-dot playback with an unseen-future veil, Bezier handles, glowing backward IK tail ripples, and $C^0$ hinge snaps.
3. **Live Dot Sandbox:** Exact JavaScript port of the evolved NEAT ecosystem — click to place your own dots and watch the organism grow and flex its tail in real time.

---

## Quickstart

```bash
uv sync
uv run ruff check hadron test
uv run pytest -v

# Run CPU NEAT evolution, 6-test Gauntlet benchmark, and generate Evolution Studio HTML
uv run python -m hadron.cli --pop 140 --gens 120 --tracks 24 --workers 4 --out-dir artifacts/hadron_cpu

# Optional: export a 2x3 dark-mode timelapse GIF
uv run python -m hadron.render_video artifacts/hadron_cpu/evolution_replay.json --out artifacts/hadron_cpu/evolution.gif
```
