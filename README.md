# Retrofit · `hadron`

**Pure Evolutionary Two-Story Symbolic ODE Morphogenesis (Zero Neural Nets, Zero Splines).**

`hadron` lives on its own dedicated branch (leaving `helium` and `neon` untouched). There are **no neural networks**, **no swarms**, **no spline hacks**, and **no redrawing from scratch**.

---

## How It Works (`hadron/ode_tree.py`, `hadron/morph.py`)

An organism IS a **living symbolic differential equation** built from open-ended GP expression trees (`+, -, *, /, exp, pow, y, y', t`) in dimensionless positive-quadrant space $(\tau, y) \in [0, 1]^2$ (`hadron/gauge.py`):

1. **Big Bang Induction ($P_0 \to P_1$):** Starts as the simplest complexity-1 ODE `y' = c` (starting at `0`) and bends directly onto the 1D target vector $\vec{T}_0 = P_1 - P_0$ by induction — not hardcoded.
2. **Story 1 — Causal Dot-by-Dot Growth & Whole-Past Bending:**
   - Reveals one dot $P_{k+1}$ at a time. Rolls the current symbolic ODE forward: if inertia already carries it through $P_{k+1}$, it glides right on with zero bending.
   - If the angle changes ($\neq 180^\circ$) and the current ODE overshoots $P_{k+1}$, the organism **never restarts from zero and never redraws $P_0 \dots P_k$** — it continuously mutates/bends its living symbolic ODE across the **entire past $[P_0, \dots, P_k]$** (sprouting homotopy terms, promoting 1st-order $\to$ 2nd-order momentum $y''$ when a turnaround/peak/wave demands it, or opening a $C^0$ regime switch only on hard cliffs/switches) with strict zero-ringing and $y \ge 0$ positivity penalties until $P_{k+1}$ is caught. Repeats until $P_{N-1}$.
3. **Story 2 — Whole-Curve Symbolic Optimization:**
   - Once $P_{N-1}$ is reached, the organism now sees the whole trajectory and enters a separate optimization phase: continuously polishing, simplifying, and pruning redundant symbolic terms until convergence.
   - Strips all internal dimensionless numbers and emits the **final symbolic ODE + Pareto-ranked list of best symbolic ODEs** (`k1, k2, ...`) ready for independent Stage II raw-unit fitting and scoring.

---

## Quickstart

```bash
uv sync
uv run ruff check hadron test
uv run pytest -v

# Run Two-Story Symbolic ODE Morphogenesis across the 6-test Gauntlet + live Studio HTML
uv run python -m hadron.cli --out-dir artifacts/hadron_v4

# Or run on any custom CSV (t, y)
uv run python -m hadron.cli --csv data/examples/03_biexp_pk.csv

# Optional: export continuous Two-Story GIF
uv run python -m hadron.render_video artifacts/hadron_v4/morph_replay.json --case damped_wave
```
