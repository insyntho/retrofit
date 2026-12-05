# Curve Geometry & Shape-First Modeling Reference

A mathematical and architectural reference for **Retrofit**'s shape-first approach to mechanistic ODE discovery from sparse, noisy biological time-series data.

---

## 1. Core Philosophy: Shape-First Path Geometry (Not Pixels)

Retrofit treats a time series not as a rasterized image (pixels) and not solely as raw `(t, y)` tokens, but as a **continuous geometric path** $\gamma(\tau) = (\tau, u(\tau))$ embedded in normalized $(\tau, u) \in [0, 1] \times [0, \infty)$ space.

### The Information-Budget Caveat
Once a continuous curve is constructed through 10–30 sparse measurements, that **path** has infinite mathematical resolution—exact arc length, exact tangents, exact curvature, and exact signed areas without pixelation or grid aliasing.

However, the curve's resolution beyond the discrete samples reflects the **geometric prior** used to bridge the gaps, not newly measured biology. The empirical information budget remains those sparse observations and the gaps between them. Therefore, any model reading the path should always see **two paired views**:
1. **The canonical geometric `Path`** — lossless continuous differential, phase-space, and topological invariants.
2. **The observation overlay** — where raw measurements landed along the path, signed residuals $y_{\text{raw}} - u_{\text{path}}$, local unmeasured gap widths, and replicate vertical corridors $[y_i^{\min}, y_i^{\max}]$.

### Biological Momentum & Smoothness Hierarchy
Biological systems obey physical and kinetic inertia:
- **Pathway clearance & saturation:** Even after a hard stop in input, intermediates already inside a metabolic pathway must finish draining through enzymatic capacity (e.g., Michaelis–Menten saturation, Bateman cascades, hormone clearance like adrenaline).
- **Channel & gating inertia:** Even when a stimulus is instantaneous (such as an electrical impulse in Hodgkin–Huxley), ion-channel gating variables require finite time to open and close, producing a smooth macroscopic response.

In geometry, different types of biological shocks leave distinct **smoothness signatures** ($C^k$ continuity classes):

| Continuity Class | What Breaks | Physical / Experimental Meaning |
| :--- | :--- | :--- |
| **$C^{-1}$ (value jump)** | Jump in $u(\tau)$ | State-level discrete event: 1:10 dilution, bolus addition, sampling artifact, or single-point parasitic outlier. |
| **$C^0$ (slope kink)** | $u(\tau)$ continuous, jump in $u'(\tau)$ | Instant step/cutoff in a zero- or first-order production/input flux feeding directly into the observed state. |
| **$C^1$ (curvature jump)** | $u, u'$ continuous, jump in $u''(\tau)$ | Instant step/cutoff upstream in a 2nd-order or multi-step inertial cascade / gating mechanism. |
| **$C^\infty$ (analytic)** | Smooth everywhere | Unperturbed continuous autonomous or closed-loop biological dynamics. |

---

## 2. The 5 Orthogonal Geometric Lenses of a Curve

Rather than feeding redundant calculus features on a uniform clock-time grid, a curve is best characterized by **orthogonal geometric lenses** that each expose structure hidden by the others.

### Lens 1: Intrinsic Road Geometry (Frenet–Serret, Natural Equations & Ideal-Train Kinematics)

By the **Fundamental Theorem of Plane Curves**, a smooth plane curve $\gamma(s) = (\tau(s), u(s))$ is uniquely determined (up to rigid translation and rotation) by a single intrinsic function of **arc length** $s$:
- **Cesàro equation:** signed curvature $\kappa(s) = \frac{d\theta}{ds}$ as a function of arc length $s$.
- **Whewell equation:** heading / steering angle $\theta(s) = \arctan\!\left(\frac{du}{d\tau}\right)$ as a function of arc length $s$.

#### Why Arc Length $s$ Beats Clock Time $\tau$
Arc length differential in normalized space is:

$$ds = \sqrt{d\tau^2 + du^2} = \sqrt{1 + (u'(\tau))^2}\,d\tau$$

Sampling uniformly in **clock time $\tau$** starves steep transitions: a sharp Hill switch or fast pulse rising over 5% of the time axis gets only ~3 points out of 64. Sampling uniformly in **arc length $s$** allocates samples proportional to actual geometric road distance, automatically resolving steep cliffs and tight turns.

#### True Geometric Curvature vs. Time-Turning Rate
In the 2D $(\tau, u)$ plane, true geometric curvature is turning per unit **arc length**, not per unit time:

$$\kappa = \frac{d\theta}{ds} = \frac{u''(\tau)}{\left(1 + (u'(\tau))^2\right)^{3/2}}$$

Notice how $\frac{d\theta}{d\tau} = \frac{u''}{1 + (u')^2}$ differs by a factor of $\sqrt{1 + (u')^2}$ on steep flanks.

#### Ideal-Train Kinematics (No Slip, Pure Track Geometry + Inertia)
Viewing the scanner car as an **ideal train on rails** (zero slip, governed strictly by track curvature and longitudinal inertia) yields a clean, exact speed profile $v(s)$ along the path:
1. **Centripetal cornering limit:** given a lateral acceleration limit $a_{\text{lat}}$, maximum safe speed at curvature $\kappa(s)$ is:

   $$v_{\max}(s) = \min\!\left(v_{\text{cruise}},\; \sqrt{\frac{a_{\text{lat}}}{|\kappa(s)| + \varepsilon}}\right)$$

   On a straightaway ($\kappa = 0$), the train runs at full speed $v_{\text{cruise}}$; into a tight curve, speed drops inversely with $\sqrt{|\kappa|}$.
2. **Longitudinal inertia (braking + acceleration envelope):** integrate forward from $s = 0$ subject to maximum acceleration $a_{\text{acc}}$, then backward from $s = L$ subject to maximum braking deceleration $a_{\text{dec}}$:
   - Forward pass: $v_{\text{fwd}}(s + \Delta s) = \min\!\left(v_{\max}(s + \Delta s),\; \sqrt{v_{\text{fwd}}(s)^2 + 2 a_{\text{acc}} \Delta s}\right)$
   - Backward pass: $v_{\text{bwd}}(s - \Delta s) = \min\!\left(v_{\max}(s - \Delta s),\; \sqrt{v_{\text{bwd}}(s)^2 + 2 a_{\text{dec}} \Delta s}\right)$
   - Train speed: $v(s) = \min\!\big(v_{\text{fwd}}(s),\, v_{\text{bwd}}(s)\big)$

Because of the backward braking pass, the train naturally **begins decelerating before a sharp bend** and accelerates cleanly out of it—giving anticipatory corner framing directly from classical mechanics without ad-hoc lookahead heuristics.

#### Clothoid (Euler / Cornu Spiral)
A **clothoid** is a curve whose curvature varies linearly with arc length ($\kappa(s) \propto s$). In highway and rail engineering, clothoids connect straight tracks to circular arcs so steering rate / lateral jerk stays finite—the geometric archetype of a smooth corner entry and exit.

---

### Lens 2: Phase-Space / Hodograph Geometry

Plotting state value against its rate of change—$(u, u')$ (the **phase portrait** / **hodograph**) and specific rate $(u, u'/u) = (u, (\log u)')$—removes time-shift dependence ($t_0$) and turns 1-state autonomous ODEs $\dot{u} = f(u)$ into unmistakable algebraic curves:

| Mechanism | ODE Form $\dot{u} = f(u)$ | Phase-Space Geometry in $(u, u')$ |
| :--- | :--- | :--- |
| **Linear** | $u' = \pm k_0$ | Horizontal line segment |
| **Exponential** | $u' = k_{\text{in}} - k_{\text{out}} u$ | Straight diagonal line (through origin if pure decay) |
| **Logistic** | $u' = r u (1 - u/K)$ | Symmetric inverted parabola peaking at $u = K/2$ |
| **Gompertz** | $u' = r u \ln(K/u)$ | Left-skewed arch peaking at $u = K/e \approx 0.368 K$ |
| **Michaelis–Menten** | $u' = -V u / (K + u)$ | Hyperbola approaching constant rate $-V$ at large $u$ |
| **Hill switch** | $u' = k_b + V \frac{u^n}{K^n + u^n} - d u$ | Sigmoidal production minus line; steep threshold arch |
| **Pulse / DampedWave** | Coupled 2-state $(u, x)$ | **Loops, spirals, or self-intersections** |

#### Topological Proof of Hidden States
Any 1-state autonomous ODE $u' = f(u)$ defines a single-valued function of $u$: it can **never** exhibit two different slopes $u'$ at the same height $u$, and its trajectory in $(u, u')$ encloses **zero signed area**. Whenever the $(u, u')$ curve encloses non-zero area, loops back over itself, or spirals, pure geometry proves either a latent variable (`_X1`, as in `Pulse` or `DampedWave`) or a time-dependent / external shock.

---

### Lens 3: Log-Space Geometry

Transforming to $(\tau, \log u)$ acts as a geometric straightener for multiplicative and exponential kinetics:
- **Exponential decay:** $\log u(\tau)$ is a straight line ($\kappa_{\log} = 0$).
- **BiExponential:** two straight segments joined by one clean convex elbow (fast phase → slow phase).
- **Michaelis–Menten clearance:** saturates linearly at high $u$ and curves exponentially near $u \ll K$, bending in the **opposite direction** in log space compared to BiExponential.

---

### Lens 4: Global Path Signatures (Chen's Iterated Integrals / Rough Path Theory)

For a path $\gamma(\tau) = (\tau, u(\tau))$, its **Path Signature** is a grid-free, pixel-free sequence of iterated integrals (invariant to reparameterization) capturing global shape and ordering:

$$S(\gamma) = \left(1,\; S^{(1)}(\gamma),\; S^{(2)}(\gamma),\; S^{(3)}(\gamma),\;\dots\right)$$

- **Depth 1:** net displacement $(\Delta \tau, \Delta u)$.
- **Depth 2 (Signed Lévy Area):**

  $$A = \frac{1}{2}\left(\int d\tau\,du - \int du\,d\tau\right)$$

  Geometrically, this is the **signed area enclosed between the path and the straight chord** from start to end:
  - Straight line $\implies A = 0$
  - Purely concave-down curve (Exponential rise, Sqrt, Log) $\implies A > 0$
  - Symmetric S-curve (Logistic across full inflection) $\implies A \approx 0$ (concave-up and concave-down lobes cancel)
  - Asymmetric S-curve (Gompertz, steep Hill) $\implies A \neq 0$
- **Depth 3+:** sequential ordering ("rose then fell" vs. "fell then rose"), skewness, and oscillatory winding.
- **Chen's Identity:** If path $\gamma = \gamma_1 * \gamma_2$ is the concatenation of two adjacent episodes (e.g., two `Alpha` windows), $S(\gamma) = S(\gamma_1) \otimes S(\gamma_2)$ via the tensor product—enabling compositional reasoning across segments without re-scanning.

---

### Lens 5: Multi-Scale, Topological & Irregular-Spectral Geometry

1. **0D Persistent Homology (Topological Persistence / Merge Trees):**
   Ranks every local extremum by its **persistence**—the vertical height separating a peak from the saddle point where it merges into a taller peak. This provides a threshold-free, monotonic hierarchy separating real structural modes from small noise ripples.
2. **Curvature Scale Space (CSS):**
   Tracks the positions of curvature extrema and inflection points ($\kappa = 0$) across a continuous ladder of smoothing/rounding radii $\sigma$. Real structural bends persist across large scales; measurement jitter disappears at small $\sigma$.
3. **Lomb–Scargle Periodogram:**
   Standard FFT assumes uniform sampling and periodic boundaries, producing severe spectral leakage on 10–30 irregularly spaced biological measurements. The **Lomb–Scargle periodogram** evaluates least-squares sinusoidal fits directly on uneven timestamps, cleanly distinguishing true oscillations from sampling-grid aliasing (while remembering the Nyquist observability limit for sparse points).

---

## 3. Shape-Preserving Curves & Feasible Corridors

A core geometric tension arises when smoothing sparse noisy data:
- **Standard L2 / Kalman smoothers** can both **flatten narrow peaks** across sparse gaps and **overshoot / ring** near cliffs or discontinuities.
- **"Mystery cell" principle:** Given only raw points, inventing an unmeasured spike between samples risks hallucinating dynamics that weren't observed (e.g., a pathway that actually hit a saturation ceiling below the extrapolated flank intersection).

### Reconciling Both Perspectives

1. **Shape-Preserving Canonical Path (Zero-Invention Prior):**
   - **Ramer–Douglas–Peucker (RDP) simplification** gated by estimated measurement noise merges redundant jitter points into true geometric vertices without deleting raw data from the downstream fitter.
   - **Chaikin corner-cutting / quadratic B-spline** (or **PCHIP**, Piecewise Cubic Hermite Interpolating Polynomial) rounds vertices inside the **convex hull** of the simplified polyline—guaranteeing by construction that the canonical path **never invents a local peak or trough** beyond the observed anchor points.
2. **Replicate Vertical Gates / Corridors:**
   When multiple experimental runs share timestamps, preserving the per-timestamp vertical min–max corridor $[y_i^{\min}, y_i^{\max}]$ (and running replicate traces in parallel) resolves the rounding-radius ambiguity from data alone:
   - Wide vertical gate $\implies$ generous rounding is consistent with measurement spread.
   - Tight vertical gate $\implies$ a tight corner is **mandatory** (preserving genuine sharp biological transients).
   - Single-run spike outside tight replicate consensus $\implies$ flagged as a parasitic outlier without ever deleting the observation.
3. **Gap Ambiguity → Active Sampling (`next_sample_t`):**
   When two steep opposite flanks border an unmeasured gap (e.g., two high points flanking a missing apex), the gap represents an **amplitude bracket** between the convex-hull rounded path (floor) and flank intersection (ceiling). Rather than pretending to know the true peak height, this uncertainty flags candidate ties (`indistinguishable`) and nominates the gap midpoint as the highest-value next measurement `next_sample_t`.

*(Guardrail: ODE parameter fitting and AICc verification in `retrofit.verify` must always fit against **raw measurements**, never against the smoothed/rounded path, so downward corner-cutting bias never leaks into estimated kinetic rate constants.)*

---

## 4. Mapping to Current Retrofit Codebase

For quick orientation when revisiting code against these ideas:

| Module | Current Implementation | Geometric Gap / Opportunity |
| :--- | :--- | :--- |
| [`src/retrofit/io/contract.py`](../src/retrofit/io/contract.py) | `build_trace` collapses replicates into `u_mean` and a single scalar `replicate_var`. | Keep per-timestamp replicate bounds / vertical gates and outlier context alongside `u_mean`. |
| [`src/retrofit/trajectory/smoother.py`](../src/retrofit/trajectory/smoother.py) | `build_trajectory` uses a 3-state integrated Wiener Kalman RTS smoother on `u` and `log(u)`. | Add shape-preserving path representation (RDP + Chaikin/PCHIP), phase-space `(u, u')`, and raw-sample residual/gap channels. |
| [`src/retrofit/scanner/controller.py`](../src/retrofit/scanner/controller.py) | `drive_gustafsson_pass` uses an ODE-style Gustafsson PI step controller over lookahead $d\theta/d\tau$ error. | Replace or pair with arc-length $s$ parameterization and ideal-train centripetal + braking/acceleration inertia speed profile. |
| [`src/retrofit/scanner/boxes.py`](../src/retrofit/scanner/boxes.py) | `extract_boxes` uses $d\theta/d\tau$ (`d2u / (1 + du^2)`) and grid-size-dependent `find_peaks` windows (`grid_size=64` in training vs. `256` in `discover()`). | Use true geometric curvature $\kappa = d\theta/ds$, arc-length/scale-invariant windows, and persistent homology / CSS. |
| [`src/retrofit/ml/features.py`](../src/retrofit/ml/features.py) | `extract_window_features` samples 64 uniform $\tau$ points from smoothed trajectory only; `infer_geometry_regime` is a 4-line `if/else`. | Sample in arc length $s$, include raw-point mask/residuals/gap widths + phase-space & signature invariants, and remove the `if/else` regime label. |
| [`src/retrofit/ml/moe.py`](../src/retrofit/ml/moe.py) | `ObjectMoE` runs a `RegimeRouter` copying `infer_geometry_regime` and softmaxes across all 11 `ObjectExpert` heads. | Transition to modular per-Type binary/box/landmark detectors (`TYPE` vs `INVALID`) that output bounding boxes and initial parameter hints. |
| [`src/retrofit/objects/`](../src/retrofit/objects/) & [`src/retrofit/verify/fitter.py`](../src/retrofit/verify/fitter.py) | 9 of 11 Objects ignore `scan` in `build_ode()`; non-analytic ODEs (`Hill`, `DampedWave`) get `max_nfev=30` from heuristic `theta0`. | Let Experts predict box bounds and structural landmarks (`theta0` hints) verified strictly by `Radau` + `AICc` against raw data. |

---

## 5. Encyclopedia of Mathematics & Literature Index

### Differential Geometry, Shape Theory & Signal Processing
- **Natural equation of a curve / Cesàro equation / Whewell equation** (*Encyclopedia of Mathematics*) — Intrinsic definition of plane curves via $\kappa(s)$ or $\theta(s)$ independent of coordinate framing.
- **Frenet–Serret formulas / Frenet trihedron** (*Encyclopedia of Mathematics*) — Moving tangent/normal frame along arc length $s$.
- **Clothoid (Euler spiral / Cornu spiral)** — Curve with $\kappa(s) \propto s$; minimum-jerk steering transition in track/road geometry.
- **Hodograph & Phase portrait** — Velocity/slope representation $(u, u')$ for ODE geometry and invariant manifolds.
- **Ramer–Douglas–Peucker (RDP) algorithm** (Ramer 1972; Douglas & Peucker 1973) — Polyline simplification under a noise tolerance $\varepsilon$.
- **Chaikin's corner-cutting algorithm** (Chaikin 1974) / **Quadratic B-splines** — Recursive corner rounding obeying the convex-hull property.
- **PCHIP (Piecewise Cubic Hermite Interpolating Polynomial)** (Fritsch & Carlson 1980) — Monotonicity-preserving smooth interpolation (zero overshoot).
- **Curvature Scale Space (CSS)** (Mokhtarian & Mackworth, *IEEE TPAMI* 1986 / 1992) — Multi-scale tracking of curvature extrema and inflection points.
- **Path Signatures / Chen's Iterated Integrals** (K. T. Chen, *Annals of Mathematics* 1954; Terry Lyons, *Rough Paths*) — Algebraic-geometric invariants of continuous paths and segment concatenation.
- **0D Persistent Homology / Merge Trees** (Edelsbrunner, Letscher & Zomorodian 2002) — Topological ranking of extrema by prominence/persistence.
- **Lomb–Scargle periodogram** (Lomb 1976; Scargle 1982) — Spectral estimation directly on unevenly spaced sparse time series.

### Relevant Machine Learning & Mechanistic Model Discovery Literature
- **Jacobs, Jordan, Nowlan & Hinton (1991)** — *Adaptive Mixtures of Local Experts* (*Neural Computation*) — Original soft-gated MoE formulation and input-dependent gating decomposition.
- **Burés & Larrosa (2023)** — *Organic reaction mechanism classification using machine learning* (*Nature*) — Large-scale synthetic ODE simulation (~5M traces across 20 kinetic mechanisms) for sparse noisy time-series classification.
- **Radev et al. (2021)** — *Amortized Bayesian model comparison with evidential deep learning* (*IEEE TNNLS*) — Simulation-based neural model comparison (along with the misspecification caution motivating `Radau` + `AICc` verification).
- **Duvenaud et al. (2013)** — *Structure Discovery in Nonparametric Regression through Compositional Kernel Search* (*ICML*) — Compositional grammar assembly evaluated by marginal likelihood / information criteria.
- **Biggio et al. (2021)** — *Neural Symbolic Regression that Scales (NeSymReS)* (*ICML*) — Generator-first structural proposal paired with continuous numerical constant optimization.
- **d'Ascoli et al. (2024)** — *ODEFormer: Symbolic Regression of Dynamical Systems with Transformers* (*ICLR*, with `ODEBench`) — Raw tokenized `(t, x)` transformer baseline (50–200 points) useful as an external sparse-regime benchmark.
