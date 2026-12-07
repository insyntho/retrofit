# How retrofit reads a curve: the string, the trajectory, the three cars, and the heat strip

Snapshot of what the code does **right now**: branch `ccr-dec9984c-0on6jb`, commit `772cbd0`, 2026-12-06. Written to be read by people outside the project, so they can poke holes in it. Every formula here is the one in the code. Open questions are collected in §9.

---

## 0. The goal in one paragraph

Input: a sparse, noisy time series, e.g. drug concentration measured at 6–25 time points, sometimes with replicates. Output: **boxes around the features of the curve** (a rise, a peak, a knee, a decay…), which a model then types and fits.

The idea is to stop treating the curve as a picture:

1. Turn the dots into a smooth **string**.
2. Send a physical vehicle along it (the **trajectory**, or ride).
3. Let an adaptive step controller decide where the ride is "interesting".
4. Straighten the string into a 1-D **strip** that marks the interesting stretches.

The model never sees an image. It sees the geometry measured inside each marked stretch.

---

## 1. Input and normalization

- **Normalized time and height**, from `build_trace` (`src/retrofit/io/contract.py`):
  - time: τ = (t − t₀) / (t_last − t₀), so τ runs from 0 to 1;
  - height: u = y / y_max.
- **Why not min–max on height:** u = 0 stays true zero, so ratios and ln u stay meaningful. Min–max would stretch a 5% drift (10 → 9.5) into a fake 100% drop.
- **Replicates:** several measurements at one time are averaged into `u_mean`. Their spread gives the replicate variance.
- **At least 6 time points** (`_MIN_POINTS = 6`).
- **Noise estimate σ̂** (`estimate_noise`):
  - **with replicates:** the replicate SD;
  - **without:** a robust local-residual estimator (Gasser–Sroka–Jennen-Steinmetz style), with 3-point quadratic vs 2-point linear chosen from timestamp leverage only.
  - It's clipped to [0, 0.25]. The clip is hardcoded (see §9).

## 2. The arena: Talbot arc-length banking

Before any geometry, the plot gets an aspect ratio. The source is Talbot, Gerth & Hanrahan, [*Arc Length-Based Aspect Ratio Selection*](https://tableau.com/sites/default/files/2023-01/infovis2011-talbot-arclengthbanking.pdf), IEEE InfoVis 2011, §3.2, eq. 1.

- **Squeeze:** squeeze the normalized frame by diag(1/√a, √a). The banked coordinates are x = τ/√a and y = u·√a. The area stays 1, and the origin stays at (0, 0).
- **Choose a:** pick the a that makes the polyline through the data **shortest**.
  - **Solver:** the cost is convex in b = log a, so the answer is the single root of its derivative, found with Brent's method. The search bracket starts from the paper's eq. 3.
  - **Checked:** a straight line banks to 45°, and an ellipse banks to a circle.
- **Arena unit:** the side of the unit-area square. It is the **only length** in the whole system. Speeds and bends are measured against it.
- **Why bank:** a bend's sharpness depends on the aspect ratio you plot at. Banking fixes the aspect from the data itself instead of from whatever axes happened to be drawn.
- **Units:** time and height are reported back in the normalized frame (τ, u), so boxes keep their meaning.

## 3. The string (the path)

**What it is:** one parametric $C^2$ cubic B-spline $(x(q), y(q))$, $q \in [0, 1]$, in the banked frame, built in [`src/retrofit/curve/pen.py`](../src/retrofit/curve/pen.py).

**We never work on the dots themselves.** Everything downstream — banking, the ride, the readings, the ruler strip, the noise test — is computed on this string. The dots enter only as data to fit the string and through the noise estimate $\hat\sigma$. Even the `truth` version of the accuracy eval is a string: `schoenberg_bspline_path` run on 128 dense samples of the true curve (`denoise = False`).

**Construction, step by step (`denoise = True`, default):**

1. **Linear smoothing guide (`whittaker_smoother`):** smooth the dot heights with the noise-aware cubic-roughness Whittaker/Wahba smoother (§7.3) so single-dot noise spikes don't hijack knot ordering. Banking is computed from this guide via `talbot_aspect`.
2. **Greedy vertical Ramer–Douglas–Peucker (RDP) knot order:** starting from the two endpoints, insert interior timestamps one by one by largest vertical deviation from the current piecewise-linear chord, yielding nested vertex sets $V_2 \subset V_3 \subset \dots \subset V_n$ with zero free constants. Redundant/close noisy dots fall to the end of the order.
3. **Weighted least-squares cubic B-spline fit to *all* raw observations (`fit_adaptive_bspline`):** for each $V_m$, build chord-length Greville knots in the banked frame and fit the vertical B-spline control points to *every* raw measurement via WLS (full column rank by Schoenberg–Whitney since every knot timestamp is an observed timestamp).
4. **Zero-constant model selection (Schwarz BIC):** choose $m^*$ minimizing exact Schwarz BIC, $\text{RSS}_w / \hat\sigma^2 + m \ln n$ (Schwarz 1978, *Ann. Statist.* 6:461; GeDS spirit, [Kaishev et al. 2015](https://openaccess.city.ac.uk/id/eprint/12418/1/Kaishev%20et%20al.%20%282015%29%20GeDS.pdf)). When $\hat\sigma = 0$ (exact noiseless data), pick the smallest $m$ that fits to machine precision.
5. **Exact cubic elevation:** if $m^* = 2$ (straight line) or $m^* = 3$ (quadratic Bézier), degree-elevate identically to 4 cubic control points so `ExactPath` always rides a $C^2$ cubic spline with zero approximation error.

**Why this replaced placing a Schoenberg control point at every dot:**
- Placing a Schoenberg control point at every dot shrank clean curves inward (`RMSE ≈ 0.013–0.025`) and gave 20–25 noisy dots 20–25 degrees of freedom to wiggle — causing noisy 20–25 dot curves to score *worse* than 10–14 dots.
- Selecting ~4–7 geometric knots by RDP + Schwarz BIC while fitting those control points to *all* raw dots averages noise down as dot count grows, straightens out noisy flat/linear stretches, and preserves sharp knees.
- **No invented wiggles and strictly increasing time:** every curve stays inside the convex hull of its fitted control polygon (`ceiling_violation <= 0`) and never runs backwards in time.
- **Exact geometry (`ExactPath` in `src/retrofit/curve/ride.py`):** every knot span is an exact cubic polynomial; heading, bend, bend-rate, bend extrema (degree $4k - 6$), and $|\text{bend}| = 1$ speed-cap switches (degree $6k - 6$) are evaluated analytically.

**The "straightened string":** pull the string from the right end until it's straight. Position along it is **arc length** $s$ (distance travelled). Every strip in this document lives on that axis.

## 4. The trajectory (the ride)

**What it is:** one vehicle rides the string once, from q = 0 to q = 1. The integrator's accepted steps are the **breadcrumbs**. Everything the model reads is a value at a breadcrumb.

> Naming note: the code has an older module `retrofit.trajectory` (a smoother) that has nothing to do with this. In this document, "trajectory" means the ride (`Ride`, from `ride_path`).

### 4.1 Units: no free constants

- **Length:** arena unit = 1.
- **Speed:** cruise speed = 1.
- **Grip:** grip = cruise² / arena unit = 1, so **every load is a fraction of grip**.
- **Why:** an earlier version used g = 1 and a 0.1 g comfort cap. Both were made-up numbers: they produced side loads of tens of g and a cable car that looped. They were removed.

### 4.2 The speed profile (shared by all three cars)

This is a standard minimum-lap-time, quasi-steady-state profile for a point mass with a friction circle ([Massaro & Limebeer review](https://research.unipd.it/bitstream/11577/3389257/5/2021%20-%20Minimum-lap-time%20optimization%20and%20simulation%20PP.pdf)).

- **Friction circle:** a_T² + a_N² ≤ 1, where:
  - a_T = d(v²/2)/ds is braking or accelerating;
  - a_N = v²·κ is the sideways load, with κ the bend (signed curvature).
- **Corner cap:** v² ≤ 1/|κ|. A bend wider than one arena unit (|κ| ≤ 1) is taken at full cruise. Sharper bends force the vehicle below cruise.
- **Two sweeps:**
  - **Backward, q from 1 to 0:** the fastest you can go and still brake in time for what's ahead.
  - **Forward:** accelerate out of corners.
  - In both, the free phase uses **all the grip left over** from cornering: d(v²)/ds = 2·√(1 − (v²κ)²).
  - The ride takes the **slower** sweep at every point.
- **Exact switches:** each sweep is a hybrid system with three modes (free, pinned at cruise, pinned at the corner limit), each with its own exact formula. Mode changes are found by bisection and landed on exactly.
- **Ties:** a pass pinned to the corner limit has no grip left to change speed, so on a tie the free pass wins. That's what keeps the friction circle true at every breadcrumb, and a test checks it.

### 4.3 Numerics: the step controller that makes the breadcrumbs

- **Method:** Bogacki–Shampine 3(2) embedded Runge–Kutta pair, with the same coefficients as `scipy.integrate.RK23`.
- **Step controller:** explicit Gustafsson (Gustafsson 1991, ACM TOMS; constants from Fekete, Conde & Shadid, [arXiv:1806.08693](https://arxiv.org/abs/1806.08693) §3.1):
  - k₁ = 0.367 and k₂ = 0.268;
  - safety factor 0.9;
  - step ratio limited to [0.1, 5];
  - tolerance rtol = atol = 1e-6.
- **Kinks are landed on, never stepped over.** These points are found in advance and become forced stops, where the stepper restarts:
  - spline knots;
  - bend extrema;
  - |bend| = 1 crossings;
  - speed-mode switches.
  - **Why:** without this, the controller crawls into every kink, and the breadcrumb density blew up by 10⁶ for no real reason.
- **Between breadcrumbs:** values are read from the stepper's cubic Hermite dense output.
- **What the tolerance changes:** only how many breadcrumbs there are, not what the ride reads. Tests check this:
  - minimum speed is identical across tolerances;
  - ride time agrees to 4 digits;
  - swing agrees to 1e-4;
  - corner edges agree to 1e-5 of the length.

## 5. The three cars

The drawn curve lies in the X–Y plane (x = time, y = height). Each "car" is the same ride with the drawing rotated 90° in space, so **gravity points a different way**. Without gravity, rotating a curve changes nothing: curvature as a function of arc length determines a plane curve up to rigid motion ([fundamental theorem of curves](https://en.wikipedia.org/wiki/Fundamental_theorem_of_curves)). Gravity is the only thing the orientations add.

**All three use the one speed profile of §4.2.** An energy-conserving coaster speed was tried first and dropped: it had no corner limit and produced side loads of tens of g.

| View | Car | Gravity | What it reads |
|---|---|---|---|
| Front | **Train**, riding *on* the line | along Z, perpendicular to the drawing | `braking` = a_T, `side_force` = a_N |
| Top | **Roller coaster**, riding *on top* | along −Y, in the drawing's plane | no separate channel (see below) |
| Bottom | **Cable car**, hanging *below* the line | along −Y, in the drawing's plane | `swing`: the hanging cabin's angle |

### Train
- **What it measures:** what an accelerometer on the train feels. Gravity is perpendicular to the curve's plane, so the train reads the two in-plane components directly:
  - `braking` (tangential, a_T);
  - `side_force` (normal, a_N).
- **Sway:** its ideal sway, tan φ = v²κ/g, is proportional to `side_force` at small angles. It's a pointwise function of a channel we already have, so it isn't a separate channel.

### Roller coaster
- **Felt load:** its felt load (cos θ + μ·side load, θ = heading) is a **pointwise mix of `heading` and `side_force`**.
- **Why no channel:** recombining them would reintroduce the grip-to-gravity ratio μ, the one number the data can't fix. So the coaster adds no channel. It's kept as a view so the picture stays complete.

### Cable car: the only car with memory
- **Model:** a linear (small-angle) pendulum cabin hangs under the carriage. The carriage's horizontal acceleration a_x = a_T·cos θ − a_N·sin θ drives it:

  φ'' + 2ζω·φ' + ω²·(φ + a_x) = 0   (in ride time)

- **Starting state:** the cabin starts at rest in its steady lean, φ = −a_x.
- **Damping** ζ = 1/√2 (Butterworth, maximally flat). It's the standard design point for measuring instruments, giving a small overshoot that dies quickly.
- **Natural frequency** ω = 1: the heading rate of a one-arena-unit bend taken at cruise. In unit terms that's v/R = 1/1.
- **What swing means:** `swing` is the cabin angle φ in grip units, i.e. lean plus wobble.
- **Why the pendulum goes on the cable car:**
  - **Hanging is stable:** gravity alone restores a hanging pendulum.
  - **Standing is unstable:** a car standing on top with height is an inverted pendulum, unstable without an invented suspension.
- **Why it matters:** the cable car is the only reading that **isn't** a pointwise function of other channels, because it remembers recent bends.

## 6. What the model gets per breadcrumb

`Ride` fields (`src/retrofit/curve/ride.py`):

| Field | Meaning |
|---|---|
| `param` | spline parameter q |
| `distance` | arc length along the string (the straightened-string axis) |
| `time`, `height` | normalized τ and u of that point |
| `heading`, `bend` | tangent angle (unwrapped) and signed curvature κ, banked frame |
| `speed` | v, in cruise units |
| `braking`, `side_force` | a_T and a_N, as fractions of grip (train) |
| `swing` | cable-car cabin angle |
| `ride_time` | the Tracer's clock, ∫ ds / v |
| `ruler` | 0th-derivative orthogonal TLS ruler deviation along arc length $s$ (§7.3) |
| `hot` / `hot_segments()` / `hot_windows()` | the ruler strip (§7.3) as arc-length or time intervals |

## 7. The feature strip (the owner's idea) and how it's implemented

**The idea, in the owner's words, roughly:** the heat map is *not* a 2-D image. After the ride, pull the string straight from the right end. The heat is then a **1-D strip** along it:

```
------===---------=------======------
----|--===---|----|--=---|---======---|---
```

- **`=`:** where the controller went "whoa, a lot of bend and sway here, something is happening".
- **Segments:** those stretches are cut out as segments `|--===---|`.
- **What the model sees:** the geometry inside each segment (more breadcrumbs, more data in the `=`), never a picture of the curve.
- **Direction is already in the data:** the data already says which way it bends. The strip only frames where to look.

### 7.1 Version 1: heat = breadcrumb density (still computed, no longer the strip)

- **Per step:** heat ∝ err^(1/3) / ds, where err is the step's scaled local error estimate and ds its arc length. This is the step density the controller *wants*. The pair's local error is ~C·h³, so steps forced short by a landing don't count as heat.
- **Per breadcrumb:** the length-weighted average of the steps on either side, then scaled to a mean of 1 over the ride. This is the equidistribution density of adaptive meshing (Budd, Huang & Russell, [Acta Numerica 2009](https://people.bath.ac.uk/mascjb/Papers09/acta.pdf)).
- **The cut:** hot = heat above its own mean (1).
- **Why it failed, from the first Colab run** (1100 true curves × 5 versions, no failures):
  - **A straight line lit up.** Rebuilt from 10 exact dots, its largest bend was 1e-13, yet it got **4 hot segments covering 38%**. A cut relative to its own mean ranks rounding noise.
  - **Poor agreement with the truth:** clean dots disagreed on **0.34** of the length. Heat correlated with the truth's heat at r = 0.20.
  - **More dots didn't help:** 25 dots scored 0.38, 6 dots 0.35.

### 7.2 Version 2: hot = corners, |bend| > 1 (superseded)

- **Definition:** hot means |κ| > 1 in the banked frame. That's exactly where grip forces the vehicle below cruise: a bend tighter than one arena unit.
- **Edges:** exact roots of (x′y″ − y′x″)² = (x′² + y′²)³ per spline piece. A breadcrumb lands on every edge.
- **Second Colab run** (1100 curves): clean dots now disagree with the truth's corners on **0.21** of the length, and straight lines get no corners.
- **With noise** (0.5%, 2.5%, 4.5% of amplitude) the raw disagreement climbs: **0.28, 0.39, 0.44**.
- **Why it was replaced:** it asks a *pointwise second-derivative* question ("is the steering wheel cranked tighter than radius 1 at this exact millimetre?"). A 2-mile highway curve is never straight, yet |κ| stays far below 1 the whole way. A logistic's S has κ = 0 exactly at its inflection, so the rule punched a hole through the middle of a real S-transition, and gentle wide arches (`exponential`, `sqrt`, `log`, Michaelis–Menten) never crossed 1 at all. Even on the true curve it covered only 33% of the generator's feature boxes.

### 7.3 Version 3 (current): hot = ruler features, 0th derivative

- **Idea:** a feature is an episode that a single straight line cannot explain within the noise (with back-to-back opposite lobes of an S kept together across their shared inflection). In English a bend is "not straight"; the calculus translation is **not** pointwise |κ| > 1.
- **0th derivative = zero derivatives taken:** differentiate 0 times and look at positions (x, y) themselves. Lay a straight ruler (a chord) over a stretch and measure the physical gap between the curve and the ruler. Inside a ±2σ̂ tunnel it is straight; wherever it bulges outside, it is a feature, whether that is a razor-sharp `Pulse` spike or a gentle `Sqrt` arch spanning the whole plot. Noise enters as σ, not σ/h (slope) or σ/h² (bend).
- **Implementation** (`ride.py`, `ruler_profile_on_grid`): orthogonal Total-Least-Squares (Pearson 1901) RMS residual of exact prefix/suffix straight rulers pushed in from each end (`[0, s]` and `[s, L]`, monotone, directly in physical arena length units with no short-span blow-up), plus a centered hinge ruler of Chebyshev foot $W = L/6$. $R(s) = \max(\min(e_{\text{left}}(s), e_{\text{right}}(s)), e_{\text{hinge}}(s))$. The cut is the exact TLS residual of a symmetric 45° arch across the arena diagonal ($\kappa = (\pi/4)/\sqrt{2}$, residual $\kappa W^2 / (12\sqrt{5})$, the second Legendre polynomial norm). Positive runs are mapped back to path parameter $q$ on the exact path, and a breadcrumb lands on every edge.
- **The ruler foot W = L/6** follows Chebyshev alternation without free constants: a straight line has m = 2 parameters, so m + 1 = 3 alternation spans (L/3) and half-span foot W = L/6. (A shorter foot W = L/24 was tried and reverted: clamping `span = min(s, W)` divided the effective end-ruler threshold by 16×, saturating 91% of true curves and 87% of noisy straight lines hot.)
- **Denoising before riding** (`pen.py`, `whittaker_smoother`): noise-aware cubic-roughness linear smoother, minimizing Σ((û − u)/σ)² + (2/π⁴)∫û″² (Whittaker 1923; Reinsch 1967; Wahba 1978 JRSS-B 40:364). The second-difference operator annihilates affine functions, so S(a + bτ) = a + bτ exactly: straight lines stay straight, and applying the same linear S to data and null simulations preserves exact exchangeability.
- **Noise estimate** (`pen.py`, `estimate_noise`): leave-one-out local polynomial pseudo-residuals (Gasser, Sroka & Jennen-Steinmetz, *Biometrika* 1986, 73:625), choosing 3-point quadratic vs 2-point linear from timestamp leverage ‖w‖² only (never from heights), MAD-scaled to σ.

### 7.4 The noise test (on top of version 3)

**Question:** is a feature real, or is it noise?

- **Null hypothesis:** nothing is happening. Simulate data as the least-squares straight line through the dots, plus Gaussian noise of the app's own σ̂, at the same timestamps with the same replicate pattern, **1999 times**.
- **Same frame and same operator as the data:** every simulation is pushed through the app's pipeline, in **the data's own frame** (same height scale, same banking), and through the *same linear* Whittaker smoother S.
  - **Why:** re-normalizing each simulation zooms in on the noise. On one pulse curve, pure noise then looked ~70× sharper than the real peak.
- **The test:** a one-sided global **extreme-rank-length (ERL) envelope** (Myllymäki & Mrkvička, *GET: Global Envelopes in R*, [arXiv:1911.06583](https://arxiv.org/abs/1911.06583), app. A.2, eqs. 7–10), on the **studentized multiscale 0th-derivative ruler statistic** (spans L/6, L/3, 2L/3, L; studentized by the pooled RMS over all n_sim + 1 rows, which is permutation-invariant, so exchangeability is exact in finite samples).
  - **Which features survive:** at level α, a feature survives where the curve sticks out above the envelope somewhere inside it.
  - **Interpretation:** the data leaves the envelope somewhere **iff** the global test rejects (their Definition 2.1). So "where it leaves" is a legitimate answer to "where is it real".
- **Compute:** the whole pipeline is re-implemented batched in torch float64 (`significance.py`): Talbot banking, Schoenberg knots, de Boor, a fixed-step safeguarded Newton–bisection per breadcrumb (no CPU↔GPU sync inside loops), and a GPU argsort for the ERL ranking. It matches the app to 1e-12. Curves are grouped by dot count and batched `(batch_size x (n_sim + 1))` on GPU. An A100 has native FP64 Tensor Cores (~20× faster than L4 in float64).
- **Result on the full Colab run** (1100 curves × 5 versions, 1999 sims, W = L/6, α = 0.05 medians):
  - **It keeps real features:** nonlinear box coverage **0.81** (was 0.33 for corners), landmark hits **1.00**, precision **0.78–0.81**.
  - **Agreement jumped across the board:** clean disagreement `0.22 → 0.07` (`IoU = 0.90`), 0.5% `0.25 → 0.12`, 2.5% `0.31 → 0.21`; `logistic` `0.50 → 0.19`, `hill` `0.56 → 0.10`, `damped-wave` `0.68 → 0.08`.
  - **Straight lines vs delayed ramps:** at 2.5% noise, pure rising/falling lines drop from 74% raw strip to **0.00 median disagreement** (10% false alarms at α = 0.05), while delayed ramps (which have a real hinge) are **93–100% caught**.

## 8. Scorecard so far

First full Colab runs (1100 curves), corner strip:

| | clean dots | 0.5% noise | 2.5% noise | 4.5% noise |
|---|---|---|---|---|
| v1 heat strip ≠ truth | 0.34 | 0.33 | 0.36 | 0.38 |
| v2 corners ≠ truth | **0.21** | 0.28 | 0.39 | 0.44 |
| v2 corners + noise test (α = 0.05) ≠ truth | 0.22 | 0.25 | **0.31** | **0.31** |
| swing correlation with truth | 0.99 | 0.98 | 0.95 | 0.93 |
| speed correlation with truth | 0.82 | 0.59 | 0.40 | 0.33 |

Ruler strip (v3, W = L/6), full Colab run (1100 curves × 5 versions, 1999 sims, medians):

| | clean dots | 0.5% noise | 2.5% noise | 4.5% noise |
|---|---|---|---|---|
| raw ruler strip ≠ truth | **0.07** | 0.14 | 0.22 | 0.26 |
| tested strip (α = 0.05) ≠ truth | **0.07** | **0.12** | **0.21** | **0.28** |
| hot IoU vs truth | **0.90** | 0.82 | 0.74 | 0.72 |
| truth-box coverage (nonlinear) | 0.72 | 0.80 | 0.87 | 0.88 |
| ruler correlation with truth | **0.93** | 0.87 | 0.71 | 0.60 |
| swing correlation with truth | **0.98** | 0.96 | 0.94 | 0.93 |
| speed correlation with truth | 0.76 | 0.59 | 0.45 | **0.42** |

**Caveats:**

- **Coverage of the generator's boxes:** even on the *true* curve, |bend| > 1 corners cover only **33%** of the generator's true feature boxes; the ruler strip covers **81%**. Those single-curve boxes cover the whole curve in half the recipes, so lift-normalized metrics are also reported.
- **The ruler strip is deliberately wide:** it frames a whole feature episode (a full S-transition, an entire arch), with a median hot fraction of ~0.70 on true curves.
- **What "≠ truth" means:** the share of the time axis where the version and the truth disagree about hot/not hot. A definition that marks everything or nothing can game this on one subset, which is why pure straight lines and lift metrics are tracked separately.
- **Gompertz has since been removed** (10 canonical shape types going forward).

## 9. Open questions (what we'd love opinions on)

1. **Is the ruler strip the right definition of a feature?** It replaced |bend| > 1 (see 7.3). Known open points:
   - it is on/off, with no strength per feature;
   - the cut is fixed at the 45° arch scale, so a very gentle feature under heavy noise can still hide;
   - it marks the whole episode, not a peak, so "where exactly is the knee" is only as sharp as the episode's edges.

   Still-open candidates:
   - **Persistence of the ruler profile.** Every bulge gets a score for how far it stands above the valley separating it from its neighbours, and owns the stretch out to those valleys. That gives isolated segments with a strength, no threshold. **Current favourite for a strength measure.**
   - **Lobes between inflections:** cut where the bend changes sign, and score each lobe by its total turn. A single-lobe curve (sqrt) can't locate its knee this way.
   - **Curvature scale space** (Mokhtarian & Mackworth, [IEEE PAMI 1992](https://www.cs.ubc.ca/~mack/Publications/b2hd-IEEE-PAMI92.html)): features are what survives smoothing. Shaky on 6–25 dots.
2. **How do we score a definition without gaming it?** "Clean agrees with truth" rewards stability, not meaning. The proposal is to score each definition on the *true* curve against the recipes' known landmarks (peak time, knee) and regime transitions, and use clean/noisy only for stability.
3. **The noise test's statistic.** Solved for now: the 0th-derivative multiscale ruler (positions only, noise ~σ) replaced pointwise bend (~σ/h²), and it is studentized against the pooled null rows. A segment-level total-turn statistic (∫κ ds, noise ~σ/h) is still a reasonable alternative to compare against.
4. **The "linear" recipes aren't a pure null.** Addressed in the eval: pure rising/falling lines and delayed ramps are now scored separately (delayed ramps have a real hinge, so their hit rate is a power measurement, not a false alarm).
5. **σ̂ quality.** The estimator runs low at higher noise (around 0.02 on 4.5% data), which causes false features. It was rewritten as a leverage-chosen local polynomial pseudo-residual MAD estimator; the floor is gone but the high-noise behaviour still deserves a check.
6. **Midpoint refinement, C¹ pens, `heat`, `scale_bend`, and `detect_smoothness_class`:** removed completely as fossils (`savant` cleanup, 2026-12-07).
7. **Data sparsity is a ceiling.** In one case the true knee sat between 0.5 and 0.77 on the time axis, with zero dots between 0.37 and 1. No definition can find it, and the score should probably not punish that.

## 10. Code map

| Piece | Where |
|---|---|
| normalization, replicates | `src/retrofit/io/contract.py` (`build_trace`) |
| noise estimate, Whittaker guide, adaptive RDP + Schwarz BIC cubic B-spline | `src/retrofit/curve/pen.py` (`estimate_noise`, `whittaker_smoother`, `fit_adaptive_bspline`) |
| banking, arc-length lenses | `src/retrofit/curve/geometry.py` (`talbot_aspect`) |
| exact geometry, ride, cars, ruler strip | `src/retrofit/curve/ride.py` (`ExactPath`, `ride_path`, `Ride`, `ruler_profile_on_grid`) |
| wiring it together (single spline build) | `src/retrofit/curve/builder.py` (`build_curve`) |
| noise test (batched torch ERL) | `src/retrofit/curve/significance.py` (`corner_test_many`, `erl_envelope_torch`) |
| accuracy evaluation | `src/retrofit/eval/ride_accuracy.py`, `notebooks/ride_accuracy_colab.ipynb` |
| decision log | `docs/training_design_notes.md` |
