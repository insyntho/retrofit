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

**What it is:** a parametric cubic B-spline (x(q), y(q)), q ∈ [0, 1], in the banked frame. It is built by `schoenberg_bspline_path` (`src/retrofit/curve/pen.py`).

**We never work on the dots themselves.** Everything downstream - banking, the ride, the readings, the ruler strip, the noise test - is computed on this string, i.e. on the path the builder constructs from the dots. The dots enter only as the string's control data and through the noise estimate σ̂. Even the `truth` version of the accuracy eval is a string: the same builder run on 128 dense samples of the true curve, not the analytic curve.

**Construction, exactly:**

0. **Denoising** (`denoise = True` by default): the dot heights pass through the noise-aware Whittaker smoother (§7.3) before the string is built, and the banking is computed from the denoised dots too. The raw dots are kept in the trace for the noise estimate and for the reported residuals.
1. **No midpoint refinement by default** (`bspline_refine = 0`; the option inserts the midpoint between every pair of neighbouring dots). Refinement put a small curvature ripple at every dot, which the Tracer read as spurious features.
2. **Control points = those points.** The spline does **not** pass through the dots. It follows their polygon, like a Bézier curve follows its handles.
3. **Parameter q** = chord length along the control polygon, normalized to [0, 1].
4. **Knots:** clamped, with the interior knots at the Greville points (each knot is the average of k consecutive chord parameters).
5. **Degree** k = 3.

This is the Schoenberg **variation-diminishing** spline construction (each coefficient is a data value at a Greville point). See [Gonska, Woźnicka & Zeilfelder](https://www.math.ubbcluj.ro/~mathjour/fulltext/2010-1/gonska-woznicka-zeilfelder.pdf) for the operator and its linear-reproduction property. On B-spline curves following their control polygon via the convex-hull property, see [Kaishev et al. 2015](https://openaccess.city.ac.uk/id/eprint/12418/1/Kaishev%20et%20al.%20%282015%29%20GeDS.pdf).

**Why this string:**

- **No invented wiggles.** It stays inside the convex hull of the dots and doesn't add peaks the dots don't show. An interpolating spline through 6 noisy dots would overshoot.
- **It never runs backwards in time**, because the control times are strictly increasing.
- **It's exact.** On every knot span each coordinate is a cubic polynomial. Heading, bend and the bend's rate of change come straight from those polynomials, so nothing is ever sampled on a grid.
- **Exact-geometry helper** (`ExactPath` in `src/retrofit/curve/ride.py`): it evaluates any piece at any q. It also finds as exact polynomial roots:
  - every bend extremum (degree 4k − 6 per piece);
  - every point where |bend| crosses a level (degree 6k − 6 per piece).

**The "straightened string":** pull the string from the right end until it's straight. Position along it is **arc length** s (distance travelled). Every strip in this document lives on that axis.

**Known weakness:** with refinement on, the spline puts a small curvature ripple at every dot, which was suspected of inventing small corners. It is off by default now; turning it off halved the number of segments. The remaining weakness is the one shared by every stage below: the string is a fair summary of 6-25 dots, and nothing downstream can recover information the dots never carried.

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
| `heat` | breadcrumb density (§7.1) |
| `hot` / `hot_segments()` / `hot_windows()` | the hot strip (§7.2) as arc-length or time intervals |

Fillet and PCHIP pens (C¹ only, no continuous bend) get no ride.

## 7. The heat-map idea (the owner's) and how it's implemented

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
- **Implementation** (`ride.py`, `ruler_profile_on_grid`): orthogonal Total-Least-Squares (Pearson 1901) RMS residual of straight rulers pushed in from each end (monotone), plus a local hinge ruler. R(s) = max(min(e_left, e_right), e_hinge). The cut is the exact TLS residual of a symmetric 45° arch across the arena diagonal (κ = (π/4)/√2, residual κW²/(12√5), the second Legendre polynomial norm). Positive runs are mapped back to path parameter q on the exact path, and a breadcrumb lands on every edge.
- **The ruler foot W = L/24** is the one scale in the definition, chosen by measurement, not by Chebyshev: a long ruler averages noise away but smears a feature over its whole flank, a short one resolves it while the TLS estimate gets noisier (κ noise ~ σ/W²). On 2 seeds × 50 cases, L/24 beat L/6 on every nonlinear type (4.5% noise disagreement 0.26 → 0.09 median), at the cost of more false strip on pure straight lines (0.62 → 0.87); L/6 is the Chebyshev upper bound (a line has m = 2 parameters, m + 1 = 3 alternation spans), not an optimum.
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
- **Compute:** the whole pipeline is re-implemented batched in torch float64 (`significance.py`): Talbot banking, Schoenberg knots, de Boor, a fixed-step safeguarded Newton–bisection per breadcrumb (no CPU↔GPU sync inside loops), and a GPU argsort for the ERL ranking. It matches the app to 1e-12. Curves are grouped by dot count and 32 curves x (n_sim + 1) rows run at once. Measured on 8 CPU cores: 165 curves x 199 simulations in 5 s (~30 ms per curve; ~0.3 s at 1999). The L4 does float64 at 1/64 of float32, so an A100 is much faster, but this is already minutes, not hours.
- **Result on the 33-case dry run** (3 curves per type, seed 8888, 199 sims, α = 0.05 medians):
  - **It keeps real features.** Box coverage on the truth ride is **0.84** (was 0.33 for corners); landmark hits 1.00.
  - **More dots now help instead of hurting.** Strip disagreement at 4.5% noise: 6–9 dots 0.36, 20–25 dots **0.00**.
  - **Straight lines stay clean.** Pure rising/falling lines: 0% false alarms clean, 50% at 4.5% noise; delayed ramps (a real hinge): 100% caught.
  - **Still the weak spot:** at 4.5% noise the tested strip disagrees with the truth on 0.27 of the length, and the speed reading correlates at only 0.50.

## 8. Scorecard so far

First full Colab runs (1100 curves), corner strip:

| | clean dots | 0.5% noise | 2.5% noise | 4.5% noise |
|---|---|---|---|---|
| v1 heat strip ≠ truth | 0.34 | 0.33 | 0.36 | 0.38 |
| v2 corners ≠ truth | **0.21** | 0.28 | 0.39 | 0.44 |
| v2 corners + noise test (α = 0.05) ≠ truth | 0.22 | 0.25 | **0.31** | **0.31** |
| swing correlation with truth | 0.99 | 0.98 | 0.95 | 0.93 |
| speed correlation with truth | 0.82 | 0.59 | 0.40 | 0.33 |

Ruler strip (v3), 150-ride dry run (seed 8888, 3 curves per type, 199 sims, medians):

| | clean dots | 0.5% noise | 2.5% noise | 4.5% noise |
|---|---|---|---|---|
| raw ruler strip ≠ truth | **0.03** | 0.09 | 0.09 | 0.10 |
| tested strip (α = 0.05) ≠ truth | 0.03 | 0.09 | 0.09 | **0.12** |
| hot IoU vs truth | 0.97 | 0.91 | 0.91 | 0.90 |
| truth-box coverage (nonlinear) | 0.90 | 0.95 | 0.96 | 0.96 |
| swing correlation with truth | 0.99 | 0.97 | 0.94 | 0.94 |
| speed correlation with truth | 0.82 | 0.67 | 0.37 | **0.34** |

Before the ruler foot went from L/6 to L/24 the same run gave raw disagreement 0.05 / 0.15 / 0.24 / 0.20 and IoU 0.93 / 0.80 / 0.76 / 0.80.

**Caveats:**

- **Coverage of the generator's boxes:** even on the *true* curve, |bend| > 1 corners cover only **33%** of the generator's true feature boxes; the ruler strip covers **84%**. Those boxes are crude: they cover the whole curve in half the recipes.
- **The ruler strip is deliberately wide:** it frames a whole feature episode (a full S-transition, an entire arch), with a median hot fraction of ~0.7 even on true curves. Precision against the generator's boxes is ~0.85, coverage is not the problem.
- **What "≠ truth" means:** the share of the time axis where the version and the truth disagree about hot/not hot. A definition that never marks anything would score a perfect 0 here.
- **The v3 row is a 33-case dry run**, not the full 1100-case Colab run yet; treat its numbers as a preview.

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
6. **Midpoint refinement:** dropped by default (`bspline_refine = 0`) after it added a ripple at every dot. The option is still there.
7. **Smoothness classifier:** `detect_smoothness_class` still has hardcoded thresholds tuned for the old 1×1 frame.
8. **Data sparsity is a ceiling.** In one case the true knee sat between 0.5 and 0.77 on the time axis, with zero dots between 0.37 and 1. No definition can find it, and the score should probably not punish that.

## 10. Code map

| Piece | Where |
|---|---|
| normalization, replicates | `src/retrofit/io/contract.py` (`build_trace`) |
| noise estimate, string (pens) | `src/retrofit/curve/pen.py` |
| banking | `src/retrofit/curve/geometry.py` (`talbot_aspect`) |
| exact geometry, ride, cars, heat, ruler | `src/retrofit/curve/ride.py` (`ExactPath`, `ride_path`, `Ride`) |
| wiring it together | `src/retrofit/curve/builder.py` (`build_curve`) |
| noise test (batched torch) | `src/retrofit/curve/significance.py` (`corner_test_many`, `erl_envelope_torch`) |
| accuracy evaluation | `src/retrofit/eval/ride_accuracy.py`, `notebooks/ride_accuracy_colab.ipynb` |
| decision log | `docs/training_design_notes.md` |
