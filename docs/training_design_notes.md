# Training Design Notes

Decisions and open proposals from design conversations, saved so they don't live only in chat.
Status tags: **Decision** (the project owner decided it), **Proposal** (open), **Open question**.

---

## 1. Three-stage curriculum (Decision, 2026-12-06)

Teach the model the way you teach a person: ideal examples first, then increasing realism.

| Stage | What the model sees | What it learns |
|---|---|---|
| 1. Ideal | The true curve (analytic or solver output, treated as a continuous curve) with the generator's boxes | What each Type *is*, on perfect shapes |
| 2. Reconstructed, clean | 5–25 points sampled at random from the true curve, **no noise**, rebuilt with the app's own pipeline (straight lines, then rounding), with boxes fitted to that reconstruction | How the app's own reconstruction differs from the truth |
| 3. Reconstructed, noisy | Same as stage 2, with noise added to the sampled points | Real conditions |

- In stages 2 and 3 the true curve and its boxes stay available as the training target, so the model learns how the reconstruction differs from the truth.
- The gap between the true-curve boxes and the reconstruction boxes is itself information: it marks evidence lost to sampling.
- The curve parameters (`PARAMETER_GLOSSARY` in `src/retrofit/curve/builder.py`) are computed on both curves. Any parameter whose reconstructed value does not track its true value is a candidate for removal.

**Literature.**
- This is *curriculum learning*: Bengio, Louradour, Collobert & Weston, "Curriculum Learning", ICML 2009, DOI 10.1145/1553374.1553380 ([record](https://mlanthology.org/icml/2009/bengio2009icml-curriculum)).
- **Risk:** training on stages one after another can make a network forget the earlier stage (catastrophic interference; McCloskey & Cohen 1989, Ratcliff 1990; [overview](https://en.wikipedia.org/wiki/Catastrophic_interference)).
- **Standard remedy:** *rehearsal*, i.e. keep retraining on earlier material while new material comes in (Robins 1995). For us: keep a share of stage-1 and stage-2 examples mixed into later stages.

## 2. Tracer and curve representation (owner's proposals, 2026-12-06)

- **Tracer overshoot (Proposal).** The tracer should be allowed to overshoot slightly. The current pen refuses to invent peaks beyond the sampled points (`curve_geometry_reference.md` §3).
  - Stage 2 makes the allowance measurable instead of guessed: compare how far true curves actually go past the reconstruction from their own sampled points.
- **Track the two acceleration vectors (Proposal).** Instead of tracking deviations, track changes in the train's two acceleration components:
  - tangential: $a_T = dv/dt$, the change in speed;
  - normal: $a_N = \kappa v^2$, the change in direction (centripetal).
  - Standard decomposition: [LibreTexts 13.5](https://math.libretexts.org/Courses/University_of_California_Davis/UCD_Mat_21D%3A_Vector_Analysis/Vector-Valued_Functions_and_Motion_in_Space/13.5%3A_Tangential_and_Normal_Components_of_Acceleration).
  - The code already has `braking` (tangential) and `side-force` (normal), plus `side-jerk` (rate of change of the normal component). There is no matching rate of change for the tangential component yet.
- **No pen ghosts (Decision, 2026-12-06).** "We need to see what changes if we run the Tracer at different speeds. Making multiple Paths is not beneficial when we have real data. It brings nothing."
  - The pen ghosts were introduced in commit `eb47e95` (author "Antigravity", 2026-12-05). They are not a project decision. They rebuild the path with 8 builder settings (`_PEN_SPECS` in `src/retrofit/curve/ghosts.py`: B-spline, fillet, PCHIP), each at 3 Tracer side-force limits (`_SIDE_FORCE_LEVELS`).
  - What replaces them: **one path, with the Tracer run at several speed settings.**
  - In the current code, the speed settings change only the Tracer channels (`speed`, `braking`, `side-force`, `side-jerk`). The path's shape channels (`height`, `slope`, `bend`, log lens) are computed before the Tracer runs and are unaffected.
  - **Open question:** data ghosts (noise-jittered copies) and leave-one-out also rebuild multiple paths. Under this decision they go too, and stage 3 of the curriculum covers noise variation instead. Confirm.
  - **Open question:** the default path builder is a cubic B-spline (`CurveConfig.pen`). "Straight lines, then rounding" matches `fillet_path` (polyline with rounded corners). Choose one builder.

## 3. Human-drawn boxes (Decision, 2026-12-06)

- Three people will draw their own graphs and boxes, giving a "human learning vector".
- **Known bias:** humans tend to draw much larger boxes than needed.
- **Proposal:** store human boxes per annotator and keep them separate from generator boxes, so the size difference can be measured rather than averaged away.

## 4. Architecture discussion with a colleague (saved from chat, 2026-12-05)

**Pipeline:** (Generator + Expert) per Type → Type + Box → assemble → Radau + AICc verification.

**Strengths noted:**
- Typed output (Type + box) rather than equation text, so the model cannot hallucinate an equation.
- Composition of several features on one curve.
- Each Expert is an independent small network on a shared `Path` input.

**Traps noted:**

1. **INVALID stream content.**
   - Each Expert needs hard negatives drawn from all other Types' generators, plus junk and discontinuities.
   - Positives must include embedded features inside larger composite curves, so the Expert learns to frame the feature rather than always predicting the full span.
2. **Type granularity.**
   - *Option A:* Experts per shape family (sigmoid, saturating, decay, pulse, wave, drift). The assembler expands a family into its ODEs and lets Radau + AICc choose.
   - *Option B:* one Expert per ODE, with siblings allowed to fire together.
   - **Open question:** which one.
3. **Initial guesses.** Experts could output structural landmarks inside the box (inflection, half-max, peak, frequency) as `theta0` hints for the fitter. Currently Hill and DampedWave start from hand-coded guesses with `max_nfev=30`.

**Open question:** should INVALID be a plain rejection score, or carry diagnostic tags (`TOO_NOISY`, `DISCONTINUITY_SPLIT`, `UNEXPLAINED_RESIDUAL`)?

The geometry half of that conversation (five lenses, train kinematics, smoothness classes) is already in `curve_geometry_reference.md`.

## 5. Physical Tracer: one ride, three orientations (owner's proposal, 2026-12-06)

**Decisions:** no pen ghosts, no data ghosts, no speed sweeps. Treat the path as a string and ride it once with a point tracer, read from three orientations:
- **train:** the curve lies flat, the car steers and sways;
- **roller coaster:** the curve stands up, the car rides on top;
- **cable car / inverted coaster:** the car hangs underneath.

~~Idealized sway only: no wobble after a bend.~~ **Corrected 2026-12-09.** That line misread the owner. Edy, verbatim:

> the idealized sway, WHEN I EXPLAINED IT, was, and i quote myself "don't let it wobble forever. ammortize it"

> gondola is like. if a gondola, which is a carriage+string+cabin does funky stuff, the cabin wobbles. that wobble keeps going until it calms down. basically think of it like a spectrogram for a bird singing. quiet is quiet. then it starts big just at a turn.

So the cabin rings after a bend and the ring decays. See §5.1 and `lib/curve/ride.py`.

**Orientation in space (Decision, 2026-12-06).** The drawn curve lies in the X–Y plane (x = time, y = height). Each view is that curve rotated 90° in space, so gravity points a different way:

| View | Vehicle | Where it rides | Gravity |
|---|---|---|---|
| Front | Train | *on* the line | along Z, perpendicular to the drawing |
| Top | Roller coaster | on *top* of the line | along −Y |
| Bottom | Cable car | *below* the line, hanging | along −Y |

The front view's gravity is perpendicular to the top view's gravity.

**One speed for all three (Decision, 2026-12-06).** The speed is the ideal-train profile from `curve_geometry_reference.md` Lens 1:
- cruise on straights;
- slow for bends so the side load $v^2|\kappa|$ stays under a cap;
- brake before bends and accelerate out of them.

All loads are in units of g and capped below g.

- **Default caps: 0.1 g.** This is the steady lateral comfort level cited for passenger rail ([FRA cant-deficiency tests](https://railroads.dot.gov/sites/fra.dot.gov/files/fra_net/14677/Northeast%20Corridor%20Cant%20Deficiency%20Tests%20for%20the%20Evaluation%20of%20Passenger%20Comfort%20in%20Curves.pdf), [tilt-train patent](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6397129)).
- **The cable car cannot loop.**
  - *Derived:* with total vehicle acceleration $|a| < g$, the felt force $a - g$ stays within $\arcsin(|a|/g)$ of straight down, so the hanging car cannot loop.
  - `run_tracer` refuses caps that break this.
- **Superseded:** the energy-conserving coaster speed below (first draft of this section). With $g = 1$ in normalized units it had no corner limit and produced side loads of tens of g at sharp bends, which is not physical.

**What the orientations add is gravity.**
- Without gravity, rotating the curve changes nothing. Signed curvature as a function of arc length determines a plane curve up to rigid motion ([fundamental theorem of curves](https://en.wikipedia.org/wiki/Fundamental_theorem_of_curves)).
- With gravity, each orientation points gravity differently relative to the curve.

**One reading for all orientations:** what an accelerometer riding the tracer measures, i.e. specific force (acceleration relative to free fall), expressed in the tracer's own frame ([specific force](https://en.wikipedia.org/wiki/Specific_force), [accelerometer](https://en.wikipedia.org/wiki/Accelerometer)). Acceleration splits into $a_T = dv/dt$ and $a_N = \kappa v^2$ (§2).

**Train (gravity perpendicular to the curve's plane):**
- Speed does not depend on height.
- Ideal sway angle: $\tan\varphi = v^2\kappa/g$.
- The centre-of-mass height cancels in the torque balance, so the idealized sway needs no car height ([Illinois Q&A](https://van.physics.illinois.edu/ask/listing/14948), [arXiv:1611.03857](https://arxiv.org/pdf/1611.03857)).
- Height only matters for dynamic lean (wobble), which is out of scope.

**Roller coaster (gravity in the curve's plane):**
- Speed comes from energy conservation, $v = \sqrt{v_0^2 + 2g(h_0 - h)}$, frictionless ([UT Austin notes](https://farside.ph.utexas.edu/teaching/301/lectures/node67.html)). It slows climbing to peaks and speeds through valleys.
- Felt weight: $g - v^2/r$ over a crest, $g + v^2/r$ in a dip ([EIU vertical circles](https://www.ux1.eiu.edu/~addavis/1150-05/06Applications/vert.html), [Wikipedia](https://en.wikipedia.com/wiki/Physics_of_roller_coasters)).
- This couples height, slope and curvature into one reading.
- The only free choice left is the starting energy, which must be enough to crest the highest point.

**Cable car vs coaster:**
- With a point tracer on the same track, under the same gravity and at the same speed, the accelerometer reading is identical. Only the direction of the track's force flips (pushing vs holding). So it is a sign flip of the coaster, not new data.
- With a car height $d$, the centre of mass rides a parallel curve with curvature $\kappa/(1+\kappa d)$ ([Parallel curve](https://en.wikipedia.org/wiki/Parallel_curve), [MIT hyperbook](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node220.html)). That is still a function of the same $\kappa$.
- **Open question:** did "upside down" mean the car hanging under the same curve, or the curve itself flipped ($u \to -u$)?
  - Flipping the curve does change the coaster's data: energy then slows the car at former troughs instead of peaks.

**Scope note:** these readings re-express the same curve so that features become easy to read, the same role as the lenses in `curve_geometry_reference.md`. They do not add measurement information.

### 5.1 Where the wobble goes (2026-12-06)

**Recommendation:** give height (a hanging pendulum) to the **cable car**, not to a car standing on top of the train or coaster.

- **Standing on top is unstable.** A car standing on top with height is an inverted pendulum, which is unstable without control ([Inverted pendulum](https://en.wikipedia.org/wiki/Inverted_pendulum)). Making it wobble instead of fall over needs an invented suspension spring.
- **Hanging is stable.** A hanging pendulum is stable, and gravity alone is the restoring force.

**What the cable-car pendulum feels:**
- It hangs along the felt force, $\mathbf{g}_{\text{eff}} = \mathbf{g} - \mathbf{a}$, and swings around it with $\omega_0 = \sqrt{g_{\text{eff}}/L}$ ([USP solution sheet](https://www.ifsc.usp.br/~strontium/Publication/Scripts/Exercises/ClassicalMechanics/Sol_CM_Vibrations_AcceleratedPendulum01.pdf), [Physics Forums](https://physicsforums.com/threads/simple-pendulum-does-the-period-change-in-a-horizontally-accelerating-frame.208741)).
- Specific force is the non-gravitational force per unit mass ([Specific force](https://en.wikipedia.org/wiki/Specific_force)).
- **Derived, not sourced:** on a frictionless energy-driven track, the only non-gravitational force is the track's normal force. So the felt force is always perpendicular to the track, and the pendulum's rest position is perpendicular to the track. It is pushed whenever the track's direction turns, i.e. at rate $\kappa v$. Its rest-frequency follows the felt weight ($g\cos\theta + v^2\kappa$ form).

**Why the cable car rather than the train:**
- **Train:** gravity is perpendicular to the curve's plane. A pendulum hung in the train swings sideways around $\tan\varphi = v^2\kappa/g$ (the ideal sway). It is driven by curvature only, and the train's speed does not depend on height.
- **Cable car:** gravity is in the plane. The pendulum rides the energy-driven speed, so its wobble carries height, slope and curvature together.

**Honest cost: two constants.**
- $L$ sets the time scale the wobble resonates with: one scale, not all scales.
- Damping sets how long the wobble rings after a bend. The "wobble died down → straight stretch" reading needs damping.

## 6. Scale: where the Tracer's numbers come from (2026-12-06)

### 6.1 Normalization (colleague's note, saved verbatim in substance)

- **Zero-preserving normalization.** $\tau = (t - t_0)/\Delta t \in [0,1]$ and $u = y / y_{\max}$.
  - This gives every curve one canonical geometric arena.
  - It keeps $u = 0$ as true biological zero, so ratios and $\ln u$ stay valid.
- **Never min–max on height.** $(y - \min)/(\max - \min)$ destroys true zero. A 5 % drift (10 → 9.5) gets stretched to 1 → 0, faking 100 % depletion.
- **Lower-left $(0,0)$ origin.** Positive slope means rising concentration, $\kappa < 0$ means a concave-down peak, and phase-loop orientation stays consistent.
- **Buckingham Π.** Scaling out $T$ and $Y_{\max}$ collapses 3-parameter kinetic laws onto points (Logistic, Gompertz) or 1-D families (Michaelis–Menten indexed by $\beta = y_0/K$).
- **Status in code:** `build_trace` (`src/retrofit/io/contract.py`) already does exactly this (`y_scale = y_max`, `tau` by span). The normalization is correct.

### 6.2 Why the first physical Tracer was wrong (2026-12-06)

- It set $g = 1$ and a speed of 1 in arena units, with no corner limit. That is a made-up scale.
- It produced side loads of tens of g at sharp peaks, and the cable car looped. Both are physically impossible, because real vehicles brake for curves.
- The follow-up "cap every load at 0.1 g" was a second made-up number. **Rejected.**

### 6.3 Rigorous replacement (Proposal)

- **Ratios only.** By Buckingham Π ([Wikipedia](https://en.wikipedia.org/wiki/Buckingham_pi_theorem)), the speed profile depends only on ratios of lengths. The relevant ratio is bend radius vs. the tightest radius the vehicle takes at full speed.
- **One grip budget (friction circle).**
  - Braking and cornering share a single limit: total acceleration $\le \mu g$ ([Kamm circle](https://kfz-tech.de/Engl/Biblio/Fahrwerk/KammscherKreis.htm)).
  - So there is no separate braking constant. The Tracer sees the whole road and brakes as late as the budget allows.
- **The length scale comes from the data (sagitta).**
  - A bend of radius $R$ over a dot gap $c$ bulges $c^2/(8R)$ ([Sagitta](https://en.wikipedia.org/wiki/Sagitta_(geometry))).
  - If that bulge is below the noise $\sigma$, the data cannot tell the bend from noise.
  - So the tightest bend the data supports is $R_{\text{data}} \approx c^2/(8\sigma)$, in arena units. It is different for every dataset, and nothing is typed in.
  - The Tracer takes $R_{\text{data}}$ at full speed and brakes for anything sharper.

**Open questions:**
- $\mu$ (grip vs gravity) is the one number the data does not fix.
- The cable car's string length and damping also set a time scale.

### 6.4 What the math says about the three open numbers (2026-12-06)

**μ (grip vs gravity): divides out.**
- Real trains and cable cars ride gently. Passenger rail keeps steady lateral load around 0.1 g (§6 sources).
- In that regime the cabin's pendulum equation linearizes ($\sin\theta \approx \theta$; valid to roughly 6–20°, [UT Austin](https://farside.ph.utexas.edu/teaching/315/Waveshtml/node7.html)).
- Every bend-related reading then scales linearly with μ. Report readings as a fraction of grip and μ disappears.
- **Derived:** the train's sway, $\arctan(v^2\kappa/g)$, and the coaster's felt weight, $v^2\kappa + g\cos\theta$, are pointwise functions of channels the model already has (bend, speed, heading). Only the cable car, which has memory, gives a reading that is not a pointwise function of existing channels.

**Damping: ~~$\zeta = 1/\sqrt2$~~ (superseded 2026-12-09, see below).**
- This is the maximally flat (Butterworth) second-order response ([McGill](https://cim.mcgill.ca/~boulet/304-303B/1999/L30.pdf), [MIT 2.161](https://ocw.mit.edu/courses/2-161-signal-processing-continuous-and-discrete-fall-2008/01a02bd64301037fa5b04e826e238b5a_lpfdesign.pdf)).
- It is the standard choice for measuring instruments: accelerometers are designed at 0.6–0.8, with 0.707 preferred ([studfile excerpt](https://studfile.net/preview/959334/page:2/)).
- It gives a small overshoot that dies out quickly.
- **Superseded 2026-12-09.** Butterworth is the right damping for a *measuring instrument* that should not ring. The gondola is supposed to ring ("don't let it wobble forever. ammortize it"). The cabin now uses logarithmic decrement 1 (amplitude drops by e per damped period), $\zeta = 1/\sqrt{1+4\pi^2} \approx 0.157$, and rides at the coaster's energy speed as §5.1 designed.

**String length: the cutoff sits at the data's finest supported bend.**
- With $\zeta = 1/\sqrt2$, the cabin passes everything slower than $\omega_0$ undistorted and suppresses anything faster.
- Set $\omega_0 = v/R_{\min}$, with $R_{\min} = \min_i c_i^2/(8\sigma)$, the tightest bend the dots support (sagitta, §6.3).
- **Not "median gap":** pseudo-Nyquist rules from median or minimum spacing are not valid limits for irregular sampling ([VanderPlas 2017](https://arxiv.org/pdf/1703.09824)).

**What remains is a statistical choice, not physics.** How many σ a bulge must exceed to count as real is a significance level. Tie it to the same confidence the box labels use, so it is one global setting for the project.

### 6.5 Built (Decision, 2026-12-06)

**One length: the arena unit.** It is the only length that exists in all three curriculum stages and on every curve. The dot gap and noise scales do not exist for stage-1 ideal curves.

**Correction to §6.3.** The sagitta scale $c^2/(8\sigma)$ is the *gentlest* bend the noise lets you tell from straight, not the sharpest supported one. The sharpest bend dots can show is about half the gap (a chord is never longer than the diameter).

**Speed: one profile for all views.**
- It is a quasi-steady-state point-mass speed profile with a friction circle: forward and backward sweeps around each apex, the standard lap-time method ([Massaro & Limebeer review](https://research.unipd.it/bitstream/11577/3389257/5/2021%20-%20Minimum-lap-time%20optimization%20and%20simulation%20PP.pdf), [Rossi et al. 2020](https://www.mdpi.com/2076-3417/10/4/1498/html)).
- Speed is in cruise units, so the grip budget is cruise² / arena unit = 1.
- Bends wider than the arena unit are taken at full speed. Sharper bends are taken at $v = \sqrt{1/|\kappa|}$.
- Braking and cornering share the budget, $a_T^2 + a_N^2 \le 1$. Each sweep step enforces it at both ends of the step, and a test checks it at every point.

**Readings (fractions of grip; μ divides out):**
- **Front / train:** `braking`, `brake-jerk`, `side-force`, `side-jerk`. Linearized sway is proportional to `side-force`, so it is not a separate channel.
- **Top / roller coaster:** no separate channel. Its felt load is $\cos\theta + \mu \cdot$ side load, a pointwise mix of `heading` and `side-force`. Recombining them would reintroduce μ.
- **Bottom / cable car:** `swing`, the wobble of a linear (small-angle) hanging cabin around its quasi-static lean. It is driven by the carriage's horizontal acceleration, with damping $1/\sqrt2$ and natural frequency equal to the heading rate of a one-unit bend at cruise.

**Removed:** g = 1, the 0.1 caps, the "refuse at or above 1 g" check, and every Tracer field in `CurveConfig`. The Tracer has no free constants. The only fixed values left are the unit choices and $1/\sqrt2$.

**Tests:**
- friction circle at every point;
- no speed above cruise;
- sharp bends taken below cruise;
- flat line gives full speed, zero loads and zero wobble;
- the same data in hours/mg and seconds/µg gives an identical ride.

## 7. Grid-free Tracer and the heat strip (Decision, 2026-12-06)

The stress test on R's Theoph and Indometh (section 6.5) showed the grid Tracer's readings changed with grid resolution. The owner's direction: no grids, treat the curve as an analog signal, let a step controller decide where to look, and read its breadcrumbs as a heat map.

**Built** (`src/retrofit/curve/ride.py`):

- **Exact geometry.** The Tracer rides the builder's B-spline itself (`schoenberg_bspline_path(..., return_splines=True)`). Heading, bend and d(bend)/dq come from the spline's own polynomial pieces. Nothing is sampled.
- **Adaptive ride.**
  - Method and controller: a Bogacki–Shampine 3(2) pair (the coefficients in `scipy.integrate.RK23`) with the explicit Gustafsson step controller. Constants k1 = 0.367, k2 = 0.268, safety 0.9, step ratio in [0.1, 5]; see Gustafsson 1991, *ACM TOMS*, and Fekete, Conde & Shadid, [arXiv:1806.08693](https://arxiv.org/abs/1806.08693), sec. 3.1.
  - Starting step: Hairer, Nørsett & Wanner I, p. 169.
- **Kinks are landed on, not stepped over.** The ride is a hybrid system: each speed pass is free, at cruise, or at a corner limit, with one smooth formula per mode.
  - Known kinks are found in advance and landed on exactly: spline knots, and bend extrema (roots of an exact polynomial per piece).
  - Mode switches are located by bisection on the step, landed on, and the stepper restarts there.
  - Without this, the controller crawled into every kink. That gave fake heat of up to 10^6 that grew as the tolerance tightened.
- **Speed.** The braking pass runs backwards in q (not in r = 1 − q: rounding in 1 − (1 − knot) landed it on the wrong spline piece). The forward ride takes the slower pass.
  - A pass pinned to the corner limit cannot change speed: the whole grip budget is lateral there. So on a tie the free pass wins, and the friction circle holds at every crumb.
- **Readings per breadcrumb:** distance, time, height, heading, bend, speed, braking a_T, side force a_N, cable-car `swing` (now the cabin's angle itself), ride time.
- **Heat** = breadcrumbs per unit arc length that the controller asks for: 1 / (h_opt · ds/dq), scaled to a length-weighted mean of 1. This is the equidistribution density of adaptive meshing (Huang & Russell; Budd, Huang & Russell, [Acta Numerica 2009](https://people.bath.ac.uk/mascjb/Papers09/acta.pdf)).
- **C1 pens have no ride.** Fillet and PCHIP have no continuous bend, so `Curve.ride` is `None` for them.

**The heat strip (owner, 2026-12-06).** The heat is not a 2-D image. Pull the string straight from the right end, so arc length becomes one axis. The heat is then a 1-D strip along it:

```
------===---------=------======------
----|--===---|----|--=---|---======---|---
```

`=` is where the controller had to work hard (bend, braking, sway changing fast). Those stretches are isolated as segments. The model never sees a picture of the curve: it sees the geometry measured inside each segment `|--===---|`. The bend direction is already in the data, and the strip frames where to look.

**Checked (light, all 12 Theoph and 6 Indometh subjects, tolerance 1e-6 vs 1e-8):**

- no crash, and grip load ≤ 1 everywhere;
- minimum speed identical, because it sits on an exact bend extremum;
- ride time agrees to 4 digits, and swing differs by ≤ 2e-4;
- the above-mean heat strip differs on ≤ 6% of the length, only at segment edges;
- about 0.5 s per subject at 1e-6.

**Open:**

- **The segment rule.** "Heat above its mean (1)" is the obvious, non-arbitrary cut, and the strips above use it. Whether a segment's edges should come from that cut, or from the evidence boxes (T-criterion), is the owner's call.
- **Heat is not fully tolerance-invariant.** The peak heat grows as the tolerance tightens (about 110 → 390 from 1e-5 to 1e-8 on Theoph subject 1). This happens where the friction circle's square root makes the ride itself non-smooth (leaving a corner limit). The strip, the readings and the segment positions don't move, but the peak value does.

## 8. Banking and hot segments (Decision, owner, 2026-12-06)

**Aspect: Talbot arc-length banking.** Talbot, Gerth & Hanrahan, ["Arc Length-Based Aspect Ratio Selection"](https://tableau.com/sites/default/files/2023-01/infovis2011-talbot-arclengthbanking.pdf), IEEE InfoVis 2011, §3.2, eq. 1.

- **How it works.** Squeeze the normalized frame by diag(1/√a, √a). This keeps the area at 1 and the lower-left origin at (0, 0). Choose the a that makes the observed data polyline shortest.
- **Solver.** The search runs in b = log a, as the paper does. The cost is convex in b, so the minimum is the single root of its derivative.
- **Same results as the paper's examples:** a straight line banks to 45°, an ellipse to a circle. The result is also unit-invariant.
- **Where it applies.** Geometry is measured in the banked frame: the built path, length, heading, bend and the Tracer ride. Time and height are still reported in the normalized frame, so windows and boxes keep their meaning.
- **Arena unit.** The arena unit is now the side of the square with the plot's area.
- **Theoph:** a ≈ 0.57–0.68, i.e. about 1.2–1.3 wide by 0.76–0.82 tall. The 1×1 square was squashing time.

**Hot segments: heat above its mean (1).**

- A segment is a stretch of the straightened string where the heat is above 1.
- Its edges sit where the heat crosses 1 between breadcrumbs (linear in arc length).
- Exposed as `Ride.hot_segments()` (arc length) and `Ride.hot_windows()` (normalized time), and in the summary as `heat.segments`.
- The model reads the geometry inside each segment, not a picture.

**Open:** the raw cut also produces slivers. These are pieces a fraction of one controller step long, or one segment split by a single cooler crumb. The rule is applied exactly as chosen; only zero-length pieces are dropped. One option is to keep only stretches (and gaps) at least one controller step long, since the heat can't resolve anything shorter than its own step. That rule is not adopted: it's for the owner to decide.

**Pre-existing heuristic, now fed banked bends.** `detect_smoothness_class` has hardcoded thresholds (0.22, 30, 500, 2500, ...) tuned for the 1×1 frame. It now receives banked bends. It predates this work and breaks the no-constants rule.

## 9. Accuracy against ground truth: Colab notebook (2026-12-06)

`notebooks/ride_accuracy_colab.ipynb` runs `retrofit.eval.ride_accuracy` on Colab.

**Per case.** It draws a true curve from the generator's recipes and rides it as:

- **truth:** 128 dense samples through the same cubic builder, without midpoint refinement;
- **clean:** 6–25 dots, rebuilt by the app (stage 2). The app's trace contract refuses fewer than 6.
- **noisy:** the same dots at noise 0.005, 0.025 and 0.045 of amplitude, the ends and middle of `GeneratorConfig.noise_range` (stage 3).

**Scores.**

- Against the truth ride: strip disagreement, hot IoU, banking ratio, and how well speed, braking, side force, swing and heat track.
- Against the recipe's true boxes:
  - box coverage;
  - landmark hit;
  - precision, counted only where the boxes leave gaps (in about half the recipes the boxes cover the whole curve).
- The owner sends back `ride_accuracy_summary.json`.

**Fixed while building it:**

- **Off-by-one slope in the Hermite dense output.** Every crumb's outgoing slope was stored one crumb late. Between crumbs, the braking limit was wrong by an amount that shrinks with step size, so tolerance tests still passed. On one Gompertz curve it went negative. Covered by a regression test against y' = cos x, run forwards and backwards.
- **Heat measure.** Heat used the controller's next step size. That step is never re-estimated when every step is cut short by a landing (dense knots), so the heat went stale and the strip flickered. Heat is now the equidistribution density err^(1/3)/ds per step. The embedded pair's local error is ~C·h³, so this is ~C^(1/3) whatever the step length. The strip is now identical from tolerance 1e-5 to 1e-8.

**Seen in the dry run, to be measured on Colab:**

- **Midpoint refinement makes a curvature ripple.** Refinement puts a midpoint between every pair of samples. On dense samples that made 84 hot segments on a pulse, against 3 without refinement. On sparse dots it concentrates bend at the dots. That is likely the source of the invented corners (Break 2).
- **The "heat above mean" cut is relative.** A calm, straight curve still gets "hot" stretches, because rounding decides which crumbs sit above 1.
- **End bits.** Truth strips often have short hot bits at both ends.

**Compute (owner, standing rule, 2026-12-06): always optimise for a Colab L4 GPU runtime.** Notebooks ask for L4. Work that can run on the GPU (training, batched tensor maths) goes there. The ride evaluation is step-by-step adaptive integration with events, so it cannot use the GPU. It uses all of the runtime's CPU cores instead: one process per core, forked so the package isn't re-imported, and one BLAS/OpenMP thread per process to avoid oversubscription.

## 10. First Colab results, corners, and the noise test (Decision, owner, 2026-12-06)

**First Colab run (1100 cases, 5500 rides, no failures).**

- **The relative heat cut can't find features.** Clean dots disagreed with the truth strip on 0.34 of the length, and heat correlated with truth at r = 0.20.
- **A straight line still lit up.** Rebuilt from 10 exact dots, a line with a largest bend of 1e-13 had heat from 0.1 to 3.2 and 4 hot segments covering 38% of it. Heat scaled to a mean of 1 ranks rounding noise.
- **More dots made it worse.** 25 dots disagreed 0.38, against 0.35 for 6 dots.
- **Midpoint refinement is not the main cause.** On 21 cases, turning it off halved the segment count but left the disagreement at 0.37–0.38.
- **Speed and swing do track.** Swing correlated at r = 0.99 clean and 0.93 at 4.5% noise; speed at 0.82 clean.

**Decisions (owner):**

- **Hot strip = corners: |bend| > 1.** Grip caps the speed below cruise there (a radius smaller than the arena unit). Picked over "speed < cruise", which smears the braking run-up over most of a logistic or hill curve.
  - On 21 cases the clean strip's disagreement with truth fell from 0.37 to 0.20, and straight lines have no corners.
  - Edges are exact: the real roots of N² = |r'|⁶ per spline piece, where N = x'y'' − y'x''. They are added to the ride's breaks, so a breadcrumb sits on every edge. Heat stays as a reading.
- **Noise test: global ERL envelope, with α swept on Colab** for the owner to pick.
  - **Null:** the least-squares straight line through the dots, plus the app's own σ̂, at the same timestamps and replicate pattern.
  - **Source:** Myllymäki & Mrkvička, *GET*, [arXiv:1911.06583](https://arxiv.org/abs/1911.06583), app. A.1–A.2, eqs. 7–10, checked against the PDF.
  - **Which corners survive:** at level α, a corner survives where its bend beats the one-sided upper envelope. Definition 2.1 (IGI): the data leaves the envelope iff the test rejects.

**Built.**

- **`retrofit.curve.significance`.** It reproduces the app's whole path pipeline batched in torch float64: Talbot banking, refinement, Greville knots, de Boor, and a safeguarded Newton solve for each breadcrumb's parameter. It matches `build_curve` + `ExactPath` to 1e-12.
  - **Workload:** every null simulation of a curve is evaluated at once, on the L4 in the notebook.
  - **Speed:** about 0.1–0.5 s per curve on CPU with 999 simulations.
- **Measured in the data's frame.** The simulations use the data's height scale and banking. Re-normalizing and re-banking each simulation zoomed the frame onto the noise: on a pulse case the nulls' sharpest bend was ~4200 against the real peak's 59, and an obvious peak got p = 1.
- **The notebook** runs rides on every CPU core and the tests on the GPU in the main process, at α ∈ {0.01, 0.025, 0.05, 0.1, 0.2} with 1999 simulations. Straight lines (`linear`) give the false-alarm rate.

**Seen before the run (5 cases, to be measured):**

- **Pointwise bend at stage-3 noise has little power.** At 2.5% noise not even a clear pulse peak passes (p = 0.89). Bend is a second derivative: noise at dot spacing h gives bends of order σ/h², comparable to real corners.
  - If Colab confirms this, the next question is a statistic that integrates over the corner, such as the heading change across it, instead of pointwise bend.
- **σ̂ quality matters.** On some 4.5%-noise cases σ̂ came out around 0.02, which caused false corners. `estimate_noise` also floors σ̂ at 0.002, so the dense truth never passes the test. Truth isn't meant to be tested: its raw corners are the reference.

*Superseded by §11 for the strip definition; the Colab results above stand as the corner-strip baseline.*

## 11. Ruler strip: features from 0th-derivative position, and the multiscale GET test (Proposal, 2026-12-07)

**Why.** "Feature" should mean an episode a straight line cannot explain within the noise, not a pointwise |κ| > 1. Bend is a second derivative: at an S-curve's inflection it is exactly 0 (so the corner rule punched a hole through real transitions), and a gentle wide arch (exp, sqrt, log, Michaelis–Menten) never reaches 1 at all. A 2-mile highway curve is never straight, yet never exceeds |κ| = 1.

**Built.**

- **Ruler profile** (`ride.py`, `ruler_profile_on_grid`): 0th-derivative orthogonal TLS RMS residual of straight rulers pushed in from each end (monotone), plus a local hinge ruler of length W = L/6 (Chebyshev: a line has m = 2 parameters, m + 1 = 3 alternation spans). Cut = exact TLS residual of a symmetric 45° arch across the arena diagonal (κ = (π/4)/√2, κW²/(12√5), P₂ norm): no free constants. Edges are mapped back to path parameter and landed on by the ride.
- **Noise-aware denoising** (`pen.py`, `whittaker_smoother`): min Σ((û − u)/σ)² + (2/π⁴)∫û″² (Whittaker 1923, Reinsch 1967, Wahba 1978). S(a + bτ) = a + bτ exactly, and the same linear S applies to data and nulls, so exchangeability is exact.
- **Noise estimate** (`pen.py`, `estimate_noise`): leave-one-out local polynomial pseudo-residuals (Gasser, Sroka & Jennen-Steinmetz, *Biometrika* 1986), 3-point quadratic vs 2-point linear chosen from timestamp leverage ‖w‖² only, MAD-scaled.
- **Studentized multiscale ruler statistic + batched ERL** (`significance.py`): spans L/6, L/3, 2L/3, L; studentized by the pooled RMS over all n_sim + 1 rows (permutation-invariant, exact finite-sample exchangeability, Myllymäki et al. 2017); one-sided global ERL envelope (GET, arXiv:1911.06583, app. A.2) in pure batched torch float64 with GPU argsort. Fixed-step safeguarded Newton–bisection and 60-step Talbot bisection remove every per-iteration CPU↔GPU sync.
- **Config:** `CurveConfig(bspline_refine=0, denoise=True)`; the `ruler` reading is exposed like the others, and the eval splits pure linear from delayed ramps.

**Measured** (33 cases x 5 versions = 165 rides, seed 8888, 3 per type, 199 sims, 8 CPU cores):

- **Speed:** 2.5 s for all 165 rides (15 ms/ride) and 5 s for 165 tests x 199 sims (~30 ms per curve; ~0.3 s at 1999).
- **Coverage of the generator's boxes on the true curve:** 0.84 (corners: 0.33); landmark hits 1.00; precision 0.82.
- **Strip ≠ truth (median):** raw clean 0.05, 0.5% 0.15, 2.5% 0.24, 4.5% 0.20; tested at α = 0.05: 0.05, 0.12, 0.27, 0.27.
- **Dot count:** more dots now help at every noise level (4.5% noise: 6–9 dots 0.36, 20–25 dots 0.00).
- **False alarms:** pure rising/falling lines 0% (clean and 0.5%), 50% at 2.5–4.5%; delayed ramps 100% caught at every level (they have a real hinge).
- **Still weak:** speed correlation at 4.5% noise is 0.50 (was 0.33 with corners); the strip is deliberately wide (median hot fraction ~0.7 on true curves), and the test is still a global one, so α only enters through p ≤ α.

**Tried and reverted: ruler foot W = L/24 (2026-12-07).** Commit `20926cb` shrunk `_CHEBYSHEV_FOOT_DIV` from `6.0` to `24.0`, which appeared to drop 4.5% strip disagreement from `0.29 → 0.09` (`IoU = 0.90`). Inspecting the end-peeling formula `span_l = min(end_l * h, w_foot_len)` revealed a saturation artifact: past `s = L/24` (96% of the curve), shrinking `w_foot` by 4× leaves `_tls(0, s)` unchanged while dividing the denominator `span_l**2` by `16×`, lowering the effective cut by `16×` (`0.555 → 0.035`). That painted ~91% of every true curve (including `logistic` flat plateaus) and ~87% of noisy pure straight lines hot—trivially inflating overlap on nonlinear single-curve recipes. Reverted to Chebyshev `W = L/6`.

**Tried and kept as reference (not adopted as default): pivotal Student-t null scaling (2026-12-07).** The 10–16% pure-linear false-alarm rate at `α = 0.05` is not curvature-vs-noise unidentifiability (a straight line has zero curvature): it is a `z`-test vs. Student-`t` effect from plugging a noisy small-sample `σ̂` into fixed-`σ` null simulations. Rescaling each null draw `b` by `σ̂_obs / σ̂(Z_b)` (exact pivotal Student-`t` calibration) drops pure-linear false alarms to **0–2%** across all noise levels (`0.5%`, `2.5%`, `4.5%`). However, on 50 paired 10-type cases (`seed=7777`, `α = 0.05`), exact Student-`t` tails reduce nonlinear detection power at 2.5% / 4.5% noise from **96% / 89%** (plug-in MAD, `med_dis = 0.237 / 0.243`) to **76% / 62%** (pivotal trimmed-75% RMS, `med_dis = 0.270 / 0.278`) and **69% / 60%** (pivotal MAD). Because the strip is a proposal Finder feeding downstream `Radau` + `AICc` verification (where false positives on straight lines are cheap and missed nonlinear curves are costly), plug-in MAD remains the default.

**Gompertz removed across the project (2026-12-07).** Dropped from `generator/types.py`, `generator/recipes.py`, `objects/nonlinear.py`, `objects/registry.py`, `objects/__init__.py`, and `labeler/families.py` (now 10 canonical types/objects).

**Tried and rejected (2026-12-07): local per-segment tests as replacements for the global ERL.** Every variant uses the same exact H0 (straight line + σ noise, same timestamps, counts, S, frame) and row exchangeability, so each Monte-Carlo p-value is exact up to resolution:

- position-scanned max of the multiscale F over windows of the segment's length (Kulldorff-style scan);
- position-scanned mean of F (Cramér–von Mises analogue of the max);
- a single straight ruler over the whole segment (the natural interval goodness-of-fit: under H0 the orthogonal RSS is exactly σ²χ²_{n−2}, since the complement of the line space has dimension n − 2);
- multiscale TLS with per-scale null median/MAD standardization and a joint position × scale scan.

Each fixes one failure mode and breaks another: the max scan gives 0% pure-line false alarms at every noise level but drops wide features (0.33 vs 0.28 strip disagreement at 4.5%); the TLS segment had 0% delayed-ramp power at 0.5% noise. The reason is structural: for a segment spanning most of the curve, the null maximum over the same window length is close to the global null maximum, so the multiplicity is inherent and not fixable by the statistic; short windows pay it as well. Keep the global ERL; the raw strip is the workhorse.

**Tried and rejected, literature-backed (2026-12-07).**

- **More efficient scale estimators for σ̂** (Rousseeuw & Croux, JASA 1993: Qn is 82% Gaussian-efficient, Sn 58%, MAD 37%) and **GCV smoothing-spline variance** (Craven & Wahba 1979; Wahba, Ann. Stat. 1985). Over 264 noisy rides, σ̂/σ stays dispersed at 6–25 dots: MAD IQR 0.79–1.97, Qn wider, Sn slightly tighter, GCV median 0.62. Plug-in pure-line false alarms at α = 0.05 stay elevated under all of them (see the pivotal Student-t entry above for the mechanism and power trade-off).
- **Persistence-based strength** (stability: Cohen-Steiner, Edelsbrunner & Harer, DCG 2007; confidence sets: Fasy et al., Ann. Stat. 2014). The superlevel persistence of the ruler profile is dominated by one global arch, for data and null rows alike: after BH calibration, 0 bars per curve survive. Not a usable strength measure.
- **SMUCE scale calibration** (Frick, Munk & Sieling, JRSS-B 2014): giving the multiscale TLS scan its per-scale penalty (the empirical analogue of √(2 log(e n / |I|))) still drops short hinges (0% delayed-ramp power at 0.5%) and does not beat the ERL overall.

- **Hinge-only ruler strip** (local ruler of width L/6 only, instead of max(end rulers, hinge)): tighter (hot fraction 0.52 vs 0.77) but worse on every agreement metric (precision 0.89 vs 0.98, recall 0.83 vs 0.94, truth-box coverage 0.56 vs 0.80). The monotone end rulers carry real signal; the strip is wide because these features are wide.
- **Lift-normalized metrics** (kept): coverage lift over a random strip of the same width is 0.00 at every noise level, landmark lift +0.08 to +0.13, precision lift 0.00–0.04. The generator's single-curve boxes cover a median 92% of the axis, so box-based scores cannot discriminate definitions; the lift columns now say so in the summary.
- **Per-point null rank as strength** (kept): strength = smallest share of null rows below the data at any point of a segment. It saturates at 1/(n_sim+1) for every version, including truth: any real feature is more extreme than every null somewhere. Useful as a continuous weight, not as a discriminator.
- **Wild-bootstrap edge stability** (Wu 1986): rebuild the string from path + Rademacher-signed residuals 8 times. The majority strip is not more accurate (disagreement 0.18 vs 0.14), but the 80% edge interval is 1.07x the segment length on median - the edges are genuinely uncertain at 6-25 dots, which is why edge trimming cannot help.
- **Taut string / TV denoising** (Rudin-Osher-Fatemi; Davies & Kovac 2001) solved through its dual box-constrained QP at lambda = sigma-hat sqrt(2 log n): 12 pieces per curve and knots inside a true box 86% of the time vs 95% chance. Without a proper lambda calibration and a knot-selection rule it fits noise; deferred as a design project, not a drop-in.

**Conclusion:** the remaining error on single-curve benchmarks is the information budget (6-25 dots at up to 4.5% noise), not the test. Next evaluation milestone should include embedded/composite multi-regime curves where naive full-span strips cannot score high by saturation.

## 12. Full A100 baseline (`75cbd45`), adaptive RDP + Schwarz BIC string, prefix/suffix ruler fix, and fossil cleanup (2026-12-07)

**A100 Colab baseline (`75cbd45`, 1,000 cases × 5 versions = 5,000 rides, 1,999 null sims, 0 failures, 2.8 min, 5.9 ms/test):**

- Raw `strip ≠ truth` (medians): `0.07` (clean, IoU `0.90`), `0.14` (0.5%, IoU `0.81`), `0.24` (2.5%, IoU `0.72`), `0.27` (4.5%, IoU `0.70`). Tested (`α = 0.05`): `0.07 / 0.13 / 0.21 / 0.27`; pure-linear false alarms `0% / 14% / 16% / 17%`; delayed-ramp hits `100% / 100% / 100% / 83%`.
- Readings vs truth (`clean / 0.5% / 2.5% / 4.5%`): `swing = 0.98 / 0.96 / 0.93 / 0.93`, `ruler = 0.94 / 0.89 / 0.72 / 0.64`, `speed = 0.78 / 0.62 / 0.47 / 0.41`, `braking = 0.58 / 0.44 / 0.35 / 0.28`, `side_force = 0.80 / 0.63 / 0.44 / 0.43`, `heat = 0.18 / 0.15 / 0.08 / 0.08`.
- **Two bottlenecks exposed by the full JSON:**
  1. **Noisy U-shape in dot count:** clean dots converged monotonically (`0.14 → 0.07 → 0.04 → 0.02` from 5–9 to 20–25 dots), but noisy dots *reversed* at 20–25 dots (`0.24` raw at 0.5% noise, `0.31` at 2.5%), while `hot_fraction` inflated from `0.65` (clean) to `0.88` (2.5–4.5% noise).
  2. **Root causes:** (a) placing a Schoenberg B-spline control point at *every* dot gave 20–25 noisy dots 20–25 degrees of freedom to wiggle (and shrank clean curves inward); (b) `ruler_profile_on_grid` started end-peeling at an arbitrary `w_min = L/32` and divided by `span_l^2` (28× amplification vs `W_foot = L/6`) before `maximum.accumulate`, latching tiny endpoint wiggles hot across the whole curve.

**Built (zero magic constants):**

1. **Adaptive RDP + bounded WLS cubic B-spline (`pen.py`, `fit_adaptive_bspline`):**
   - Order interior timestamps via parameter-free greedy vertical Ramer–Douglas–Peucker on the Whittaker-smoothed guide `y_guide` (collapsing close/redundant noisy dots to the back of the order).
   - For each nested knot subset $V_m$ ($m = 2 \dots n$), fit the banked cubic B-spline control points to *all* raw observations by convex range-bounded WLS (`scipy.optimize.lsq_linear` on `[min(u), max(u)]`) so zero measurements are discarded and the B-spline convex-hull property guarantees zero Gibbs ringing (`ceiling_violation <= 0` even on step jumps).
   - Select $m^*$ by exact **Schwarz BIC** ($\text{RSS}_w / \hat\sigma^2 + m \ln n$, Schwarz 1978, *Ann. Statist.* 6:461; GeDS spirit, Kaishev et al. 2015), degree-elevating $m \in \{2, 3\}$ identically to cubic ($k = 3$).
   - Fixed a float64 ULP tie-break in `estimate_noise` on uniform grids so unit rescaling (`t * 3600`, `y * 1000`) is invariant to `1e-12` everywhere.
2. **Exact prefix/suffix ruler (`ride.py`, `ruler_profile_on_grid`):**
   - Removed the arbitrary `w_min = L/32` constant and `span_l^2` blow-up; `e_left = cummax(_tls(0, s))`, `e_right = rev_cummax(_tls(s, L))`, `e_hinge` at Chebyshev foot `W_foot = L/6`, all directly in physical arena length units against the exact 45° arch cut.
3. **Complete fossil removal across `src/retrofit/curve/` and `src/retrofit/eval/`:**
   - Removed `PenKind`, `fillet_path`, `pchip_path`, `build_pen_path`, and `bspline_refine` midpoint refinement (`pen.py`, `builder.py`).
   - Removed broken hardcoded `detect_smoothness_class` and redundant 3-spline `compute_scale_bend` (`geometry.py`, `builder.py`).
   - Removed v1 `heat` and `step_err` bookkeeping (`ride.py`, `builder.py`, `ride_accuracy.py`, `ride_accuracy_colab.ipynb`, `measure_channel_stability.py`).
   - Removed v2 dead GPU corner-test code `batched_bends`, `_talbot_batched`, `_derivative`, `null_heights`, and `refine`/`degree` plumbing (`significance.py`).
   - Eliminated duplicate B-spline construction in `build_curve`: one exact cubic B-spline is built once and shared by arc-length lenses and `ride_path`.
   - Replaced the arbitrary `0.25` noise clip in `estimate_noise` with Popoviciu's exact `[0, 1]` SD bound `0.5`.

**Local verification (100 cases, raw strip before GPU noise test):**
- `strip ≠ truth` (`IoU`): clean **`0.018` (`0.973`)**, 0.5% **`0.036` (`0.946`)**, 2.5% **`0.101` (`0.855`)**, 4.5% **`0.121` (`0.839`)**; `RMSE = 0.0033 / 0.0052 / 0.0209 / 0.0350`.
- Full-ride physics readings at 4.5% noise (30 cases): `speed` `0.33 → 0.64`, `braking` `0.11 → 0.55`, `side_force` `0.42 → 0.70`, `swing` `0.88 → 0.94`.
- Zero Gibbs overshoot across 60 positive + negative/step-jump generator traces (`max_peak_overshoot = -1.1e-16`, `max_undershoot = -3.5e-18`).

