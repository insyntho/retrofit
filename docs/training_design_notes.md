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

Idealized sway only: no wobble after a bend.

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
