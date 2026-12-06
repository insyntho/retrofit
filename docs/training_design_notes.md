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
