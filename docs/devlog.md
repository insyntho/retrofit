# Devlog

Running log of design conversations: the thinking, the decisions, and what is still open.
Tags follow `training_design_notes.md`: **Decision**, **Proposal**, **Open question**.
Newest entry first.

---

## 2026-12-09: Stage I rebuilt around the ride (Phases 0-2 of `plan_fable.md`)

**Owner, verbatim (2026-12-09):**

> once you have the string, ignore the dots and whatever. you only have the wavy bendy path
>
> the rollercoaster and gondola are supposed to "drive" on the string as if it were rigid train tracks

> gondola is like. if a gondola, which is a carriage+string+cabin does funky stuff, the cabin wobbles. that wobble keeps going until it calms down. basically think of it like a spectrogram for a bird singing. quiet is quiet. then it starts big just at a turn.

> the idealized sway, WHEN I EXPLAINED IT, was, and i quote myself "don't let it wobble forever. ammortize it"

> we have no "heat", we have our geometry variables, acceleration, whatnot - that's our "heat", and the stroke widths are basically the "heatmap". they refer to the same thing.

> the stroke width is a consequence of the signal. their density/amplitude whatever is what creates thicker strokes. flat areas are boring - cold - hence flat. it's akin to denoising a music track. quiet areas are silent. then sound is sound. only that our "baseline" may be "wavy" itself. the code should track "changes" almost. a monotonically increasing thing is "flat". a parabola is TWO flat sections with something interesting where it bends. HOW BIG the "interesting" bounding box is, SHOULD come as a result of measurements from the train and gondola braking and accelerating and whatnot, if designed right!

**Owner on the rune signature (2026-12-09), settling the plan's open question 1:** the rune is
`Rune(y, x, m, osc)`; sign `s` stays dead; no preset runes; the chart is just the `(y, x)` pair.

### Phase 0: the dots are dead, structurally
- `lib/curve/taut.py`: `TautString` holds the string's geometry, its control polygon and the ride.
  It has no trace, noise, residual, gap, corridor or pin-count field (`DOT_DERIVED_NAMES`).
  `read_string_shape` and `extract_curve_features` take one (a `Curve` is cut down on entry).
- The interim Stage-I family ranking no longer uses a dot-derived sigma or pin count: BIC with the
  variance profiled out, `n` = the string's own control points in the window. It is still the
  8-family least-squares verdict the plan wants gone; it stays only until the learned reader
  (Phase 3) replaces it.
- MoE inputs lost `obs_gap`, `obs_resid`, noise and pin count (12 -> 10 channels, 14 -> 12
  context). Existing checkpoints are incompatible and must be retrained.
- `test_stage1_cannot_reach_the_dots` poisons every dot-derived `Curve` field and checks the
  Stage-I answer and features are bit-identical.

### Phase 1: the gondola rings, then amortizes
- Cabin model, car frame: `psi'' + 2 zeta omega psi' + omega^2 psi = -dOmega/dt`, `Omega = bend * v`.
  Steady turning or steady climbing does not move it; only a *change* in turning kicks it.
- Damping: logarithmic decrement 1 per cycle (`zeta = 1/sqrt(1+4 pi^2) ~ 0.157`), replacing
  Butterworth 0.707, which barely rings. This is the one choice of unit in the design: "amplitude
  drops by e per ring". Flagged to Edy.
- Rides in ride time at the coaster's energy speed (training notes 5.1), so a fast plunge swings
  harder. Struck the "idealized sway only" line in `training_design_notes.md` and quoted Edy.
- New channels: `clock`, `jerk_tan`, `jerk_norm` (exact from the cubic's third derivative),
  `cabin_energy`.

### Phase 2: heat -> stroke width
- Heat = the cabin's wobble loudness, ridden forward **and** backward on the same string (one
  string, not a second path), so a bend's ring covers both flanks: the original pitch's "run
  forward + backward" and "each feature keeps its flanks". Loudness = energy with instant attack
  and release at the cabin's own ring-down rate (an envelope follower whose release is the
  instrument's, not a knob). `stroke_width = sqrt(heat)`. The TLS ruler is now just a channel.
- Cabin frequency comes from the string's own resolution: one cycle per control-polygon leg
  (`omega = 2 pi (n_ctrl - 1) / L`). First gallery pass used one cycle per arena unit and the
  cabin never calmed down in a ride, so every curve was uniformly hot.
- `jerk_norm` is not summed into heat: it carries `d(bend)/ds`, which on a cubic spline jumps at
  every knot (= pin positions, the dots leaking back). The cabin integrates the same thing smoothly.
- Hot bursts (`heat_bursts`): peaks that stand `e` above the valley to their higher neighbour
  (persistence merge), extended outward until the width falls by `e` (one cabin ring) or hits the
  valley. No typed threshold; the only unit is the cabin's decrement.
- Gallery: `uv run python -m eval.strip_gallery --out gallery/ [--noise 0.03]`.

**What the gallery shows (15 pins).** Lines of any slope: zero heat, no bursts. Parabola: one
burst around the vertex, both flanks thin. Logistic: two bursts (foot, shoulder), cold at the
inflection. Exponential decay: one burst at the knee, the long tail goes cold. Pulse: one burst at
the peak, cold tail. Sine: the troughs burn hotter than the crests because the coaster is fastest at
the bottom (energy speed), which is the physics, not a bug.

### Follow-up same day: smoothing the strip (one bend = one swell)

**Owner, verbatim (2026-12-09), on the parabola sheet:**

> the taut strip is kinda weird. though it may be right! i half expected them to be... smoother? because if it's jittery like that it tells me the thing goes "MORE DATA" "oh it's ok" "MORE DATA" "nah it's fine" lol
> because IN MY HEAD it's "one curve... the thickness should be smooth increasing then decreasing? no?"

> if this was similar to anything i think
> was the FUCKING effort diagrams in materials resistance I ALWAYS HATED

- Cause: cabin period = one control-polygon leg, so every knot (= a pin) kicked it. Dots poking
  through, like supports putting kinks in a moment diagram.
- Fix 1: heat = cabin energy (both directions) smoothed zero-phase in ride time at the cabin's own
  energy decay rate `2 zeta omega`. Replaces the release-only envelope. No new knob.
- Fix 2 (from the pin-count check, 8/15/25 pins of the same curve): leg-based timing made the strip
  depend on how many dots you had. The cabin is now timed off the shape: `omega = 2 pi max|bend|`
  (one cycle per tightest bend radius). 15 and 25 pins now give near-identical strips; 8 pins
  differ because the string itself is less resolved.
- Cost: gentle curves get a slower cabin, so their strips are uniformly warm instead of having
  sharp cold flanks (gentle exp, r = 15 logistic reads as one burst). Sharp features (k = 20 decay,
  r = 40 logistic) give clean swells with cold sides. Shown to Edy.
- tried and dropped: cabin period = one cubic basis support (4 legs). Smooth, but nothing ever
  went cold.

- Boxes (owner's gallery comments: "isn't this missing a heat in the middle?", "same here. there
  are more peaks. this is damped wave", "this honestly looks kinda like an artifact"): the local
  "peak e x above its valley" rule swallowed real bumps next to bigger ones and boxed whispers next to
  silence. Replaced by one Otsu split of log stroke width over the whole strip (loud vs quiet for
  *this* curve), and loud stretches separated by less than one cabin period are merged into one
  burst (a damped wave or "www" is one feature).

**Open (asked of Edy).** Logistic / sharp decay on the strip: the physics says 2 and 1 bursts, not
"flat". Kept that pending an answer. Alpha/beta blocks are not built; the heat strip is the
candidate replacement (Edy: "the heatmap is the closest thing and probably better?").

---

## 2026-12-09: Predictive equivalence is the metric

**Owner, verbatim (2026-12-09):**

> don't grade based on "did it see a hill as a hill?"
> grade based on "can the shape it gave me fit the same(ish) curve as the original?" as in "does the shape of the equation it guessed perform similar or nearly identical to the true one?"

> that was the metric i wanted all along
> because we KNOW we can't just magically guess HILL
> but if a sigmoid does the job, it's still helpful

**Decision.** The headline metric is predictive equivalence: dense NRMSE between the guessed
equation's trajectory and the true trajectory, plus their shape correlation. Family naming
stays as a secondary diagnostic only. A wrong label on a right curve is not a failure; a right
label on a wrong curve is.

---

## 2026-12-09: Full ODEBench audit - 7/63 in catalog, the rest M-open

**Context.** ODEBench (`GPBench/ODEBench`, pinned `4cab636`) is 63 ODE systems (23 x 1-D,
28 x 2-D, 10 x 3-D, 2 x 4-D) with parameter sets and two initial conditions. We mapped every
equation to our 8-Object catalog.

**Coverage.** Only **7 of 63 (11%)** are strictly inside the catalog, all 1-D:
id 1 and 9 = Exponential (affine), id 3/6/12 = Logistic, id 20/22 = Hill. The other 56 are
outside: 16 of the 23 1-D systems (Gompertz, Allee, Budworm, Landau, pendulum, exponential
growth, `x' = -x^3`, ...) and every system of dimension >= 2 (oscillators, Lotka-Volterra,
SIR/SEIR, Lorenz/Rossler, Van der Pol, Brusselator, ...). Our Objects are single-species
mechanisms; the catalog has no general coupled-system Object.

**Run (`eval/modal_odebench.py`, Modal, LSODA exactly as ODEBench, 6 and 11 pins, 2.5%
noise, every constant set x initial condition x species).** 468 curves, 0 integration errors.
Graded by **predictive equivalence** - dense NRMSE between the guessed equation's trajectory
and the true one over the whole [0, 10] span, plus their shape correlation - not by whether
the family was named (owner, 2026-12-09: "does the shape of the equation it guessed perform
similar or nearly identical to the true one?").
- In-catalog: median dense NRMSE 0.019 at 6 pins / 0.016 at 11, median correlation 0.998 /
  1.000. 19/28 within the 2.5% pin noise, 24/28 within 5%, 26/28 within 10%; corr >= 0.99 in
  25/28. The worst case is id 9 (Exponential) initial condition 1 at both pin counts
  (NRMSE 0.15, corr 0.82): the right family was named, but the pins miss the fast transient so
  the fitted rate does not extrapolate. One 6-pin case chose a 0.072 fit when the shortlist
  contained a 0.012 one.
- Naming is not fitting: Hill was never named by Stage I, yet its fitted curve reproduces the
  truth at 0.008-0.035 NRMSE with corr >= 0.995. The label was wrong; the shape was right.
- M-open median dense NRMSE / correlation by dimension: 1-D 0.016-0.020 / 0.999,
  2-D 0.16-0.19 / 0.68-0.76, 3-D 0.20-0.24 / 0.04-0.06, 4-D 0.025-0.035 / 0.995. On
  oscillatory/chaotic coupled systems the single-species catalog fails (correlation ~ 0), as
  it must.
- Stage I calibration is a separate issue: the confidence set narrowed from 12/14 correct at
  6 pins to 7/14 at 11 while top-1 did not improve. More pins made it more confident, not more
  correct.

**Takeaway.** Under the predictive-equivalence criterion the in-catalog slice is strong
(median ~2% NRMSE, correlation ~1). The weak spots are fast transients the pins do not cover
and top-1 selection - not the family library. ODEBench remains an M-open stress test, not an
in-catalog benchmark.

---

## 2026-12-09: Canonical Stage-I workbench and strict two-stage separation

**Context.** PR #2 (`strict-two-stage`) had already split `stage1_read_shape` (shape only) from
`stage2_fit_parameters` (ODE parameters only) and named the pulled-taut strip. But the string
itself was still built by the old dot-statistical path (Whittaker guide -> RDP knot order ->
weighted B-spline refit to every dot -> Schwarz BIC over control counts). That is a fit *to the
dots*, not the owner's workbench.

**Decision (owner, 2026-12-09).** Stage I is exactly: raw dots -> link with straight lines ->
smoothing and dropping nodes that are too close -> spline (overshoot allowed; simplest
mechanism is "round the corners") -> Tracer ride (save data, params, meanings) -> pull the
string taut (variable stroke width). Then and only then Runes. Stage II is a separate step:
the optimiser tunes ODE parameters; the shape must be a shape regardless of its parameters
(a steep or blunt parabola is still a parabola).

**Implementation.**
- `lib/curve/string.py`: `build_string` runs the workbench literally. Pins are the polyline.
  A pin is dropped only when the polyline cannot distinguish it from its neighbours' chord by
  more than the measured noise `sigma` (vertical RDP). The survivors are the control polygon
  of a clamped cubic B-spline (chord-length Greville knots): C^2 corner rounding inside the
  convex hull. The prune tolerance starts at `sigma` and is bisected downward until the
  rounded string stays within `sigma` of the pin polyline; when even zero tolerance cannot
  achieve that, every pin is kept and the honest `rounding_error` is reported.
- `build_curve` now uses this workbench and the old `fit_adaptive_bspline` path is deleted.
- `Curve` records `dropped_count`, `rounding_error`, `taut_progress`, `stroke_width`.
- `lib/runes.py`: every family is fitted as `offset + amplitude * unit_shape(family)`, so the
  Rune carries shape and only amplitude/offset are size. All bounds come from the normalized
  domain (`x, u in [0, 1]`, rate in `[1/n, n]`); rates are optimized in log space; posterior
  weights are exact BIC weights. No tuned penalty or softmax temperature remains.
- Shape sampling is uniform in normalized time on the continuous string (not arc length), so
  each family stays in its natural independent variable and an exponential is linear in the
  log-y Chart. The pulled-taut coordinate is still used for the strip and feature windows.

**Tests.** New `test/test_stage_separation.py` proves Stage I reads only the string (zeroing
every raw dot height leaves the shape unchanged), Stage II runs with no Stage I curve, the
Stage I verdict is independent of the Stage II object catalog, and the Rune is invariant to
parameter values (logistic steepness, Hill exponent). The workbench test checks pins ->
polyline identity, tolerance <= noise, kept nodes are real pins, C^2 rounding, and unit-free
results. Suite: 42 passed locally.

**Open.** Fast decays can still read as Logistic rather than Exponential: the initial slope is
under-resolved by sparse pins, so the string cannot separate them. The honest output is the
confidence set, not a forced single answer.

**MoE benchmark (2026-12-09, Modal A100).** `eval/modal_moe_benchmark.py` generates 10,000
string-Curve examples per Object (80,000 total, 68k train / 12k held-out) and trains ObjectMoE
for 35 epochs. Held-out result: **top-1 0.9734, top-3 0.9998, macro F1 0.9734** (1,500 per
class). Best: Pulse 0.999, BiExponential 0.992, Linear 0.991. Weakest: Log 0.935 recall,
Exponential 0.943, Sqrt 0.972 - the confusions are exactly the nested power/log/exp families
(Log<->Sqrt<->Exponential) and Hill<->Logistic, which is the expected identifiability boundary,
not a new failure.

The same run then ran Stage I -> Stage II on 12 real clinical PK curves (6 Theoph oral, 6
Indometh IV) at 6 and 11 pins (`eval/pk_data.py`). MoE Stage I: 12/12 top-1 at 6 pins, 11/12 at
11 pins, 12/12 top-2 in both. Stage II: top-1 7/12, top-3 12/12; every curve is fit to
0-11% NRMSE. Theoph oral recovers ``Pulse`` in all 12 cases with absorption k1 ~ 1-2 /h and
elimination k2 ~ 0.05-0.11 /h (half-life ~ 6-13 h, consistent with theophylline). Indometh IV
has ``BiExponential`` in the top-3 everywhere but rarely #1, because the competing families fit
the same 11 points to the same NRMSE: at this pin budget the 2-comp decay is genuinely
indistinguishable from a Hill/Exponential/Pulse. That is the model saying "these are the same
shape on this data", which is the correct answer.

---

## 2026-12-08: Rune grammar for feature types

**Context.** Pulled `savant` (package restructure: `lib/`, `eval/`, `src/gen`, `src/model`, `test/`).
Then worked the question "what is a feature, how do we find it, how do we teach the model that".
A deep web-research pass was run; the full report is at
`docs/research/feature-discovery/report.md` with the six supporting notes in `docs/research/feature-discovery/`.

### Findings that changed our view

- The 10 `ShapeType`s are not 10 distinct shapes, they form a nested partial order:
  `Linear`/`Sqrt`/`Log` are one power family in different limits; `MichaelisMenten` is `Hill`
  at n = 1; `Hill` in x is exactly `Logistic` in log x; `Pulse` is `BiExponential` with one
  negative amplitude; `DampedWave` is the only oscillatory family. Identifiability, not
  shape, decides several pairs.
- The log-space heuristics are not independent facts: they are **coordinate charts**
  (Plain, Log-Y, Log-X, Log-Log, Reciprocal, Logit) in which one-parameter families become
  straight lines. A Type is an orbit under a transformation group; a feature is an invariant
  of the action. "Exponential = constant halving time" and "sqrt = 4x time, 2x height" are the
  same statement in different coordinates (constant relative rate vs constant elasticity).
- The binding constraint is identifiability at n = 6-25, not architecture: AICc is
  **undefined** for a 4-parameter family at n = 6, sigma-hat is only known to 15-35%, and
  curvature SNR grows like m^(5/2) while jump SNR grows like m^(1/2).

### Decisions (owner, 2026-12-08)

- **Conference scope: three central runes ("nuclei"): `Plain`, `Log-Height`, `Logit`.**
  These are working names; rename later. Rationale: one representative per structural cell.
- **Drop `DampedWave`** from the conference set (no oscillatory data in the target datasets).
- **Drop `MichaelisMenten`, keep `Hill`** (MM is Hill at n = 1), renamed `Log-Logistic`
  (Hill = logistic in log x).
- **Modifiers ("electrons"), not nuclei:** x-axis (`x` | `log x`), components (1 | 2),
  sign (+ | -), steepness `n`. `Pulse` = Log-Height x 2 with negative sign.
- **Two-phase output.**
  1. *Shape*: the rune stack plus shape parameters (rate, rate ratio, steepness `n`,
     component count, sign, chart flag).
  2. *Size*: amplitude and offset, solved exactly by linear least squares over all dots.
     We do not need to nail every parameter; we return the set of shapes the dots cannot reject.
     `underdetermined` stays a first-class verdict.
- Keep the old eponyms as **aliases** in code and docs during the transition.

### Reasoning worth keeping

- The size/shape split is exactly profile likelihood: in `u = a + s * g_b(x)`, `b` is shape and
  `(a, s)` are linear. `families.py` already does this (grid over `b`, least squares for
  `(a, s)`).
- Shape parameters must be **dimensionless** or rescaling the paper changes the verdict. The
  vertical offset is a shape parameter in disguise: exponential with a free offset can imitate
  Michaelis-Menten at low saturation (shared tangent).
- The chart alone does not name a type: Log-Height x 1 (exp) is not Log-Height x 2 (biexp).
  Multiplicity and sign are part of the shape, not the parameters.
- The ruler strip is already a scan statistic over a two-element shape dictionary
  `{line, hinge}`; adding runes = enlarging the dictionary, not replacing the string.

### Open questions

- Final names for the three nuclei (`Log-Height`, `Logit`, `Plain` are placeholders).
- `Reciprocal` is an orphan rune once MM is dropped: keep it as a fourth nucleus with MM,
  or leave it out?
- Do we need both `Logistic` and `Log-Logistic`, or one S-switch with an x-axis flag?
- Which family pairs are separable at n = 6/10/25 at 4.5% noise? (Simulation power study;
  do this before building more machinery.)
- Real data is M-open: the generator's family need not contain the truth, so labels on
  Theoph/Indometh are approximations and should be reported as confidence sets.

### Next steps

1. Trim the registry and training config to the conference set; check downstream.
2. Run the separability matrix over the three nuclei and their modifiers.
3. Rename the classes (aliases preserved) once names are chosen.

### 2026-12-09 (later): the string goes THROUGH the dots

Edy, verbatim: "no that's the thing y'all keep saying "on noisy data" is NOT a thing we assume the dots are "perfect" and that there is no noise. that is one assumption we make. it always has to follow the same thing raw points -> connect with 1D straight lines -> smoothing and whatever so please, in the graphs, also draw me the "dreptele" which connect the dots so we can SEE the process work."

And on the sine crest: "am i stupid{ red is what i would EXPECT it to be? if anything from the straight lines it would be skewed to the left not the right"

- Cause of the skew: chord-length knots on the control-point B-spline (crest at 0.1765 vs truth 0.1667). Uniform knots: 0.1705. Interpolating C2 not-a-knot cubic through the pins: 0.1665.
- `round_corners` is now that interpolating cubic (x linear in time). `build_string(denoise=...)` is ignored; RDP prunes only exactly collinear pins.
- Gallery left panel draws the dreptele (orange) between pins and string.
- Known residual: the interpolating cubic overshoots a hair on very sharp monotone steps (exp k=20, logistic r=40, hill n=6). Heat gallery v4 shows no fake bursts from it. Akima is the drop-in if that ever matters.
- Open: Otsu always splits two classes, so a gentle curve with ~1.3x width contrast (logistic r=8) still gets a "burst" on the faster (lower) bend. Physics-correct asymmetry, but contrast is mild.

### 2026-12-09 (evening): heat is causal

Edy on `03_logistic.png`, verbatim: "now this is a problem. this is logistic. but. look at the graph. it's basically an S curve almost like a digital pulse.  but the taut strip starts THICK as fuck? that shouldn't happen, because "how" would it happen? the rollercoaster starts normal, right? and the curve is only later? i guess this is because of my analogy of "the [car] knows the road so it knows how to brake"... but the car needs visibility. the car is only allowed to see like, dunno, 100 meters in front, right? just like when ur driving. u can't brake too early because why would you break, you wanna go fast (like just below the speed limit)!!! does that make sense? kinda? like why is it already fat?"

- Cause (measured, logistic r=15 at s/L=0.03): forward cabin energy 0.07, backward cabin 9.1. The backward ride reached the start still ringing from the foot bend, and the zero-phase blur smeared heat backwards too.
- Fix: cabin ridden forward only, heat = causal one-pole follower at the cabin's ring-down rate. Start of every string is now cold; heat starts at a bend and rings on after it.
- Consequence: strips are asymmetric (ring trails the bend), so a parabola's outgoing flank stays warm. Test now only requires the incoming flank cold.
- Tried and parked: a braking driver (min-time speed profile, grip and brakes at 1 g, lookahead = its own braking distance) + fore/aft cabin pitch. Start is cold, but the pitch drowns the swing and bang-bang braking makes hard-edged, fragmented strips. Sheets in /mnt/project-files/gallery/experiment-braking-driver/.

### 2026-12-09 (night): boxes = bends, read off Edy's own drawings

Edy, verbatim: "give me a few graphs / let me draw my own boxes ish / just don't make them very vague", then on the fills: "at the start, red is "flat" and blue is "interesting" ... green for overlap or look a fancy detail".

- Edy's "flat" = STRAIGHT at any slope (steep sine flanks, steep rise/fall of the composite all labelled FLAT). Interesting = where the car turns.
- On every clearly drawn bend, Edy's box held 89-98% (median ~0.92) of that bend's turning (integral |bend| ds). Turns Edy filled red were <= 19 deg, kept ones >= 25 deg.
- `bend_boxes`: split the string at inflections, drop bends turning < pi/8, box = middle 90% of the turn. Replaces Otsu-on-heat bursts (`heat_bursts` removed). Heat strip unchanged.
- S-curves: code gives two bends; Edy filled the whole S ("i can either see this as two components, or a single S"). Two levels: bends (geometry) and units built from bends (the learned rune reader's job).
- Open: interpolating cubic rings near very sharp steps (r=40 centred at 0.5 overshoots by 0.005 and makes two ~28 deg ripple bends). Shape-preserving C2 string is the fix to look at.
- Comparison sheets: /mnt/project-files/gallery/box-rules/.
- Bends now touch (meet at the inflection, no flat sliver) when the straight gap is under half the smaller box. Calibrated on Edy's labels: sine flanks (gap/box ~0.9) drawn flat, damped-wave tail (0.44-0.49) drawn as touching circles with "OVERLAPS?". Sine on a ramp: each wiggle's crest+trough touch, the climbs between stay flat.

### 2026-12-09 (late): Phase 3 rune reader, first run

- `src/reader/`: rune-gen data (eval.human_battery grammar, exact dots, 15% mixed compositions), 12 channels on the string's arc-length grid (10 Stage-I + time + bend), dilated 1D CNN, factorized heads y/x/m/osc + mixed + per-position "interesting".
- 60k train / 6k val, 12 epochs on CPU (~7 min). Held-out synthetic: y 0.98, x 0.99, m 0.93, osc 1.00, all four right 0.91; mixed-vs-rune 0.96. y confusion mostly plain<->log.
- On the labeller app's 50 curves (browser generator, Ioan's set): y 0.93, x 1.00, m 0.89, osc 1.00, joint 0.84 (44 runes); mixed-vs-rune 0.94.
- Interesting head vs Ioan (time-weighted agreement): bend rule 0.73, model trained on the rule 0.74, + 5-fold fine-tune on Ioan's labels 0.80 (held-out folds).
- Pipeline sheet: eval/pipeline_gallery.py. Gentle long decays still get long boxes and a swelling heat tail.

### 2026-12-09 (night): rune reader r500k on Modal

- `src/reader/modal_train.py`: 52 CPU containers write 10k-curve shards to Modal volume `retrofit-reader-data` (500k train + 20k val in 114 s, ~$0.25), then one L4 trains (fp32 weights, TF32, bf16 autocast; 14 s/epoch, 30 epochs, width 128, ~$0.15).
- Local Modal client behind the session proxy needs `modal[api-proxy-support]` (python-socks), else "Could not connect to the Modal server".
- Synthetic val: y .998 x .995 m .972 osc 1.00, all four right .966 (v0 .91); mixed-vs-rune .98.
- App curves (Ioan's 44 runes): y .98 x 1.00 m .95 osc 1.00, joint .95 (v0 .84). 2 misses.
- m by object: every non-osc rune >= .99; the misses are oscillating runes (log-log-osc .86, log-plain-osc .93, logit-*-osc .94). With a wave on top, a second component hides in the envelope: identifiability, not effort.
- Interesting head vs Ioan: rule .73, model .75, + seg-head fine-tune .76 (v0 got .80). The bigger net copies the rule harder (.986 agreement with it), so 40 human curves move it less. Needs more human labels or a fine-tune that unfreezes more than the seg head.
- Gallery heat strip now uses one shared width scale across rows (it was per-row max, which made quiet gentle decays look loud).

### 2026-12-09 (night): which boxes identify runes? (src/reader/ablation.py)

Edy: "But *which one* does better for identifying runes, I wonder?" Metric = rune accuracy, 100k train / 20k val, 15 epochs per model, L4. Box strips from the string through a lens (src/reader/boxes.py).

A. Reader sees ONLY the blue/red strip (128 cells on the time axis), all-four-right on val:
| boxes | 1:1 | 2:1 screen | 3:1 | Talbot |
|---|---|---|---|---|
| mid90 (code rule) | **.684** | .654 | .622 | .650 |
| turns harder than average | .654 | .614 | .593 | .623 |
- Human-tuned interesting head (r500k seg head fine-tuned on Ioan): .636. No boxes: .043 (chance).
- The binary strip alone carries most of the rune (morse code works). The rule that matches humans best (kavg @ 2:1, .84 agreement with Ioan) is the worst at identifying runes; the code's own rule is best. Wider lenses lose information monotonically (stretching time flattens gentle bends away).

B. Full ride channels + box strip as an extra channel: none .9345, mid90@talbot .9328, kavg@2 .9349, human head .9313. No box adds anything (all within noise): the boxes are a function of the string the reader already sees.

### 2026-12-09 (late night): conference run, honest end-to-end

- Reader r500k14: + steady-speed short/long cabin channels (math thread). Synthetic all-four .965, app curves .977 (43/44). Checkpoint /mnt/project-files/models/rune_reader_r500k14.pt (width 160).
- Stage II = src/reader/rune_fit.py: each rune is a parametric family, variable projection + multistart, wave frequency capped at Nyquist (aliases fit the pins exactly otherwise). Choice by leave-one-out on the dots; families with more knobs than dots-2 rejected. Optional composite = two runes in sequence, kept only if LOO improves.
- eval/rune_odebench.py: ODEBench 234 trajectories, 15 exact dots, dense-grid NRMSE vs true f. No answer key anywhere (the "oracle best of 24" row is diagnostic only, used to split in-space vs out-of-space).
- Inside the interval: retrofit median .32% vs spline .57%; within 5%: 73% vs 72%. Rune-drawable systems (165): median .03% vs .22%, 97% vs 93%. Not drawable (69): we lose (19.5% vs 13.9% median). Saw 70%, predict 30%: 59% vs spline 25% within 5%.
