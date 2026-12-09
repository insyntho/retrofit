# Plan: put retrofit back on the path

For: the next agent (Fable) working on `insyntho/retrofit`, starting from branch `savant` @ `11e4672`.
Written 2026-12-09 after an audit thread with the owner, Edy.

**Read section 1 first and read it slowly.** These are Edy's messages copied verbatim, typos and
all. The rest of this file is one agent's reading of them, and that reading may be wrong or may
miss subtext. Where section 1 and the rest disagree, section 1 wins. Where you find subtext the
plan missed, say so to Edy before you build on it.

---

## 1. Edy's words, verbatim

### 1.1 This thread (2026-12-09, in order)

> Let's pick up the recent work. The latest changes on the savant branch should be good. The main problem was that the project kept drifting from "work with the path" and instead kept going for the dots. I tried to refine the process. If you skim through the project's history, can you tell me what you understand the project should do? I will then correct it once and for all.

> okay, and how does it "read the ODE shape"? based on the CODE, not the docs

> okay but does it or does it not do what it was supposed to?
>
> the idea is like this
>
> once you have the string, ignore the dots and whatever. you only have the wavy bendy path
>
> the rollercoaster and gondola are supposed to "drive" on the string as if it were rigid train tracks
>
> and it's like a mini physics sim. the rollercoaster has to work harder the more it goes up, and then easier when it goes down. t also feels a bend, because the rollercoaster kinda wants to stay paralel/tangent to the tracks, but when it goes from up-down fast, there's centrifugal force trying to "keep the rollercoaster on its inertial path" so it's as if it's throwing it outwards. the sharper the bend, the "stronger the throw"
>
> gondola is like. if a gondola, which is a carriage+string+cabin does funky stuff, the cabin wobbles. that wobble keeps going until it calms down. basically think of it like a spectrogram for a bird singing. quiet is quiet. then it starts big just at a turn.
>
> we had those over 10 parameters we wanted to use, based on EoM to try and figure out the "what does a curve mean, if we tried to look at it geometrically" you know? THAT is that the stroke width variance means. when you pull it taut, you can see that those places were "interesting" just from data density/intensity etc. then the taut string looks almost like morse code ish, and the data tells you the exact shape.

> the idealized sway, WHEN I EXPLAINED IT, was, and i quote myself "don't let it wobble forever. ammortize it"
>
> and the "hot windows" is because i think it ignored the past ideas instead of building on them. what i wanted was "it's almost like a heatmap!" - yes, as an analogy. but the heatmap has data. we have no "heat", we have our geometry variables, acceleration, whatnot - that's our "heat", and the stroke widths are basically the "heatmap". they refer to the same thing.
>
> yes
> the stroke width is a consequence of the signal. their density/amplitude whatever is what creates thicker strokes. flat areas are boring - cold - hence flat. it's akin to denoising a music track. quiet areas are silent. then sound is sound. only that our "baseline" may be "wavy" itself. the code should track "changes" almost. a monotonically increasing thing is "flat". a parabola is TWO flat sections with something interesting where it bends. HOW BIG the "interesting" bounding box is, SHOULD come as a result of measurements from the train and gondola braking and accelerating and whatnot, if designed right!
>
> (also, is this chat like a claude code sesh? or do i go to a dedicated session when i wanna code)

(The "yes" above answers this question from the agent: "is the stroke width supposed to be *built from* the EoM signals (throw, drag, swing energy and so on, pulled onto s/L)? Then the shape is read off that pattern of thick and thin, and parametric family fitting waits until Stage II.")

> the *rune recognition* is learned. you saw how every rune is rune(y, x, s, m) basically. so the same rune can have different params but still be the same thing, and look like a different rune. so learned, never hardcoded heuristics.
>
> buuut i recently got some free credits and i wanna throw fable at it, so do tell me what u think that guy SHOULD do based on what we talked! also in the PLAN, please include my messages AS THEY WERE, not paraphrased or reworded!!!!!! important!! bc maybe hefinds subtext u missed

### 1.2 Earlier owner quotes already in the repo

From `docs/devlog.md` (2026-12-09):

> don't grade based on "did it see a hill as a hill?"
> grade based on "can the shape it gave me fit the same(ish) curve as the original?" as in "does the shape of the equation it guessed perform similar or nearly identical to the true one?"

> that was the metric i wanted all along
> because we KNOW we can't just magically guess HILL
> but if a sigmoid does the job, it's still helpful

From `docs/training_design_notes.md` §2 (2026-12-06):

> We need to see what changes if we run the Tracer at different speeds. Making multiple Paths is not beneficial when we have real data. It brings nothing.

The devlog's 2026-12-09 "Decision (owner)" paragraph for the Stage I workbench is a paraphrase, not a quote. Treat it as secondary.

---

## 2. What the project is (agent's reading, confirmed in broad strokes by Edy)

- **Stage I.** Dots → straight-line polyline → drop pins the noise can't resolve → round the corners (cubic B-spline, overshoot allowed). That is the string. **From here on the dots do not exist.**
- A rollercoaster and a gondola ride the string as rigid track. Their equations-of-motion readings (10+ channels: speed, along-track drag/push, outward throw ∝ κv², cabin swing, braking, jerk, ...) are the **heat**.
- **Stroke width is the heat**, pulled taut onto normalized arc length s/L. It responds to *change*, not level: steady stretches are thin and cold even when the baseline is wavy, and bends, brakes and wobble bursts are thick. How wide a thick region is comes out of the cars' own dynamics (how long they brake, re-accelerate, keep wobbling). No tuned thresholds.
- The taut strip reads like morse code. **Rune recognition from that strip is learned**, never hardcoded heuristics. The same rune with different parameters can look like a different rune, and that's exactly why it has to be learned.
- **Stage II** (separate, later): turn runes into candidate ODEs, fit parameters, verify with Radau, output Antimony.
- **Grading** is predictive equivalence: does the guessed equation's trajectory match the true one. Family naming is a diagnostic only.

---

## 3. What the code on savant actually does (audit, 2026-12-09)

Line numbers are at `11e4672`.

**Correct today**
- String workbench: `lib/curve/string.py:159` `build_string`, dots → polyline → vertical RDP prune at σ (bisected) → clamped cubic B-spline.
- Rollercoaster: `lib/curve/ride.py:291-296`. Energy speed `v² = 1 + 2(y_max − y)`, along-track `coaster_tan = −sinθ`, normal `coaster_norm = cosθ + v²κ`. This matches Edy's description.

**Wrong / drifted**
- **Gondola** (`ride.py:104`, `:299`): Butterworth damping ζ = 1/√2, which barely rings. It rides at constant speed 1, not at the coaster's energy speed. `training_design_notes.md` §5.1 had already designed it to ride the energy-driven speed ("The pendulum rides the energy-driven speed, so its wobble carries height, slope and curvature together") and noted "Damping sets how long the wobble rings after a bend". The code dropped both. The notes also record "Idealized sway only: no wobble after a bend" (§5, line 80), which **contradicts** Edy's actual instruction "don't let it wobble forever. ammortize it".
- **Stroke width** (`ride.py:37`, `:197` `stroke_width = ruler`): an orthogonal TLS straightness profile of the spline. **No coaster or gondola signal enters it.** `hot` = ruler above a fixed "45° arch cut" (`:249`). This is the "hot windows" Edy says ignored the heatmap idea.
- **Shape verdict** (`lib/runes.py:811` `read_string_shape`, `:512` `_fit_string_shapes`): least-squares fits of 8 hardcoded families to the spline, ranked by BIC. Ride channels, stroke width, `chart_linearity` and `phase_area` are computed and then never scored. Hot windows only pick sub-ranges for the same family fit.
- **Dots leaking into Stage I**: the BIC noise scale is `min(curve.noise, curve.rmse)` (`runes.py:799-808`), where `rmse` is string-vs-raw-dots. `n` in the BIC is the raw pin count per window (`:795`). The MoE input channels include `obs_gap` and `obs_resid` (`src/model/features.py:23-28`), which are distance to the nearest dot and residual vs the dots. The test `test/test_stage_separation.py:38` zeroes the dots *after* those were computed, so it can't catch these leaks.
- **Stage II overrides Stage I**: `discover(top_k=None)` is the default, so `_select_candidates` (`lib/verify/discover.py:88`) hands the *whole catalog* to Stage II, which fits everything to raw `y_obs` (`lib/verify/fitter.py:48`) and ranks by AICc on the dots (`discover.py:44`). Linear + Exponential are always appended (`:36`). The adequacy gate has magic numbers 0.14 / 5.0 / 0.08 (`:41`).
- **Eval leak**: `eval/modal_odebench.py:196` appends the true family to the shortlist. The headline ODEBench numbers in the devlog were produced with the answer handed in. The unmerged branch `ccr-78f8e760-uv4yx8` (`eval/odebench_ablation.py`) has an oracle/noracle/full/random2 ablation, with no results committed.
- **Rune signature**: Edy says `rune(y, x, s, m)`. Code is `Rune(y, x, m, osc)`. Sign `s` was removed in `5d6deb8`, and `osc` was added. Check with Edy which one is intended before you train on it.
- **Stale docs**: the `lib/curve/builder.py:1-10` docstring and `docs/tracer_explainer.md` §3 describe the deleted Whittaker → RDP → refit-to-all-dots builder. `lib/curve/significance.py` still runs `whittaker_smoother` on the dots.

---

## 4. What to do, in order

Work on a branch off `savant`. One PR per phase is fine. After every phase, run `uv run pytest` and record decisions in `docs/devlog.md`, **with Edy's words quoted verbatim, never paraphrased into a "Decision (owner)" line.**

### Phase 0: make "the dots are dead" structural
- Stage I functions (`read_string_shape`, the ride, the strip, the rune model) take a string/ride object that **does not hold the trace**. If the dots aren't reachable, they can't leak.
- σ is allowed *only* inside `build_string` (it decides pruning). After that, nothing in Stage I sees σ, `rmse`, pin counts, gaps or residuals.
- Remove `obs_gap` / `obs_resid` from the Stage I model inputs.
- Replace the weak separation test with one that builds the string, throws away the trace, and runs all of Stage I.

### Phase 1: fix the gondola
- Make the cabin ring and decay ("don't let it wobble forever. ammortize it"): underdamped, with a decay time derived from the arena scale, not tuned.
- Drive it at the coaster's energy speed (as §5.1 of the training notes already designed), so a fast plunge into a bend swings harder.
- Correct the "Idealized sway only: no wobble after a bend" line in `training_design_notes.md` and quote Edy instead.
- Add the missing along-track rate of change (tangential jerk) next to `side-jerk`, as §2 of the training notes asked.

### Phase 2: heat → stroke width
- Define heat from the ride channels as **change**, not level. Example: a straight line or a steady monotone climb should read near-cold. A parabola should read cold, then hot at the bend, then cold.
- The width and extent of a hot region must come out of the cars' dynamics (braking/re-acceleration duration, wobble decay). No fixed thresholds, no "arch cut", no hand-set windows.
- Stroke width(s/L) = the aggregated heat. This replaces the TLS ruler as `stroke_width`. Keep the ruler only if it earns its place as one heat channel among many.
- Build a gallery script: for each rune at several parameter values, plot string + ride channels + taut strip. **Show Edy the gallery before Phase 3.** This is the cheapest place to catch a misreading.
- Open: "a monotonically increasing thing is 'flat'" vs a logistic (monotone, but with two bends) or a fast exponential decay (monotone, with a sharp knee). Ask Edy what those should look like rather than guessing.

### Phase 3: learned rune recognition on the strip
- Generator: sample `Rune(...)` and `RuneCombo` with randomized parameters → true curve → sparse noisy pins → string → ride → strip. The curriculum (ideal / clean-reconstructed / noisy) is already in `training_design_notes.md` §1. Use it, with rehearsal.
- Model input: the taut strip and ride channels on s/L only. Output: rune (or combo), multiplicity, and a confidence set ("underdetermined" stays a first-class answer).
- **No hardcoded family fitting in Stage I.** Remove `_fit_string_shapes` from the Stage I verdict. It can move to Stage II as an initializer.
- `ObjectMoE` can be reused, but retrain it on the new inputs.

### Phase 4: Stage II consumes Stage I
- `discover()` must hand Stage II only the Stage I confidence set: no full-catalog default, no always-appended baselines.
- Map runes → candidate ODE objects, fit parameters, verify with Radau, emit Antimony.
- Replace the magic adequacy constants or justify them.
- Open (Edy hasn't ruled): does Stage II fit ODE parameters to the raw dots or to the string? Ask.

### Phase 5: honest eval
- Remove the oracle append from `eval/modal_odebench.py`.
- Run the ablation from `ccr-78f8e760-uv4yx8` (oracle / noracle / full / random2) before and after Phases 1-4, so we know whether Stage I is doing any work.
- Headline metric: predictive equivalence (dense NRMSE + shape correlation between the guessed and true trajectories). Family accuracy is a secondary diagnostic.

### Phase 6: docs
- Fix the stale builder docstring, `tracer_explainer.md` §3 and `significance.py`'s use of the dots.
- README pipeline section: describe what the code actually does after these phases.

---

## 5. Rules (from the history of what went wrong)

- **Build on past ideas, don't replace them.** Before you change a mechanism, read `docs/training_design_notes.md` and `docs/devlog.md` for what was already designed. "Hot windows" happened because the heatmap idea got overwritten.
- No statistics on raw dots in Stage I. No multiple paths (pen ghosts, data ghosts). No AICc/BIC labelers on dots deciding shape.
- No hardcoded heuristics for rune recognition. No tuned thresholds. Derived constants are fine, but say what they're derived from.
- Never give the answer to the eval (oracle shortlists).
- When Edy's words and an existing doc disagree, Edy's words win. Quote Edy, don't summarize.
- If something is ambiguous, ask Edy with the two readings side by side. Don't pick silently.

## 6. Open questions to put to Edy early
1. `rune(y, x, s, m)` vs the code's `Rune(y, x, m, osc)`: bring back sign `s`? Keep `osc`?
2. What should a logistic / a sharp monotone decay look like on the strip, given "a monotonically increasing thing is 'flat'"?
3. Stage II: fit ODE params to the dots or to the string?
4. Gondola at the coaster's speed: confirm.
