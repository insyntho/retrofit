# Evidence Log

How design questions get settled in Retrofit: **nobody wins an argument, a source does.**

## Protocol

1. When an idea or a disagreement comes up, split it into separate **claims**.
2. For each claim, look for a primary source. Try the *Encyclopedia of Mathematics* (EoM) first for mathematical facts, then peer-reviewed papers and standard textbooks.
3. Give each claim a **status**:
   - **Established**: a theorem, a definition, or a result reproduced in the literature. Cite it.
   - **Convention**: an accepted rule of thumb, not a theorem (for example AIC cutoff bands). Cite who proposed it and note any revisions.
   - **Measured**: an empirical fact about *this* codebase. Include the script or command that reproduces it.
   - **Proposal**: our own design choice, built on the established claims it lists.
   - **Conjecture**: plausible but unsourced. Keep it here until it is confirmed or refuted.
4. Never delete an entry. If a later source changes a status, add a dated note under the claim.

Claims are worded neutrally: they say what the math or the source says, not who was right.

---

## E-001: What is the "ideal" feature box the generator should teach? (2026-12-05)

**Question.** Is the `FeatureBox` that `retrofit.generator` emits the minimal frame of the path an Expert needs in order to decide `TYPE` vs `INVALID`?

**Context.** Pipeline intent: a *Finder* proposes an area of interest on the full path. The per-Type *Expert* receives the path, that area, and the Tracer and window channels, then answers `TYPE` or `INVALID`. The generator produces worksheets with answer keys for both.

### C1: Crops of autonomous-ODE solutions stay in the same ODE family (Established)

For an autonomous system $\dot u = f(u)$, the right-hand side does not depend on time. A time shift of a solution is therefore again a solution, with a different initial state.
- EoM, [Qualitative theory of differential equations](https://encyclopediaofmath.org/index.php?title=Qualitative_theory_of_differential_equations): defines autonomous systems, $dy/dx = Y(y)$.
- EoM, [Functional-differential equation](https://encyclopediaofmath.org/wiki/Functional-differential_equation): an equation is autonomous if it is invariant under any shift of the time variable.
- EoM, [Periodic solution](https://encyclopediaofmath.org/index.php/Periodic_solution): translation invariance for autonomous systems.
- Exponential case, explicitly: $y_0 e^{-k(t+a)} = (y_0 e^{-ka})\,e^{-kt}$. This follows from $e^{z_1}e^{z_2}=e^{z_1+z_2}$ (EoM, [Exponential function](https://encyclopediaofmath.org/index.php?title=Exponential_function)).

**Consequence for the generator.** Several Objects have autonomous ODEs: Exponential, BiExponential (as a linear 2-state system), Michaelis–Menten, Logistic, Gompertz, Hill, Sqrt, Log, Pulse (2-state) and DampedWave. A sub-window of their curve is still a valid member of the same family. Linear `delayed-ramp` is *not* autonomous, because it has an explicit onset time.

`perturb_bad_box` labels narrow crops of a positive curve as `INVALID / bad-box`. Under C1, those crops are in-family, and what changes is how much evidence the window contains. See C5.

*Still to check:* whether each Object's `build_ode` parameterization admits an arbitrary initial state, or pins it (for example a hidden $x_0$).

### C2: The minimal box can be defined as a model-discrimination window (Proposal, built on Established theory)

**Established basis.**
- Optimal design for discriminating rival models: Atkinson & Fedorov (1975), "The design of experiments for discriminating between two rival models", *Biometrika* 62:57–70, the T-optimality criterion. The companion paper, *Biometrika* 62:289–303, covers several models.
- Information-criterion model comparison: Burnham & Anderson (2002), *Model Selection and Multimodel Inference*, 2nd ed., Springer.

**Proposal.** The ideal box for Type $T$ on one sample is the smallest window $[\tau_a, \tau_b]$ in which, **using the observed dots and noise of that sample**, $T$ beats every member of `CONFUSABLE_NEIGHBORS[T]` by $\Delta\mathrm{AICc} \ge \delta$ (Radau fit on raw data, as in `retrofit.verify`).

**Terminology caution.** "Sufficient" in "minimal sufficient frame" is informal. It is **not** the statistical notion of a sufficient statistic (EoM, *Sufficient statistic*).

### C3: The $\Delta$AIC thresholds are conventions, not theorems (Convention)

- Burnham & Anderson (2002): $\Delta \le 2$ substantial support; $4$–$7$ considerably less; $>10$ essentially none.
- Burnham, Anderson & Huyvaert (2011), *Behav. Ecol. Sociobiol.* 65:23–35, revised the bands: $<2$ plausible; $4$–$7$ some support; $9$–$11$ relatively little; $>13$ essentially none.
- So $\delta$ in C2 is a tunable choice. We must report the value we use and test sensitivity to it.

### C4: Training boxes should include near-miss positives and leave out the ambiguous IoU band (Established practice, applied by analogy)

- Ren, He, Girshick & Sun (2015), *Faster R-CNN*, [arXiv:1506.01497](https://arxiv.org/abs/1506.01497). Region-proposal anchors with IoU $>0.7$ to a ground-truth box are positive, and IoU $<0.3$ to every ground-truth box is negative. Anchors in between **do not contribute** to the loss.
- Current generator:
  - Positives are always the exact ideal box, with no jitter.
  - `perturb_bad_box` negatives have 1D IoU $<0.42$.
  - The $[0.42, 1)$ band is never produced.
- The analogy is imperfect: anchors are region proposals, while our Expert classifies a box handed over by the Finder. Thresholds would have to be calibrated for us.

### C5: "Insufficient evidence" is a separate outcome from "wrong type" (Established concepts; using them here is a Proposal)

- Reject option: Chow (1970), "On optimum recognition error and reject tradeoff", *IEEE Trans. Inf. Theory* 16(1):41–46. The optimal classifier may abstain when the posterior is not decisive.
- Practical non-identifiability: Raue et al. (2009), *Bioinformatics* 25(15):1923–1929. A flat or plateaued profile likelihood means the data cannot pin down the parameters, even though the model is structurally correct.
- **Proposal:** add a third label, e.g. `UNDERDETERMINED`, for in-family windows (C1) that fail the C2 discrimination test. These should not be labeled `INVALID`.

### C6: Logistic and Gompertz differ in where the inflection sits (Established)

- Logistic inflection at $K/2$. Gompertz inflection at $K/e \approx 0.368K$.
- Tjørve & Tjørve (2017), "The use of Gompertz models in growth analyses…", *PLOS ONE*, [PMC5459448](https://pmc.ncbi.nlm.nih.gov/articles/PMC5459448).
- **Conjecture (follows from this, not yet tested):** telling Logistic from Gompertz requires a window that contains the inflection plus enough curve on both sides to measure the asymmetry. Testable via C2.

### C7: A DampedWave needs about 1.5 cycles in the window (Conjecture, no source)

No source yet. Related: Lomb–Scargle detectability on irregular samples (Lomb 1976; Scargle 1982), already indexed in `curve_geometry_reference.md`. **Open.**

### C8: The Finder needs composite, multi-episode worksheets (Proposal, no source yet)

The current recipes are one mechanism per graph. Only BiExponential and Pulse emit a second (Exponential) box, and `sample_positive` uses only `ideal_boxes[0]`. **Open:** look for literature on synthetic training data for segmenting time series and detecting change points.

### C9: Measured box statistics of the current generator (Measured)

Setup: 40 positives per Type, `GeneratorConfig(curve_config=CurveConfig(include_ghosts=False))`, `np.random.default_rng(0)`. "Dots" means unique observed $\tau$ inside the ideal box.

| type | median width | median dots | ≤3 dots | box = [0,1] |
|---|---|---|---|---|
| linear | 1.00 | 14 | 12% | 78% |
| exponential | 0.80 | 12 | 0% | 35% |
| biexponential | 0.61 | 11 | 0% | 22% |
| michaelis-menten | 0.76 | 10 | 0% | 0% |
| logistic | 0.61 | 6 | 15% | 0% |
| gompertz | 0.83 | 10 | 0% | 0% |
| hill | 0.82 | 9 | 0% | 0% |
| sqrt | 1.00 | 16 | 0% | 100% |
| log | 1.00 | 14 | 0% | 100% |
| pulse | 0.34 | 8 | 12% | 5% |
| damped-wave | 1.00 | 13 | 0% | 72% |

Box bounds come from per-Type rules in `generator/recipes.py`: `_window_05_95`, $3/k$, fixed $[0,1]$. They are computed on the dense truth curve, and none of them checks how many observations fall inside the box.

### Status summary

| Claim | Status |
|---|---|
| C1 crops of autonomous solutions stay in-family | Established |
| C2 box = discrimination window | Proposal on Established basis |
| C3 $\Delta$AIC bands | Convention |
| C4 near-miss positives, ignored band | Established practice (analogy) |
| C5 underdetermined ≠ invalid | Established concepts; Proposal |
| C6 inflection $K/2$ vs $K/e$ | Established |
| C7 ~1.5 cycles for DampedWave | Conjecture |
| C8 composite worksheets | Proposal |
| C9 box statistics | Measured |

---

## E-002: Per-Type Experts vs one multiclass model (2026-12-05)

**Question.** Should each curve Type get its own Expert that answers `TYPE` or `INVALID`, or should one model look at all curves and pick the Type? A design goal: adding or removing Types later should be easy.

**Design under evaluation.** Stage 1, the *Finder*, boxes the features. Stage 2: each per-Type *Expert* says `TYPE` or `INVALID` for each box. Stage 3, the *Composer*, assembles a model **structure** (equation shape) from the boxes and the full path. ML outputs structure only. Numbers come from a separate fitter, which also verifies the structure.

### C1: The per-Type design is a known technique: one-vs-rest (OvR) classification (Established)

- Name in the literature: one-vs-rest, also called one-vs-all or one-against-all. Each class gets one binary classifier, trained with its own examples as positives and all other examples as negatives. Zadrozny (2001, NeurIPS) and Zadrozny & Elkan (2002, KDD) describe this decomposition.
- Mixture of Experts is older than LLMs: Jacobs, Jordan, Nowlan & Hinton (1991), *Neural Computation* 3(1):79–87. LLM use is a later application (Shazeer et al. 2017, ICLR).
- A MoE uses a learned gate that mixes expert outputs. The design here has no gate: independent binary judges plus a decision rule. So OvR is the precise name.
- *Citations from memory, not re-verified this session:* Jacobs 1991, Shazeer 2017.

### C2: OvR is about as accurate as single multiclass models (Established)

- Rifkin & Klautau (2004), "In Defense of One-Vs-All Classification", *JMLR* 5:101–141 ([link](https://www.jmlr.org/papers/v5/rifkin04a.html)). OvR performs about as well as other multiclass methods, provided the binary classifiers are well-tuned and regularized.
- Their experiments use SVMs on standard benchmarks, not neural nets on sparse curves. Our transfer of the result is an assumption to test (Measured, later).

### C3: Independent "no" votes allow "none of the known Types"; a softmax over known classes does not (Established)

- A softmax output distributes probability mass 1 across the known classes. It has no "none" outcome unless you add one.
- Scheirer et al. (2013), "Toward Open Set Recognition", *IEEE TPAMI* 35(7):1757–1772. Closed-set recognizers misclassify inputs far from the training data with high confidence; they call this *open space risk*.
- OvR with per-expert rejection allows "every expert says INVALID". That maps to Retrofit's `none_found` status.

### C4: Scores from independently trained experts are not directly comparable (Established)

- Each expert's raw score lives on its own scale. To combine them, each must be calibrated into a probability, e.g. by Platt scaling or isotonic regression. Zadrozny & Elkan (2002) calibrate each one-against-all problem separately, then normalize.
- *Consequence:* a decision rule like "the most confident expert wins" needs calibration first.

### C5: "Exactly one expert says TYPE" cannot hold for every window, because Types nest (Established, by algebra)

| Limit | Algebra | Result |
|---|---|---|
| Michaelis–Menten, $u \ll K$ | $\frac{Vu}{K+u} \approx \frac{V}{K}u$ | first-order, i.e. Exponential |
| Logistic, $u \ll K$ | $ru(1-u/K) \approx ru$ | exponential growth |
| Hill, $n = 1$ | $\frac{u^n}{K^n+u^n} = \frac{u}{K+u}$ | Michaelis–Menten saturating form |

- A window that only covers the limiting regime is legitimately claimable by more than one expert.
- *Consequence:* two experts saying TYPE on such a window is the correct output, and it means `UNDERDETERMINED`. Ties E-001 C5 (reject option, practical non-identifiability).

### C6: Adding a Type means retraining the affected experts, not only the new one (Proposal; the risk follows from C3)

- Existing experts never saw the new Type as a negative. Under open space risk they may accept it.
- **Procedure:**
  1. Write a recipe for the new Type.
  2. Train its expert.
  3. Run every existing expert on the new Type's worksheets.
  4. Retrain the experts that accept it, with the new Type added to their negatives and to their `CONFUSABLE_NEIGHBORS`.
- This is still cheaper and more local than retraining one monolithic model. It is automatable through the generator.

### C7: Separating "structure" from "parameters" is a standard split (Established)

- System identification separates model-structure selection from parameter estimation. Ljung, *System Identification: Theory for the User*, 2nd ed. (1999). *Citation from memory, not re-verified.*
- **Caveat:** comparing structures by AICc needs each structure's maximized likelihood, so the fitter is part of structure *confirmation*. The ML stage proposes; Radau and AICc on raw data decide. This matches the existing `retrofit.verify` guardrail.

### C8: One mechanism can produce several features (Established, by example)

- A Bateman pulse: one 2-state linear ODE produces a rise, an apex, and a decay.
- A damped oscillation: one second-order linear ODE produces many extrema.
- So the Composer must decide whether several boxes are **one mechanism** or **several mechanisms in sequence**. **Open:** no source yet for this decision.
- Related prior art: compositional kernel search (Duvenaud et al. 2013); sparse identification of nonlinear dynamics (SINDy: Brunton, Proctor & Kutz 2016, *PNAS* 113(15):3932–3937), which selects active terms from a library. SINDy relies on derivative estimates from data; whether that works with 10–30 points is untested. *Citations from memory, not re-verified.*

### C9: State of the codebase (Measured, by reading the code)

- `ml/moe.py` `ObjectMoE`: a shared encoder with 11 heads and a **softmax across all heads**. That is a single multiclass model, not OvR.
- `generator/` `TypeGenerator`: emits binary `TYPE` vs `INVALID` worksheets per Type, which is OvR-ready.
- So the code currently contains both designs.

### Status summary

| Claim | Status |
|---|---|
| C1 per-Type design = OvR, not a gated MoE | Established |
| C2 OvR accuracy ≈ multiclass | Established (transfer to our setting untested) |
| C3 OvR allows "none of the known Types" | Established |
| C4 expert scores need calibration | Established |
| C5 nested Types → multiple TYPE votes can be correct | Established |
| C6 adding a Type retrains affected experts | Proposal |
| C7 structure/parameter split | Established |
| C8 one mechanism → many features; Composer rule | Established fact; Open design |
| C9 code contains both designs | Measured |

---

## E-003: How to train the Experts now, and how much to frame without hand-written rules (2026-12-05)

**Questions.**
1. Does OvR stop working at 200+ Types? (Deferred, noted for later.)
2. How do we train the Experts now, and check that a sigmoid gets identified as a sigmoid?
3. How large a box does an Expert need, without per-Type rules like "up, bend, down, slow"?

### C1: The answer key for a box can be *computed* instead of hand-written (Proposal, built on E-001 C2)

- Replace the per-Type window rules in `generator/recipes.py` (`_window_05_95`, $3/k$, fixed $[0,1]$) with one Type-agnostic labeler.
- **Labeling procedure**, for any candidate window on a generated sample:
  1. Fit the true Type and each member of `CONFUSABLE_NEIGHBORS[T]` to the **raw observations inside the window**.
  2. Compute AICc for each fit.
  3. Label `TYPE` if the true Type wins by $\Delta \ge \delta$ (E-001 C3), `UNDERDETERMINED` if it is within $\delta$, `INVALID` otherwise.
- The rule is the same for all Types. What separates a Bateman pulse from a Logistic comes from the fits, not from code describing either shape.
- **Ideal box** = the smallest window labeled `TYPE`. The Finder learns to propose such windows; the Expert learns the labels.
- **Cost:**
  - One label needs (1 + number of neighbors) fits per window.
  - Fast path: the generator recipes already contain closed forms for most Types (Exponential, BiExponential, Michaelis–Menten via Wright ω, Logistic, Gompertz, Sqrt, Log, Pulse via Bateman, harmonic DampedWave). Least squares on closed forms is far cheaper than Radau.
  - Hill and Lotka–Volterra DampedWave have no closed form and need ODE integration.
- *Open:* whether to label windows with closed-form fits only, or confirm with Radau.

### C2: This makes the Expert an amortized approximation of the verifier (Established framework; applying it here is a Proposal)

- Amortized, simulation-based model comparison trains a network on simulated data, so that one forward pass approximates what an expensive model comparison would conclude. Radev et al. (2021), *IEEE TNNLS*, already indexed in `curve_geometry_reference.md`.
- **Consequence 1: correctness becomes measurable.** On held-out generated data, compare the Expert's label against the labeler's label (C1).
- **Consequence 2:** the Expert's value is speed (many windows × many Types), not new information beyond the fit. The verifier keeps the final say (E-002 C7).

### C3: How to check that "a sigmoid is identified as a sigmoid" (Proposal; evaluation protocol)

1. **Held-out seeds.** Generate test worksheets with seeds never used in training.
2. **Shifted conditions.** Also test on noise levels, sampling styles and point counts outside the training ranges, so we measure robustness and not memorization.
3. **Full cross-matrix.** Run *every* Expert on *every* Type's worksheets, giving an 11×11 yes-rate matrix:
   - The diagonal is each Expert's hit rate on its own Type.
   - Off-diagonal cells are false claims.
   - The "only one says yes" ideal (E-002 C5) is measured here, not assumed.
4. **Neighbor-focused reporting.** Break out false-claim rates on `CONFUSABLE_NEIGHBORS` separately; that is where errors concentrate.
5. **Baseline.** Compare against the labeler/verifier itself (C2). Agreement with it is the accuracy number.

### C4: Give the Expert the box as a mask on a wider view, not as a crop (Proposal)

- **Input:** the Tracer channels over the box **plus a margin of context on each side**, resampled in arc length; a binary channel marking the box; a channel marking where raw dots fall.
- With context present, a slightly-off Finder box costs less, because the Expert can see past the box edges.
- Composes with E-001 C4: train on jittered boxes.
- *No source yet* for context margins in 1D curve classification. Related, but not checked: object-detection work that pools features from regions around a proposal. **Open.**

### C5: OvR at 200+ Types (Deferred; notes only, citations from memory, not re-verified)

- **Not an if/else chain.** All Experts can run on the same input at once. With a shared feature trunk (multi-task learning; Caruana 1997, *Machine Learning* 28:41–75), the trunk runs once and each Type adds only a small head.
- **The scaling problem is confusability, not compute.** More Types means more near-duplicates and more legitimate multi-yes windows (E-002 C5).
- **Known remedies:**
  - hierarchical classification, family first and then subtype (Silla & Freitas 2011, *Data Min. Knowl. Discov.* 22:31–72);
  - error-correcting output codes (Dietterich & Bakiri 1995, *JAIR* 2:263–286).
- The old `RegimeRouter` (flat_ramp / monotonic_bend / composite_pulse / multi_wave) is a hand-written version of a family level.

### Status summary

| Claim | Status |
|---|---|
| C1 computed answer keys replace per-Type rules | Proposal |
| C2 Expert = amortized verifier | Established framework; Proposal |
| C3 evaluation protocol | Proposal |
| C4 box-as-mask with context | Proposal; Open |
| C5 scaling past 200 Types | Deferred |

---

## E-004: Can the generator produce varied worksheets, and what are the curve "variables" worth? (2026-12-05)

**Questions.**
1. Can the generator produce many different curves that contain a Type *among other features*, plus derived variants of each Type?
2. How informative are the per-point channels that describe the curve: height, slope, heading, bend, bend-rate, speed, braking, side-force, side-jerk, log-curve, log-rate, log-bend?

### C1: The current generator draws one mechanism per graph, with 2–3 variants per Type (Measured, by reading `generator/recipes.py`)

- Each recipe draws one Type over the whole frame, with fixed parameter ranges and named variants (e.g. Logistic: classic, steep, inverted, with an optional baseline).
- Only BiExponential and Pulse can emit a second box (an Exponential tail), and `sample_positive` uses only `ideal_boxes[0]`.
- No recipe places a Type among unrelated features (e.g. baseline → sigmoid → decay, or two pulses).

### C2: Generalized families contain several Types as special cases (Established)

- Richards / generalized logistic: the Logistic is one member, and the Gompertz is the limit case. See the unified-Richards family in Tjørve & Tjørve (2017), [PMC5459448](https://pmc.ncbi.nlm.nih.gov/articles/PMC5459448).
- Hill with $n=1$ gives the Michaelis–Menten form (E-002 C5).
- BiExponential and Bateman Pulse are both $A e^{-k_1 t} + B e^{-k_2 t} + C$, the solution of a linear 2-compartment system. They differ only in the signs of $A$ and $B$, i.e. in the initial condition. *Established by algebra.*
- *Consequence:* "derived variants" of a Type naturally overlap neighboring Types. The labeler (E-003 C1) handles this by returning `UNDERDETERMINED` instead of forcing one answer.

### C3: Recorded difference: how a slope kink ($C^0$) is treated in the docs vs the generator (Measured)

| Where | How a $C^0$ slope kink is treated |
|---|---|
| `curve_geometry_reference.md` §1 | Physical: an instant step or cutoff in a zero- or first-order input flux |
| `sample_slope_kink_recipe` | `INVALID` (tent kink) |
| Linear `delayed-ramp` recipe | Valid `LINEAR`, although $y_0 + k\max(t-\tau_{on},0)$ is itself a $C^0$ kink |

**Open:** decide whether input-driven kinks are a Type, a composition event, or invalid. The decision affects composite recipes.

### C4: Every per-point channel is a deterministic function of one interpolated path (Established)

From `curve/geometry.py`, all channels derive from the pen path $u(\tau)$ resampled in arc length:

| Channel | Derived from | Derivative order |
|---|---|---|
| slope, heading, tangent, normal | $u'$ | 1 |
| bend $\kappa = d\theta/ds$ | $u''$ | 2 |
| bend-rate | $d\kappa/ds$ | 3 |
| log-curve | $\ln u$ | 0 |
| log-rate | $u'/u$ | 1 |
| log-bend | $\kappa$ of the log curve | 2 |
| speed | non-local functional of $\kappa$ (forward/backward passes) | 2 |
| braking $v\,dv/ds$ | speed | 3 |
| side-force $v^2\kappa$ | speed, $\kappa$ | 2 |
| side-jerk | $d(v^2\kappa)/ds$ | 3 |

- Fundamental theorem of plane curves: $\kappa(s)$ determines the curve up to rigid motion (EoM, *Natural equation*; already indexed in `curve_geometry_reference.md` Lens 1).
- Deterministic transforms cannot add information about the data (data-processing inequality; Cover & Thomas, *Elements of Information Theory*, §2.8. *Citation from memory, not re-verified.*).
- *What this implies:* the channels are different *views* of the same few quantities. They can still help a learner, because precomputed nonlinear transforms spare a small model from learning them. Whether they do is an ablation question (C6).
- A third derivative of a cubic spline is piecewise constant and jumps at the knots. So third-order channels from the cubic B-spline pen mostly encode knot (= sample) placement. *Established by algebra.*

### C5: Measured stability of each channel under noise (Measured)

- **Setup:** the same clean curve and the same timestamps, two independent noise draws at 2% of amplitude, uniform-jitter sampling, 11 Types × 12 curves, no ghosts. Per-channel Pearson $r$ between the two draws, on a common time grid.
- **Reproduce:** `uv run python scripts/measure_channel_stability.py`.

| channel | median r | share of curves with r < 0.5 |
|---|---|---|
| height | 1.00 | 0% |
| log-curve | 1.00 | 0% |
| log-rate | 0.86 | 22% |
| slope | 0.85 | 17% |
| heading | 0.76 | 26% |
| speed | 0.48 | 54% |
| braking | 0.42 | 69% |
| bend | 0.25 | 74% |
| bend-rate | 0.20 | 73% |
| side-force | 0.17 | 78% |
| log-bend | 0.17 | 76% |
| side-jerk | 0.15 | 81% |

- **Reading:** at this low noise level, the 0th- and 1st-order channels describe the curve, while second- and higher-order channels mostly describe the particular noise draw. Differentiation amplifies noise; numerical differentiation is ill-posed in Hadamard's sense (EoM, *Ill-posed problems*; *citation from memory, not re-verified*).
- **Not yet measured:** the ghost-gated versions (`StabilityReport.bend_gated`, `side_jerk_gated`, `log_bend_gated`), which exist to suppress exactly this. Next measurement.

### C6: Proposals for the curve variables (Proposal)

1. **Keep as primary inputs** the stable channels: height, slope or heading, log-curve, log-rate. Feed higher-order channels (bend, speed, side-force, …) **only in their ghost-gated form**, plus the gate value itself, so the model knows how much to trust them.
2. **Add a phase-plane view:** slope against height, $(u, u')$. For a 1-state autonomous ODE $u' = f(u)$, this plot *is* the right-hand side $f$, i.e. the equation's shape (`curve_geometry_reference.md` Lens 2 table). It uses only 0th and 1st derivatives, the stable orders in C5.
3. **Always include the observation mask** (where real dots lie, gap widths), so the model can tell measured parts of the path from pen-invented parts.
4. **Decide by ablation:** train the Expert with and without each channel group and keep what improves held-out accuracy (E-003 C3).

### C7: Variety requires computed labels (Proposal, depends on E-003 C1)

- Composite worksheets (C1) cannot be labeled by per-Type rules, because the rules assume one mechanism filling the frame.
- With the computed labeler, any window of any generated curve can be labeled. Composite recipes become possible: sequences joined through inputs, superposed linear mechanisms (superposition principle holds for linear systems only), distractor segments, and random small reaction networks (cf. Burés & Larrosa 2023, indexed in `curve_geometry_reference.md`).

### Status summary

| Claim | Status |
|---|---|
| C1 generator = one mechanism per graph | Measured |
| C2 generalized families nest Types | Established |
| C3 C0 kink: docs vs generator | Measured; Open decision |
| C4 channels = views of one path | Established |
| C5 2nd/3rd-order channels unstable under noise | Measured |
| C6 channel recommendations | Proposal |
| C7 variety needs computed labels | Proposal |

---

## E-005: First results from the computed labeler (2026-12-05)

**What was built.** `src/retrofit/labeler/` is a new module; it does not modify `generator/`. It implements E-003 C1:
- Fits on raw observations, never on the smoothed path.
- Forms are written so that time-shifted crops stay in-family (E-001 C1).
- Michaelis–Menten uses Wright ω; Hill is fit as an ODE (LSODA).
- Small-sample AICc. A model is "not evaluable" when $n \le k+1$.
- Verdicts: `type`, `underdetermined`, `invalid`, with a reason.

**Settings used:**
- $\delta = 4$ AICc (a Convention; E-001 C3). The sensitivity to $\delta$ is **not yet measured**.
- Misfit if reduced $\chi^2 > 3$ against the generator's known noise.
- Strict rule: a window is `underdetermined` if any rival cannot be evaluated.

### C1: The labeler's optimizer reaches the true curve's fit quality (Measured)

- **Test:** for each Type, is the fitted RSS above 1.1× the RSS of the true curve on the same dots?
- **Reproduce:** `uv run python scripts/measure_labeler_fit_quality.py [type ...]`.

| Type | Failures | Why |
|---|---|---|
| Hill | 0/12 | After the fix below. Before it: 3/12 |
| Linear `delayed-ramp` | some | Not in the Linear family: it has a $C^0$ onset (E-004 C3) |
| DampedWave `lotka-feedback-wave` | 4/12 | Not in the damped-cosine family. *Open:* add a Lotka–Volterra ODE form |
| All other Types | 0/12 | — |

**Bug found and fixed.** With replicate sampling, timestamps repeat, and `solve_ivp` requires strictly increasing `t_eval`. The resulting `ValueError` was being swallowed, so Hill wrongly appeared "not evaluable". The labeler no longer catches `ValueError`, and there is a regression test (`tests/test_labeler.py`).

### C2: The generator's own ideal boxes, labeled by the data (Measured)

- **Setup:** 12 positives per Type, seed 5. Neighbors = `CONFUSABLE_NEIGHBORS`.
- **Reproduce:** `uv run python scripts/measure_ideal_box_labels.py`.
- **Columns:** counts of type / underdetermined / invalid.

| type | ideal box T/U/I | full graph T/U/I | main non-TYPE reasons on the box |
|---|---|---|---|
| linear | 7/5/0 | 5/4/3 | too close to log |
| exponential | 3/9/0 | 4/8/0 | too close to MM; biexp not evaluable |
| biexponential | 2/5/5 | 7/3/2 | exponential wins inside the box |
| michaelis-menten | 3/7/2 | 9/2/1 | too close to exponential; linear wins |
| logistic | 0/11/1 | 4/8/0 | too close to Gompertz; Gompertz not evaluable |
| gompertz | 0/12/0 | 1/10/1 | too close to logistic |
| hill | 2/6/4 | 7/2/3 | logistic not evaluable; Gompertz wins |
| sqrt | 8/4/0 | 8/4/0 | too close to log |
| log | 11/1/0 | 11/1/0 | — |
| pulse | 4/8/0 | 10/2/0 | too close to logistic / damped-wave |
| damped-wave | 11/0/1 | 11/0/1 | — |

**Reading** (tied to established claims):
- Exponential vs Michaelis–Menten and Logistic vs Gompertz are often `underdetermined`, even on the full graph. This matches the nesting in E-002 C5 and the inflection-position argument in E-004 C2: with 10–30 noisy points, the data often cannot separate them.
- The Logistic, Gompertz and Hill ideal boxes (5–95% transition rule) hold too few dots for 4–6-parameter fits, so they are rarely `type`. The full graph does better for all three.
- In 5 of 12 BiExponential ideal boxes, a single Exponential fits the data better. Inside that box, the slow phase looks like a plateau.

**Implication (Proposal):** a per-Type Expert trained on the current boxes is told "this is a Logistic" on windows where the data alone cannot rule out a Gompertz. It can only learn such a call from the generator's parameter ranges and sampling habits, not from the curve. Training the Experts on labeler verdicts, with `underdetermined` as its own target (E-001 C5), avoids that.

### C3: Cost (Measured, rough)

- Single-window labeling time is dominated by Hill ODE fits, whenever Hill is the target or a rival: about 1–2 s per window, against about 0.05–0.25 s for closed-form-only comparisons.
- Labeling every candidate window of a 20-dot sample costs tens of windows times that. Dataset-scale labeling needs parallelism (`n_jobs`), fewer starts, or a faster Hill path. *Open.*

### Status summary

| Claim | Status |
|---|---|
| C1 optimizer quality | Measured; LV wave form Open |
| C2 ideal boxes often not supported by their own data | Measured |
| C3 labeling cost | Measured (rough); Open |

---

## E-006: Where the evidence for a Type lives, and how to teach looking for it (2026-12-05)

**Question.** How do we frame "where the evidence for this Type lives", and teach a model to look there, without per-Type shape rules?

### C1: Where the evidence lives is defined by the deviation from the best-fitting rival (Established theory; implemented as a Proposal)

**Established basis.** Atkinson & Fedorov (1975), *Biometrika* 62:57–70 (E-001 C2). Their T-criterion scores a design by the squared deviation between the true model and the rival's best fit to it. The ability to discriminate grows where that deviation is large.

**Implemented** in `src/retrofit/labeler/evidence.py`:
- **Deviation curve:** $d_R(x) = f_{\text{true}}(x) - f_R^*(x)$, with rival $R$ fitted to the *noise-free* true curve.
- **Expected discrimination of a window $W$:** $D_R(W) = \sum_{x_i \in W} d_R(x_i)^2/\sigma^2$, summed over the sample's own dots.
- **Expected AICc margin:** plug in $RSS_T \approx (n-k_T)\sigma^2$ and $RSS_R \approx (n-k_R)\sigma^2 + D_R\sigma^2$. The result does not depend on one noise draw.
- **Evidence box** = the smallest window whose expected margin is $\ge \delta$ against every rival. A rival that cannot be evaluated on the window's dots counts as *not ruled out*, the same strict rule as `label_window`.

### C2: Evidence boxes vs generator boxes on the seed-7 samples (Measured)

- **Reproduce:** `uv run python scripts/plot_evidence_boxes.py out/evidence_boxes.png 7`.
- **Plot caveat:** the bottom panels show deviation with rivals fit on the full graph $[0,1]$, while the boxes refit rivals inside each window.

| Type (variant) | Generator box | Evidence box | Expected margins |
|---|---|---|---|
| pulse (sharp-pk) | $[0, 0.26]$, 7 dots | $[0, 0.32]$, 8 dots, one dot past the turn | damped-wave +54, biexp +43, logistic +11 |
| biexponential (sharp-elbow) | $[0, 0.57]$ | $[0.02, 0.67]$, 14 dots, reaches further into the slow phase | exponential +6, MM +29, pulse +34 |
| michaelis-menten (uptake) | $[0, 0.86]$ | **none**: no window reaches $\delta$ | — |
| exponential (pure-decay) | $[0,1]$ | **none** | — |

- **Why "none" for the last two:** against Exponential (for MM), and against BiExponential and MM (for Exponential), $|d_R|/\sigma$ stays below about 1 everywhere. On these dots the families are not separable, consistent with the nesting in E-002 C5.

**Correction note.** E-005 / plot commentary described the Pulse box as missing "the long decay". The evidence box for this sample needs only one more dot past the turn, not the decay tail. The tail is where the deviation from *biexponential* is large, but the rise and turn already separate it at $\delta = 4$.

### C3: How to teach "where to look" (Proposal, with Established supporting results)

1. **Answer keys from evidence, not shape rules.** Positive boxes come from C1 (or from noisy `label_window` verdicts), so every TYPE label is backed by the dots.
2. **Minimal pairs.** From the same curve, emit windows that include vs exclude the evidence region, with different labels (TYPE vs UNDERDETERMINED). The only difference between the two inputs is the evidence region.
   - Supporting result: Kaushik, Hovy & Lipton (2020), "Learning the Difference that Makes a Difference with Counterfactually-Augmented Data", *ICLR* ([arXiv:1909.12434](https://arxiv.org/abs/1909.12434)). Models trained on original plus minimally-revised counterfactual examples were less sensitive to spurious features. That study is in NLP; transfer to curves is an assumption to test.
3. **Dense target for the Finder.** Train the Finder to predict, per point along the path, the evidence weight $\min_R d_R(x)^2/\sigma^2$ (or per-rival weights). Boxes are then drawn around high-evidence mass, so the Finder learns *where to look*, not a fixed box shape.
4. **Non-separable pairs get an honest label.** Where no window reaches $\delta$ (MM vs Exponential here), the key says `UNDERDETERMINED`, or the pair is merged into a family label. Forcing a Type there would teach the generator's priors (E-005 C2).
5. **Link to active sampling.** The same deviation curve marks where a *new* measurement would discriminate most. This is the original purpose of T-optimal design, and could drive `next_sample_t`.

### C4: Cost (Measured, rough)

- The seed-7 plot (4 samples, every candidate window, dense rival refits) took about 3 min. No Hill rivals were involved.
- *Open:* speed up (fewer starts, reuse fits across nested windows, parallelism) before dataset-scale use.

### Status summary

| Claim | Status |
|---|---|
| C1 evidence = deviation from best rival (T-optimality) | Established basis; implemented |
| C2 evidence boxes vs generator boxes | Measured (one seed, 4 Types) |
| C3 teaching recipe | Proposal (C3.2 has NLP precedent) |
| C4 cost | Measured (rough); Open |

---

## E-007: Evidence worksheets per Type, measured (2026-12-05)

**Question.** Can the generator emit, for every Type, worksheets whose box is (1) exactly the evidence, (2) slightly wider, (3) slightly narrower, (4) unrelated (featureless stretch or another Type's curve), with labels that follow from the math and not from how the box was drawn?

**Method (Proposal, implemented).** `labeler/worksheets.py`, `scripts/make_evidence_worksheets.py 8 0`, `scripts/summarize_evidence_definitions.py`.
- The label of every sheet is computed by the expected-margin rule of E-006: rivals fitted to the noise-free truth at the sampled dots (T-criterion, Atkinson & Fedorov 1975), $D_R=\sum (f-f_R^*)^2/\sigma^2$.
- The *kind* records how the box was sampled. The *label* records what the dots support. A mismatch between the two is information, not an error.

### C1: Changes needed before the numbers meant anything (Derived)

1. **Linear limits.** Exponential, Log and Sqrt are written as $a + s\,g_b(x)$ with $g_b(x)\to x$ as $b\to0$ (`families.py`). With the earlier bounds, these families could not approach a line, which made Linear look falsely separable.
2. **Nested parsimony.** With the limit included, Linear is nested in all three. For nested models the AIC preference for the smaller one is capped near 2 when the extra parameter is uninformative (Arnold 2010, *J. Wildl. Manage.* 74:1175–1178), so a nested rival can never be beaten by $\delta=4$. `required_margin` uses 0 against nesting rivals (`NESTED_IN`).
3. **Unevaluable rivals.** A rival with $n\le k+1$ has undefined AICc. It is now counted as *not ruled out* ($-\infty$ margin), not as beaten.
4. **Target misfit.** The target is no longer assumed to contain the truth: $D_T$ (target fitted to the truth at the dots) is added to its expected RSS. This matters for variants outside the fitted form (delayed ramp, LV-type waves).

### C2: Kind × label table (Measured)

8 curves per Type, seed 0, $\delta=4$; `out/ew_final.jsonl` (regenerable; `out/` is gitignored). Cells are TYPE / UNDERDETERMINED / INVALID.

| kind | TYPE | UNDET. | INVALID |
|---|---|---|---|
| exact | 60 | 0 | 0 |
| wider | 42 | 1 | 0 |
| narrower | 0 | 54 | 5 |
| featureless | 0 | 30 | 19 |
| other-type | 18 | 16 | 54 |
| non-separable | 0 | 26 | 2 |

- *exact* is TYPE by construction. *narrower* never reaches TYPE, which confirms minimality on these curves.
- **wider is not guaranteed TYPE.** One pulse sheet (`pulse-3639398305-wider`) dropped to a damped-wave margin of 3.97: the added dots were copied better by the rival than they helped the target. The expected margin is not monotone in the window. The exact box is minimal, not a nested core of every larger TYPE window.
- **featureless** never reaches TYPE. 19 of 49 are INVALID: on those stretches a rival is *better* than the target by $\delta$, so a featureless stretch is not always neutral.
- **other-type TYPE (18 cases)** are local look-alikes: a box on a different Type's curve where the target fits as well as the truth. Pairs: exponential on biexponential ×4, linear on exponential ×3, linear on sqrt ×3, logistic on hill ×2, damped-wave on hill ×2, and one each of MM/gompertz, gompertz/hill, sqrt/gompertz, pulse/damped-wave. These are not label noise: by the T-criterion they carry no evidence against the target. They are the reason a box verdict needs context from the Composer.

### C3: Per-Type separability and evidence size (Measured)

| Type | separable | median dots | median width | binding rival at the exact box | blocks separation |
|---|---|---|---|---|---|
| linear | 8/8 | 6 | 0.28 | exponential ×5, sqrt ×3 | – |
| exponential | 7/8 | 7 | 0.20 | MM ×7 | MM ×1 |
| log | 7/8 | 8 | 0.50 | exponential ×5, sqrt ×2 | exponential ×1 |
| sqrt | 4/8 | 11 | 0.66 | log ×4 | log ×4 |
| michaelis-menten | 6/8 | 13 | 0.98 | exponential ×6 | exponential ×2 |
| biexponential | 2/8 | 8 | 0.91 | exponential ×2 | exponential ×6 |
| logistic | 3/8 | 9 | 0.82 | gompertz ×3 | gompertz ×4, hill ×1 |
| gompertz | 1/8 | 12 | 0.85 | logistic ×1 | logistic ×6, hill ×1 |
| hill | 6/8 | 15 | 0.78 | logistic ×6 | logistic ×2 |
| pulse | 8/8 | 8 | 0.59 | logistic ×8 | – |
| damped-wave | 8/8 | 9 | 0.69 | logistic ×8 | – |

- Width is a fraction of the curve's time span. "Dots" counts distinct sample times.
- The target-misfit fix (C1.4) left damped-wave at 8/8.
- Look-alike pairs that block separation: logistic↔gompertz, biexp→exponential, sqrt↔log, MM↔exponential. Each has a known nesting or limit relation (type_evidence_definitions.md Part A). Whether the measured rates match the literature's identifiability conditions is the subject of `docs/research/` (in progress).

### C4: Cost (Measured)

- Seconds per 8 curves on 4 cores: linear 1, sqrt 9, biexp 9, MM 11, exponential 20, pulse 62, damped-wave 80, hill 69, log 79, gompertz ~270, logistic ~300.
- The sigmoid families dominate. This sets the budget for scaling the worksheet set; heavy runs can move to a Colab instance.

### Status summary

| Claim | Status |
|---|---|
| C1 parameterization, parsimony, unevaluable rivals, target misfit | Derived; parsimony cap is Established (Arnold 2010) |
| C2 kind×label behaviour | Measured |
| C2 non-monotone margin under widening | Measured (1 case) |
| C3 separability per Type | Measured, n=8 per Type; small sample |
| C4 cost | Measured |

## E-008: Real biomedical test sets, used for testing only (2026-12-05)

**Question.** Which real biomed, pharma or synbio systems should be held out strictly for testing?

### C1: Real measured sparse PK data with accepted structures (Established datasets)

- **Theophylline (`Theoph`, R `datasets`).**
  - 12 subjects given oral doses; serum concentration at 11 time points over 25 h.
  - Source: Boeckmann, Sheiner & Beal (1994), *NONMEM Users Guide*. Analysed with a first-order absorption/elimination open model (`SSfol`; Pinheiro & Bates 2000).
  - Expected structure: **Pulse (Bateman)**.
  - [R doc](https://search.r-project.org/R/refmans/datasets/html/Theoph.html).
- **Indomethacin (`Indometh`, R `datasets`).**
  - 6 subjects given an IV injection; 66 rows in total.
  - Source: Kwan et al. (1976), *J. Pharmacokinet. Biopharm.* 4:255–280.
  - Expected structure: **BiExponential** (two-compartment IV). *That this is the accepted model is from memory, not re-verified.*
  - [R doc](https://search.r-project.org/R/refmans/datasets/html/Indometh.html).
- **Caveat:** "accepted structure" means the model the literature fits. It is not ground truth. Report *agreement with literature*, not accuracy in the strict sense.

### C2: Real growth and oscillation data (Established sources; data availability not checked)

- **Bacterial growth.** Zwietering et al. (1990), *Appl. Environ. Microbiol.* 56:1875–1881, compared logistic, Gompertz, Richards, Schnute and Stannard on *Lactobacillus plantarum*; the modified Gompertz was adequate. Expected: **Gompertz** (Logistic as a close rival).
- **p53 single-cell oscillations.** Geva-Zatorsky et al. (2006), *Mol. Syst. Biol.* 2:2006.0033.
  - Some cells oscillated *undamped* for at least 3 days.
  - Amplitude varied far more than period.
  - **Use:** a damped-wave and out-of-distribution test. Sustained oscillation is not in the current catalogue, so `none_found` or `UNDERDETERMINED` is a correct outcome.

### C3: Curated mechanistic models with known structure (Established resource)

- BioModels (Malik-Sheriff et al. 2020, *Nucleic Acids Res.* 48:D407–D415): about 2000 models, about 800 manually curated so that they reproduce their publications' figures.
- **Protocol:**
  1. Simulate a curated model (PK/PD, glucose–insulin, synthetic gene circuits such as repressilator or toggle-switch designs).
  2. Sample 10–30 points with noise.
  3. Score against the model's own structure.
- These are realistic and *not* produced by our generator, so they test for overfitting to generator priors (E-005 C2).
- Specific BioModels IDs are not recorded yet. *Open.*

### C4: Holdout discipline (Established)

- Reusing a holdout during adaptive analysis inflates the risk of spurious results. Dwork et al. (2015), "The reusable holdout", *Science*; companion paper [arXiv:1506.02629](https://arxiv.org/abs/1506.02629).
- **Rules:**
  - Freeze the test sets.
  - Do not tune $\delta$, misfit thresholds, generator ranges or channel choices on them. Tune on a separate dev set: generated data, or BioModels entries not in the test list.
  - Before running, write down the expected structure for each test case, from its source paper.

### Status summary

| Claim | Status |
|---|---|
| C1 Theoph and Indometh as PK tests | Established datasets; expected structures from literature |
| C2 growth / p53 as tests | Established sources; data access Open |
| C3 BioModels simulate-and-sample | Established resource; Proposal |
| C4 frozen holdout | Established |
