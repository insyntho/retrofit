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
