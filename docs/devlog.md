# Devlog

Running log of design conversations: the thinking, the decisions, and what is still open.
Tags follow `training_design_notes.md`: **Decision**, **Proposal**, **Open question**.
Newest entry first.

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
