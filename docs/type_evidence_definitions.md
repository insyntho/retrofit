# Type Evidence Definitions

**Rule:** the evidence for a Type lives wherever its look-alikes cannot copy it.

Formally, the evidence against rival $R$ at a sampling point $x$ is $d_R(x)^2/\sigma^2$, where $d_R = f_{\text{true}} - f_R^*$ and $f_R^*$ is $R$ fitted to the true values *at the sampled points* (Atkinson & Fedorov 1975, the T-criterion). A box is a TYPE box when the evidence inside it beats every rival (`labeler/evidence.py`; evidence log E-006, E-007).

This file has two halves:
- **Part A** says *why* the evidence sits where it does, from the equations. Status: Established by algebra.
- **Part B** says *how much* evidence a typical generated curve carries, measured with the worksheet generator. Status: Measured.

---

## Part A: Where each Type differs from its rivals (Established by algebra)

**The phase-plane view.** For a one-state autonomous ODE $u' = f(u)$, the Type *is* its rate law $f$ (`curve_geometry_reference.md`, Lens 2). Two Types can only be told apart at heights $u$ where their $f$ differ by more than the noise allows. All forms below are the parameterizations used in `labeler/families.py`.

| Type | Form (window time $x$) | Rate law $u' = f(u)$ |
|---|---|---|
| Linear | $a + s x$ | $f = s$ (constant) |
| Exponential | $a + s\,\frac{1-e^{-kx}}{k}$ | $f = k(u_\infty - u)$, a straight line in $u$ |
| Log (Elovich) | $a + s\,\frac{\ln(1+bx)}{b}$ | $f = s\,e^{-(b/s)(u-a)}$, exponential decay in $u$ |
| Sqrt | $a + \frac{2s}{b}(\sqrt{1+bx}-1)$ | $f = \frac{s}{1 + b(u-a)/(2s)}$, hyperbolic in $u$ |
| Michaelis–Menten | Wright-ω closed form | $f = -\frac{Vu}{K+u}$ |
| Logistic | $c + \frac{K}{1+e^{-r(x-m)}}$ | $f = r\,u'(1 - u'/K)$ with $u' = u - c$; parabola peaking at half height |
| Gompertz | $c + K e^{-e^{-r(x-m)}}$ | $f = r\,u'\ln(K/u')$ with $u' = u - c$; arch peaking at $K/e \approx 0.37K$ |
| Hill | ODE | $f = k_b + V\frac{u^n}{K^n+u^n} - d\,u$ |

**Two-state Types:**
- **BiExponential:** $P e^{-k_s x} + N e^{-(k_s+\Delta)x}$ with $P, N \ge 0$. In $(x, \ln u)$ it is two straight pieces joined by a convex elbow (Lens 3).
- **Pulse (Bateman):** $P e^{-k_s x} - N e^{-(k_s+\Delta)x}$ with $P, N \ge 0$. It rises from near zero, has one maximum, then decays. It shares a functional family with BiExponential, differing only in the sign of the fast term (E-004 C2).
- **DampedWave:** $c + A e^{-zx}\cos(\omega x + \varphi)$, a linear second-order system. It crosses its equilibrium and has several extrema. Its phase portrait spirals, i.e. has non-zero loop area (Lens 2).

**Why straight lines are special.** With the $b\to0$ limit included, Exponential, Log and Sqrt each contain the straight line. So Linear is *nested* in them (`NESTED_IN` in `families.py`). Evidence *for* a line is evidence of *no curvature*. AIC can favour the simpler of two nested models by only about 2 units at most, because an uninformative extra parameter costs only its penalty (Arnold 2010, *J. Wildl. Manage.* 74:1175–1178). The labeler therefore applies parsimony (pass at margin ≥ 0) only against nesting rivals.

### Pairwise: where the evidence lives

| Target | Rival | They differ where… | So the box must contain… |
|---|---|---|---|
| Linear | Exponential / Log / Sqrt | any curvature: $f$ varies with $u$ | a long enough straight stretch; parsimony decides |
| Exponential | Michaelis–Menten | $u \gtrsim K$: MM saturates toward the constant rate $-V$; for $u \ll K$, MM *is* first-order | high-concentration points, if $K$ is within the observed range; otherwise inseparable |
| Exponential | BiExponential | where a second rate appears (log-space elbow) | both sides of the elbow, if one exists |
| Exponential | Log | late times: the Log slope decays as $e^{-cu}$, the Exponential slope linearly in $u$ | a wide height range |
| BiExponential | Exponential | the log-space elbow between the fast and slow phases | fast phase, elbow, and enough of the slow phase |
| BiExponential | Pulse | the initial segment: the sign of the fast term (falls vs rises) | the first points |
| Michaelis–Menten | Exponential | the transition from zero-order to first-order around $u \approx K$ | points above *and* below $K$ |
| Michaelis–Menten | Linear | the bend where the rate drops from $-V$ | the drop-off region |
| Logistic | Gompertz | where the maximum slope sits relative to the plateaus ($K/2$ vs $K/e$) | the max-slope point plus enough of *both* plateaus to pin them |
| Logistic | Hill | the foot of the rise: Hill has basal production and a threshold | the lift-off region |
| Gompertz | Logistic | same as Logistic vs Gompertz | same |
| Hill | Logistic / Gompertz | the switch: slow basal creep, then an abrupt rise | creep, onset, and the approach to the top |
| Sqrt | Log | how fast the slope decays with height (hyperbolic vs exponential) | a wide height range |
| Log | Sqrt | same | same |
| Pulse | BiExponential | the rise from near zero | the first rising points |
| Pulse | Logistic | the decline after the maximum (Logistic is monotone) | the maximum and some decline |
| Pulse | DampedWave | the absence of a second extremum or undershoot | enough of the decline to show no turn-back |
| DampedWave | Pulse / Logistic / Hill | a second extremum, or a crossing of the equilibrium | at least one turn-back |

Sources for the Part A facts:
- Logistic $K/2$ and Gompertz $K/e$: Tjørve & Tjørve 2017, *PLOS ONE*.
- Michaelis–Menten linear limit at $u \ll K$: E-002 C5.
- Lens 2 and Lens 3: `curve_geometry_reference.md`.
- The other rate laws are derived by differentiating the forms above.

---

## Part B: Measured evidence on generated curves (Measured)

Source: evidence log **E-007**. Produced by `scripts/make_evidence_worksheets.py 8 0` and `scripts/summarize_evidence_definitions.py`. 8 curves per Type, $\delta = 4$.

| Type | Evidence lives… (Part A) | separable | median box width | who copies it best |
|---|---|---|---|---|
| Exponential | constant log-slope over a modest span | 7/8 | 0.20 | MM |
| Linear | any long straight stretch (parsimony) | 8/8 | 0.28 | exponential, sqrt |
| Log | wide height range, late slope decay | 7/8 | 0.50 | exponential, sqrt |
| Pulse | rise from zero + peak + some decline | 8/8 | 0.59 | logistic |
| Sqrt | wide height range | 4/8 | 0.66 | log |
| DampedWave | at least one turn-back | 8/8 | 0.69 | logistic |
| Hill | creep, onset, approach to top | 6/8 | 0.78 | logistic |
| Logistic | max slope + both plateaus | 3/8 | 0.82 | gompertz |
| Gompertz | max slope + both plateaus | 1/8 | 0.85 | logistic |
| BiExponential | both sides of the log-space elbow | 2/8 | 0.91 | exponential |
| Michaelis–Menten | above and below $K$ | 6/8 | 0.98 | exponential |

Reading the table:
- Types whose evidence is a *local* signature (constant log-slope, a turn-back) get small boxes. Types whose evidence is a *relation between distant parts* of the curve (where the inflection sits between the two plateaus, the slope at high vs low concentration) need nearly the whole curve.
- When "separable" is low, the generator draws many curves on which the look-alike truly copies the Type at this noise and density. Those curves are emitted as `non-separable` worksheets, so the Expert learns "cannot tell" instead of a false TYPE.
- Literature checks of these rates, per family, are in `docs/research/`.
