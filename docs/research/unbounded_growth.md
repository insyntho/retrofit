# Research note: the unbounded-growth family (Linear, Log/Elovich, Sqrt/parabolic)

Date: 2026-12-05. Scope: what the evidence for **Linear**, **Log** and **Sqrt** is, where it sits on a curve, and how a box and an Expert should look for it. Rivals: each other, Exponential and Michaelis–Menten (`CONFUSABLE_NEIGHBORS` in `src/retrofit/generator/recipes.py`). No code was changed.

**Status labels** (as in the evidence-log Protocol, plus two used here):
- **Established**: a theorem or textbook result, cited.
- **Literature**: a statement made in a peer-reviewed source, quoted.
- **Derived**: our algebra, shown here.
- **Measured**: a number from this codebase or a scratch script; the code is shown.
- **Conjecture**: plausible but not sourced or tested.
- **Proposal**: a design choice built on the claims it lists.

**Source-access note.** encyclopediaofmath.org returned HTTP 502 on every request during this session (six attempts, 2026-12-05). No EoM page could be quoted, so the standard facts below are cited to other sources or derived directly. Some papers were behind paywalls or blocked by the proxy. For those, the quote is taken from the abstract or from the search snippet, and this is noted at each use.

---

## 0. The decision-relevant findings in one page

1. **One axis holds all four Types (Derived, §1).** Linear, Sqrt, Log and Exponential are four points on a single one-parameter shape family, $g_\lambda(x) = \frac{(1+bx)^\lambda-1}{b\lambda}$, at $\lambda = 1, \tfrac12, 0, -\infty$. Pseudo-second-order (PSO) kinetics sits at $\lambda=-1$. In the phase plane, the dimensionless rate-law invariant $J = f f''/f'^2$ is constant along every trajectory: Exp 0, Log 1, Sqrt 2. Matched at the window start, the three curved Types agree in value, slope **and curvature**, and first differ at **third order** in time. Linear differs from all of them at second order.
2. **The Log and Sqrt evidence boxes are "anchor + lever arm" (Measured, §5).**
   - In all 11 separable seed-0 curves, the evidence box starts at the first dot.
   - Searching only windows anchored at the first dot reproduces **11/11 measured box ends exactly** and **5/5 non-separable verdicts**.
   - Dropping the first dot removes about 90% of the discriminating evidence. Dropping the last dot removes 25–60%.
   - The evidence is **not local**. The box must span a slope drop: about 7–40× for Log and about 17–30× for Sqrt at the generator's noise levels.
3. **Sqrt vs Log is asymmetric (Measured, §4.3).** The Log family copies Sqrt well, but the Sqrt family copies Log badly. Even at infinite curvature, Sqrt departs from the best Log by only about 1.8–2.5% of its amplitude (RMS). So a Sqrt curve is **never** separable from Log when $A/\sigma \lesssim 25\sqrt{20/n}$, however curved it is.
4. **Sqrt 4/8 is expected (Measured, §4.4).**
   - A 300-curve Monte Carlo over the generator prior predicts 54% separable for Sqrt and 90% for Log. The measured rates are 4/8 and 7/8.
   - For Sqrt the binding rival is Log in 300/300 draws. For Log it is Exp in 278/300 draws and Sqrt in the rest.
   - The prediction matches each of the 16 measured curves (16/16).
5. **The current Linear TYPE verdicts are produced by the AICc small-sample term, not by the data (Measured, §2.5).**
   - All 8 Linear boxes have exactly 6 dots, the smallest count at which a 3-parameter rival can be evaluated.
   - The rising-line margin is exactly 28.274, which is the AICc penalty difference at $n=6$.
   - The same rule labels **6-dot windows of strongly curved Log and Sqrt curves as Linear TYPE**, with margins of 15–28.
   - It also labels a delayed-ramp window that straddles the onset kink as Linear TYPE. A straight line misfits that window by $D_T = 16$, but no rival in the list is convex.
   - Evidence *for* a line is evidence of *no curvature*. That is an equivalence question (Schuirmann 1987; Kroll & Emancipator 1993), and it needs long, high-SNR boxes.
6. **Generator (§7).**
   - About 46% of current Sqrt draws are honest UNDERDETERMINED cases: $A/\sigma<45$ or modest curvature.
   - The Sqrt prior never draws a mildly curved Sqrt (the dimensionless curvature $B \ge 16$).
   - Log is underdetermined mainly when $B \lesssim 10$ and $A/\sigma \lesssim 45$.
   - The falling-Linear and delayed-ramp variants test the sign constraint ($s\ge0$) and the missing convex rival rather than curvature.

---

## 1. Common frame: a single shape axis (Derived)

### 1.1 The families as written in `labeler/families.py`

Each Type is fit on window time $x\in[0,1]$ as $u = a + s\,g_b(x)$, with $g_b(x)\to x$ as $b\to 0$:

| Type | $g_b(x)$ | Rate law $u' = f(u)$ (with $v = u-a$) | Slope ratio across $[0,1]$, $\rho = u'(0)/u'(1)$ |
|---|---|---|---|
| Linear | $x$ | $f = s$ | 1 |
| Sqrt | $\frac{2}{b}(\sqrt{1+bx}-1)$ | $f = \dfrac{s}{1 + b v/(2s)}$ | $\sqrt{1+B}$ |
| Log | $\frac1b\ln(1+bx)$ | $f = s\,e^{-b v/s}$ | $1+B$ |
| Exponential | $\frac1k(1-e^{-kx})$ | $f = s - k v$ | $e^{K}$ |

Here $B=b\cdot x_{\max}$ (or $K = k\,x_{\max}$) is the dimensionless curvature of the window. Fitting is affine in $(a,s)$, so for a given design the **shape** of a window depends only on $B$. Everything about discrimination is a function of $B$, the number of dots $n$, their placement, and the window SNR $A/\sigma$ (Derived). The code also bounds $s\ge 0$ for Log and Sqrt (they only rise), while Exponential has a signed $s$ (Measured, by reading `FAMILIES`).

### 1.2 One family, four points: $g_\lambda(x) = \frac{(1+bx)^\lambda - 1}{b\lambda}$ (Derived)

- $\lambda = 1$ gives $x$ (**Linear**). $\lambda=\tfrac12$ gives $\frac2b(\sqrt{1+bx}-1)$ (**Sqrt**).
- $\lambda\to0$ gives $\frac1b\ln(1+bx)$ (**Log**).
- $\lambda=-1$ gives $\frac{x}{1+bx}$. This is the hyperbola of **pseudo-second-order** kinetics.
- $\lambda\to-\infty$ with $b\lambda\to -k$ gives $\frac1k(1-e^{-kx})$ (**Exponential**).

This is the Box–Cox power transform (Box & Cox 1964) applied to the "effective time" $1+bx$. Along this axis:
- **Rate law.** Eliminating $x$ gives $f(u) = s\left(1+\frac{b\lambda v}{s}\right)^{p}$ with $p = \frac{\lambda-1}{\lambda}$. That is a power-law rate in height: $p=-1$ for Sqrt (the parabolic law $u'\propto 1/u$), $p\to\infty$ for Log (an exponential rate in $u$), $p=2$ for PSO, $p=1$ for first order, and $p=0$ for Linear.
- **Phase-plane invariant.** $J \equiv f f''/f'^2 = (p-1)/p = 1/(1-\lambda)$, so Exp 0, PSO ½, **Log 1, Sqrt 2**, and Linear ∞ (degenerate, $f'=0$). Check: for $f=e^{-cv}$, $f''=c^2f$ and $f'=-cf$, so $J=1$. For $f=(1+cv)^{-1}$, $J=2$. $J$ does not depend on $u$, so each Type is a straight line through the origin in the $(f,\,f'^2/f'')$ sense. Equivalently, the **slope-decay length** $\ell(u) \equiv -f/f'$ satisfies $d\ell/du = J-1$: **+1 for Sqrt, 0 for Log, −1 for Exp**.
- **Linearizing power of the slope.** $f^{q}$ is linear in $u$ with $q = \lambda/(\lambda-1)$. That gives $q=-1$ for Sqrt (1/slope is linear in height), $q=0$ for Log (ln slope is linear in height), $q=\tfrac12$ for PSO, and $q=1$ for Exp (slope is linear in height).
- **Michaelis–Menten (uptake form)** has $f = VS/(K+S)$ with $S$ falling as $u$ rises. That gives $J = -2S/K \le 0$, so MM lies on the **Exp side** of the axis and is never closer to Log than Exp is. This agrees with the measured Log worksheets: the MM margin was at least the Exp margin on all 8 curves (`out/ew_final.jsonl`, Measured).

### 1.3 Series around the window start (Derived; checked with sympy)

Match the curvature at $x=0$ (Sqrt uses $c = 2b$, Exp uses $k=b$). Then:

$$\begin{aligned}
g_{\text{Sqrt}} &= x - \tfrac{b}{2}x^2 + \tfrac{b^2}{2}x^3 - \tfrac{5b^3}{8}x^4 + \dots\\
g_{\text{Log}} &= x - \tfrac{b}{2}x^2 + \tfrac{b^2}{3}x^3 - \tfrac{b^3}{4}x^4 + \dots\\
g_{\text{Exp}} &= x - \tfrac{b}{2}x^2 + \tfrac{b^2}{6}x^3 - \tfrac{b^3}{24}x^4 + \dots
\end{aligned}$$

$$g_{\text{Sqrt}} - g_{\text{Log}} = \tfrac{b^2x^3}{24}(4 - 9bx)+\dots,\qquad g_{\text{Log}} - g_{\text{Exp}} = \tfrac{b^2x^3}{24}(4 - 5bx)+\dots$$

- With matched curvature, all three agree in value, slope and curvature. They first differ at **third order**, and at that order Log sits exactly midway between Sqrt and Exp ($\tfrac12, \tfrac13, \tfrac16$).
- The general third-order coefficient is $\beta^2\frac{2-\lambda}{6(1-\lambda)}$, where $\beta=(1-\lambda)b$ is the matched curvature.
- This agrees with the observation by Wu, Tseng & Juang (2009) that "the characteristic curve of Elovich equation was between those of Lagergren's first-order equation and intraparticle diffusion model" (Literature).
- In the phase plane the same statement is: $f/s = 1 - \beta v + \tfrac{J}{2}\beta^2 v^2+\dots$ with $J = 0, 1, 2$. The rate laws agree at first order in height and differ at second.

**What a 3-parameter rival can absorb (Derived).**
- A rival with $(a, s, b)$ can match the 0th, 1st and 2nd-order terms. Its residual against the target is therefore driven by the **cubic** discrepancy, orthogonalized against $\{1, x, x^2\}$, i.e. the shifted Legendre $P_3$ component.
- On a uniform continuous design over $[0,1]$, $\mathrm{RMS}(x^3 - \text{best quadratic}) = 1/(20\sqrt7) \approx 0.019$.
- At small $B$, the Sqrt–Log residual RMS is therefore about $A\,B^2/320$. The evidence $D = n\,\mathrm{RMS}^2/\sigma^2$ grows like **$B^4$**.
- Against Linear, the discrepancy is the quadratic term. $\mathrm{RMS}(x^2-\text{best line}) = 1/(6\sqrt5)\approx0.075$, so the residual is about $A\,B/27$ and $D\propto B^2$.
- This is the algebraic reason why Linear is easy to reject, while Sqrt vs Log needs a long lever arm.
- Atkinson & Fedorov (1975) define the discrimination criterion as the rival's best-fit residual. For discriminating polynomial models that differ in their top coefficient, Dette, Melas & Shpilev (2012) construct T-optimal designs from Chebyshev-type support points, which include both ends of the interval (Literature, abstract). The polynomial result carries over to our families only by analogy, through the cubic leading term (Conjecture).

---

## 2. Linear

### 2.1 Definition (Established / Derived)

- **Rate law.** $u' = s$, a zero-order rate. It has no characteristic height scale: $f'(u)=0$, so $\ell$ and $J$ are undefined.
- **Origin.** It is the $b\to0$ limit of Sqrt, Log and Exp (`NESTED_IN[LINEAR]`), and the short-time limit of each of them.
- For example, the Deal–Grove law has a "linear mode [that] occurs initially when $t+\tau$ is small" (Wikipedia, *Deal–Grove model*, quoting Deal & Grove 1965). In the phase plane, Linear is a horizontal line.
- **Generator variants** (`recipes.py`):
  - *rising*: $y_0\in[0.05,0.45]$, total rise 0.6–3.0.
  - *falling*: the line drops by 35–85% of $y_0$.
  - *delayed-ramp*: $y_0 + k\max(t-\tau_{on},0)$ with $\tau_{on}\in[0.18,0.42]$. This variant is **not autonomous** and has a $C^0$ kink (evidence log E-004 C3).

### 2.2 Diagnostic transform: lack-of-fit and "how linear" (Literature / Established)

- **Lack-of-fit F-test.** NIST/SEMATECH *e-Handbook*, §4.4.4.6 (<https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd446.htm>, from the search snippet): "replicate measurements made under identical experimental conditions are required to carry out a lack-of-fit test". The test is the ratio of the "mean square for lack-of-fit" to the "mean square for pure error".
  - Most of our sheets have no replicates (3 of 4 sampling styles), so the classic test only applies to the `replicates` style.
  - Its null hypothesis is "the line is adequate". Failing to reject is not evidence for linearity.
- **A quantitative linearity measure.** Kroll & Emancipator (1993, *Clin. Chem.* 39:405, PubMed 8448849) write: "We define linearity as a measure of how well a first-order (linear) polynomial fits the data compared with a higher-order (nonlinear) polynomial. The major property of a linear polynomial is that the first derivative is a constant." They criticize the lack-of-fit approach because it "depends on the precision of the method, is not necessarily conclusive, and fails to be quantitative" (Literature). Their nonlinearity measure is the root-mean difference between the first-order and the higher-order fit.
- **Equivalence (TOST).** Schuirmann (1987, DOI 10.1007/BF01068419) introduced the two one-sided tests procedure. Equivalence is claimed only when the confidence interval of a difference lies inside a pre-set tolerance (Literature, bibliographic; the abstract was not retrieved). Applied to curvature, "no curvature" becomes: the upper confidence bound on |slope change across the box| lies below a tolerance $\delta_s$ (Proposal).

### 2.3 Per-rival discrimination (Derived + Measured)

- **Against Sqrt, Log and Exp alike**, the evidence is the second-order term, i.e. the fractional slope drop $\delta_s = 1 - u'(\text{end})/u'(\text{start})$ across the box.
- At a matched $\delta_s$, the three curved families sit at the same distance from a line. Normalized RMS residual $r$ from the best line (Measured; `lin.py` below):

| dots | $\delta_s=0.10$ | $\delta_s=0.25$ | $\delta_s=0.50$ | $A_w/\sigma$ needed for $D=4$ at $\delta_s=0.25$ |
|---|---|---|---|---|
| 6 | 0.0053 | 0.0143 | 0.033–0.034 | 57 |
| 10 | 0.0047 | 0.0128 | 0.030–0.031 | 49 |
| 20 | 0.0043 | 0.0117 | 0.027–0.028 | 38 |

  (The three family values agree to 3 significant figures except at $\delta_s = 0.5$.) In practice $r\approx\delta_s/20$, so to rule out a slope change $\delta_s$ at $D\ge4$ you need $A_w/\sigma \gtrsim 40/(\sqrt n\,\delta_s)$ (Derived from the Measured table).
- **Falling lines.** Log and Sqrt have $s\ge0$, so they cannot fall. Their margins against a falling line (41–51) measure the **sign constraint**, not curvature. Exponential (signed $s$) is the only real rival there; its margin was 28.274 on every falling curve (Measured, `ew_final.jsonl`).

```python
# lin.py (scratch): residual of a curved family from the best line at matched slope drop ds
rho = 1/(1-ds); B = {"log": rho-1, "sqrt": rho**2-1, "exp": np.log(rho)}[fam]
y = g(x, B); y = (y-y[0])/(y[-1]-y[0]); r = sqrt(rss_line(x, y)/n)
```

### 2.4 Identifiability (Established + Measured)

- Linear is nested in all three curved rivals, so a curved rival can always reproduce a line ($D_R=0$). The AICc margin of the line is then penalty only.
  - Arnold (2010) shows this penalty-only margin is about 2 for large $n$.
  - At small $n$ the AICc correction $2k(k+1)/(n-k-1)$ (Hurvich & Tsai 1989) makes it much larger.
- **Expected margin of a line over a nesting rival** with $D=0$, using the code's convention $k = k_{\text{model}} + 1$ (Derived): $n\ln\frac{n-3}{n-2} + 2 + \frac{40}{n-5} - \frac{24}{n-4}$.

| $n$ | 6 | 7 | 8 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|
| margin | 28.27 | 12.2 | 7.4 | 4.6 | 2.8 | 2.3 |

  At $n=6$ this matches the measured 28.274 exactly.

### 2.5 Box rule: what the current rule produces (Measured), and an alternative (Proposal)

**Measured (seed 0, `out/ew_final.jsonl`).**
- All 8 Linear "exact" boxes have **6 dots**, which explains the median width of 0.28.
- Rising line: every margin equals 28.274, i.e. pure penalty.
- Delayed ramp: margins of 29.7–29.8 for all three rivals. The box for curve 3685993406, $[0, 0.425]$, contains the onset at $\tau_{on}=0.262$, and a straight line misfits its 6 dots by $D_T = 16.0$. It is still TYPE, because Sqrt, Log and Exp are all concave and cannot bend the other way either.
- The same rule applied to curved curves (project `expected_window`, target LINEAR):

| curve | 6-dot window | label | margins (sqrt / exp / log) |
|---|---|---|---|
| log 2113065688 | [0.71, 1.00] | TYPE | 28.3 / 28.3 / 28.3 |
| log 2113065688 | [0.00, 0.29] (most curved part) | TYPE | 17.1 / 17.5 / 15.1 |
| sqrt 4241402232 | [0.25, 1.00] | TYPE | 26.9 / 26.9 / 26.9 |
| sqrt 4241402232 | [0.00, 0.04] | TYPE | 28.2 / 28.2 / 28.2 |

```python
# boxes.py part (3): project code, unchanged
lo, hi = window_edges(dots, i, j)                     # 6 consecutive dots
w = expected_window(smp.truth.time, smp.truth.height, dots, ShapeType.LINEAR, lo, hi,
                    noise=smp.truth.noise)
w.label(4.0), w.margins
```

**Reading (neutral).**
- Under the current rule, a Linear TYPE verdict means "with 6 dots, a 4-parameter rival is not worth its AICc correction". It does not mean "this stretch has no curvature". This is a property of AICc at $n\approx k+2$ (Hurvich & Tsai 1989), combined with the parsimony rule against nesting rivals (Arnold 2010).
- It is consistent with E-002 C5: Types nest, so "exactly one expert says TYPE" cannot hold.

**Proposal: an equivalence box for Linear.**
- TYPE requires the expected margin of Linear over the *minimally curved* rival to be at least δ. That rival is a member of each curved family with its slope drop fixed at a tolerance $\delta_s^{tol}$ (e.g. 0.25).
- In T-criterion form: $D_{tol} = n\,r(\delta_s^{tol})^2 (A_w/\sigma)^2 \ge D^*$. This is TOST-like (Schuirmann 1987) and uses Kroll & Emancipator's nonlinearity measure as the distance.
- **Prediction.** With the generator's $A/\sigma\in[22,200]$ and 9–26 dots, most Linear boxes would grow to about 0.6–1.0 of the curve. Linear boxes on Log/Sqrt curves would vanish wherever the whole-box slope drop exceeds the tolerance.
- **Kinks.** Add a convex or hinge rival, or label kink-straddling windows separately (open decision E-004 C3).

### 2.6 Expert features for Linear (Proposal)

- Chord slopes of the first and last thirds of the box: $\hat\delta_s$ and its standard error from $\sigma$ and the dot spacing.
- The Kroll–Emancipator RMS(line − quadratic) / $\sigma$.
- $A_w/\sigma$ and $n$, so the Expert can tell "flat because small" from "flat because straight".
- The sign of the curvature (a convex window means a kink or an onset, not Linear).

---

## 3. Log (Elovich)

### 3.1 Definition and origin (Literature + Derived)

- **Elovich (Roginsky–Zeldovich) rate law: $dq/dt = a\,e^{-\alpha q}$.** A Hokkaido paper citing Low (1960, *Chem. Rev.* 60:267) writes it as "dq/dt= ae- aq" (search snippet). McLintock (1967, *Nature* 216:1204) notes it was "first proposed by Roginsky and Zeldovich but now generally known as the Elovich equation" (search snippet). Integrated with $q(0)=0$:
  $$q = \tfrac1\alpha\ln(1+a\alpha t).$$
  This is our form with $s = a$ (initial rate), $b = a\alpha$, and the height scale $s/b = 1/\alpha$ (Derived).
- **Simplified form.** Chien & Clayton (1980, DOI 10.2136/sssaj1980.03615995004400020013x) derived "a simple modified Elovich equation, q = (1/β) ln(αβ) + (1/β) ln t" (search snippet). This is the $a\alpha t\gg1$ limit of the integrated form (Derived: $\ln(1+X)\approx\ln X$).
- **Generator** (`recipes.py`): $y = y_0 + \frac1\alpha\ln(1+\alpha k_0 e^{-\alpha y_0} t)$ with $\alpha\in[2.5,11]$ and $k_0\cdot\text{span}\in[1.2,14]$. Over the prior, $B$ runs from 2 to 120 (log10 B quantiles 0.29 / 0.82 / 1.30 / 1.72 / 2.07, Measured MC).
- **Invariants.** $\ln u'$ is linear in $u$ with slope $-\alpha$. The slope-decay length $\ell = 1/\alpha$ is constant. $J=1$.
- **Other origins.** The logarithmic oxidation law for thin films is discussed in Cabrera & Mott (1949) and Fehlner & Mott (1970) (Literature, bibliographic only; their equations were not retrieved here).

### 3.2 Diagnostic transform: the Elovich plot and its pitfalls (Literature + Derived)

- **Elovich plot.** $u$ vs $\ln t$ is straight only once $a\alpha t\gg1$. With the offset, $u$ vs $\ln(t+t_0)$, $t_0 = 1/(a\alpha)$, is exactly straight.
  - Aharoni & Ungarish (1976, DOI 10.1039/f19767200400) report that "the plot of q against log(t+t0) is convex towards the q axis at low t indicating that the Elovich equation is not obeyed in that range" (search snippet).
  - So the early part of the window is where the plot is least reliable **and** where our evidence concentrates (§5). Any transform-based feature must fit the offset.
- **The reciprocal-rate ("z–t") plot.** Aharoni (1984, DOI 10.1177/026361748400100101): "the plot of the reciprocal of the rate against the time is S-shaped … the intermediate region around the inflection point can be fitted by the Elovich equation" (abstract).
  - Derived: on our axis $z = 1/u' = (1+bx)^{1-\lambda}/s$, so $z''\propto -\lambda(1-\lambda)$.
  - So $z$ is exactly **straight for Log** ($\lambda=0$), **concave for Sqrt** ($0<\lambda<1$), and **convex for PSO and Exp** ($\lambda<0$). Log is the inflection of the family.
- **What rivals look like in the Elovich plot.**
  - Sqrt curves bend **up** ($u\propto e^{z/2}$ in $z=\ln(t+t_0)$, with curvature growing towards late log-time).
  - Exp curves bend **down** (saturating).
  - Both are visible only over several e-folds of $1+bx$, i.e. a large slope ratio (Derived).
- **Linearized fitting.**
  - Lima et al. (2021, DOI 10.1016/j.jece.2020.104813): "Using a linearized kinetic model, all the 225 values of R² of the pseudo-second-order model were closer to 1.0 than pseudo-first-order. However, when nonlinearized fitting of the data was used, 122 out of 225 cases (54.22%) showed that the nonlinear pseudo-first-order is better fitted" (abstract).
  - Simonin (2016, DOI 10.1016/j.cej.2016.04.079) states that the method generally used "unfairly favors pseudo-second order kinetics" (abstract).
  - Vareda (2023, DOI 10.1016/j.molliq.2023.121416): "Linear regression has a bias toward the pseudo second order model" (abstract).
  - Debord et al. (2022, *Chem. Eng. Sci.*, Elovich isotherm) report that comparisons of linearized forms "based on different sets of transformed data" misrank the Elovich isotherm (abstract).
  - Tran et al. (2017, DOI 10.1016/j.watres.2017.04.014) have sections titled "Derivation of the Elovich equation" and "Incorrect expression of the Elovich equation" (table of contents; full text not retrieved).
  - Our labeler already fits untransformed data by nonlinear least squares and compares by AICc, which these sources recommend (Literature → consistent with our design).
- **Indistinguishability with PSO.** Ungarish & Aharoni (1981, DOI 10.1039/f19817700975): "the Elovich equation q=c+(1/b)ln t … is indistinguishable from a second-order equation when q≈ 2/b" (search snippet). PSO ($\lambda=-1$, $J=\tfrac12$) is not in our Type list. On our axis it sits between Log and Exp, so it would be a new tightest rival for Log if added (Derived).

### 3.3 Per-rival discrimination (Derived + Measured)

- **Log vs Sqrt and Log vs Exp** are both third-order differences of equal size ($\pm b^2x^3/6$ at matched curvature, §1.3).
- **Normalized RMS residual of the best rival**, $r$ (uniform design, 20 dots; Measured, `shapes.py`). Brackets give the $A/\sigma$ needed for $D = D^*\approx3.8$ ($\delta = 4$ between two 3-parameter models).

| $B$ (slope ratio $1+B$) | 3 (4×) | 10 (11×) | 30 (31×) | 100 (101×) | 300 | 1000 |
|---|---|---|---|---|---|---|
| Log vs best Sqrt | 0.0073 [59] | 0.0205 [21] | 0.040 [11] | 0.064 [7] | 0.082 [5] | 0.097 [4] |
| Log vs best Exp | 0.0065 [66] | 0.0175 [25] | 0.031 [14] | 0.045 [10] | 0.053 [8] | 0.056 [8] |
| Log vs Line | 0.054 [8] | 0.083 [5] | 0.104 [4] | 0.121 [4] | 0.133 [3] | 0.143 [3] |

- The Exp rival saturates and then slightly recovers at very large $B$ (r falls from 0.056 at $B=10^3$ to 0.045 at $10^5$), because both families become step-like. Exp is the binding rival for 93% of generator Log curves (Measured MC).
- **Michaelis–Menten.** $J_{MM}\le0$ (§1.2), so MM is further from Log than Exp in the rate-law invariant. Measured: the MM margin was at least the Exp margin on all 8 seed-0 Log curves.

### 3.4 Identifiability (Measured)

- **MC over the generator prior** (300 curves, full-window expected margin, rivals Sqrt and Exp; MM omitted): **90% separable**. The seed-0 measurement was 7/8.

| $A/\sigma$ \ $\log_{10}B$ bin | [0.29, 1.17) | [1.17, 1.43) | [1.43, 2.07] |
|---|---|---|---|
| [20, 30) | 0.31 | 1.00 | 1.00 |
| [30, 45) | 0.73 | 1.00 | 1.00 |
| [45, 70) | 1.00 | 1.00 | 1.00 |
| [70, 250) | 0.92 | 1.00 | 1.00 |

- So Log is practically underdetermined when **$B\lesssim 15$ (slope ratio ≲ 15) and $A/\sigma\lesssim45$**. The one seed-0 failure (curve 1349573273) has $B=2.9$, $A/\sigma=29.7$ and 10 dots, with full-window margin 0.6 (measured 0.599).

### 3.5 Box rule (Measured + Proposal)

- **Anchor + lever arm.** All 7 Log boxes start at the first dot. They end where the slope ratio inside the box reaches **ρ ≈ 7–41**, i.e. $\ln\rho = (b/s)\Delta u$ ≈ 1.9–3.7 Elovich height units. This falls with SNR:
  - $A/\sigma\approx 23$–30: ρ ≈ 23–41
  - $A/\sigma\approx 42$: ρ ≈ 8–14
  - $A/\sigma\approx 80$–107: ρ ≈ 7–8

  (Measured: $B_{box} = B\cdot\tau_{end}$, valid because a crop of an autonomous solution keeps its $b$, E-001 C1.)
- The evidence needs **height range in Elovich units**, not a fixed fraction of time. The required $\ln\rho$ shrinks roughly like $1/\sqrt{A/\sigma}$ (Conjecture, from the table in §3.3 and the 7 boxes).

### 3.6 Features (Proposal; see §6 for all Types)

- $\hat q$, the power that makes the slope linear in height: $\hat q\approx0$.
- Constancy of $-\Delta\ln(\text{slope})/\Delta u$ across equal-height bands.
- $\ln\rho_{box}$ as the identifiability gate.

---

## 4. Sqrt (parabolic / diffusion-controlled law)

### 4.1 Definition and origin (Literature + Derived)

- **Diffusion length grows like $\sqrt t$.** The heat kernel on $\mathbb R^d$ is $K(t,x,y) = (4\pi t)^{-d/2}\exp(-\|x-y\|^2/4t)$ (Wikipedia, *Heat kernel*; EoM *Heat equation* was unreachable). Distances scale with $\sqrt{t}$, so uptake through a growing diffusion layer is proportional to $\sqrt{t}$ (Established).
- **Deal–Grove oxidation.** Deal & Grove (1965, DOI 10.1063/1.1713945), via Wikipedia *Deal–Grove model*: $x(t) = \frac{-A+\sqrt{A^2+4B(t+\tau)}}{2}$. "The first mode, where the growth is linear, occurs initially when t+τ is small"; "the second mode gives a quadratic growth and occurs when the oxide thickens as the oxidation time increases."
  - Derived: our Sqrt form is **exactly** the Deal–Grove law. Writing $X=\frac A2\left(\sqrt{1+4Bt/A^2}-1\right)$ gives $b = 4B/A^2$, $s = B/A$ (the "linear rate constant"), and rate law $dx/dt = B/(A+2x)$, which is $f = s/(1+bv/(2s))$.
  - So the Linear-to-Sqrt transition *is* the Deal–Grove linear-to-parabolic transition.
- **Higuchi drug release.** Higuchi (1961, DOI 10.1002/jps.2600501018; 1963, DOI 10.1002/jps.2600521210). Siepmann & Peppas (2011, DOI 10.1016/j.ijpharm.2011.03.051): "Based on a pseudo-steady-state approach, a direct proportionality between the cumulative amount of drug released and the square root of time can be demonstrated. In contrast to various other 'square root of time' release kinetics, the constant of proportionality in the classical Higuchi equation has a specific, physically realistic meaning" (abstract, via PubMed).
- **Intraparticle diffusion (Weber & Morris 1963, DOI 10.1061/jsedai.0000430).** $q_t = k_p\sqrt t + C$. Secondary sources describe the nonzero intercept as boundary-layer control and "multilinearity" as consecutive stages (search snippets; Obradović 2020, DOI 10.2298/hemind200201006o, discusses misuse).
  - Simonin et al. (2016, *Rev. Mex. Ing. Quím.* 15(1)) show that a diffusion–adsorption model gives, "for short times, the formula for the uptake … the same form vs. time as the IPD equation" (abstract, Consensus).
  - In other words, $\sqrt t$ is a short-time law of finite-volume diffusion (Literature).
- **Generator** (`recipes.py`): $y = \sqrt{(y_0+\varepsilon)^2 + 2kt} - \varepsilon$ with $\varepsilon\in[0.008,0.14]$ and $k\cdot\text{span}\in[0.8,6]$. That gives $B = 2k\,\text{span}/(y_0+\varepsilon)^2$, which ranges from **16 to about 14,000** over the prior (log10 B quantiles 1.21 / 1.77 / 2.21 / 2.84 / 4.15, Measured MC). The generator never draws a mildly curved Sqrt.
- **Invariants.** $1/u'$ is linear in $u$; equivalently $u'\,(u+u_0) = \text{const}$ with $u_0 = 2s/b - a$. Also $\ell(u) = u + u_0$ (slope 1) and $J = 2$.

### 4.2 Diagnostic transform: the Higuchi plot (Literature + Derived)

- $u$ vs $\sqrt{t}$ is straight only if the diffusion origin is the time origin. With our offset ($\varepsilon>0$, or a window that starts after the origin), $u$ vs $\sqrt t$ is **curved near the start**. Only $u$ vs $\sqrt{t+t_0}$ is straight (Derived).
  - The Weber–Morris "nonzero intercept" and "multilinearity" readings are, in part, what an unmodelled offset looks like in this transform (Conjecture; it agrees with the snippet-level descriptions above, but no source states it).
- **Rivals in the Higuchi plot** (with the offset fitted):
  - Log: $u\propto 2\ln w$ in $w=\sqrt{t+t_0}$, concave, with its bend strongest at small $w$ (early).
  - Exp: concave, saturating.
  - Linear: $u \propto w^2$, convex.

### 4.3 Per-rival discrimination: the asymmetry (Measured + Derived)

Normalized RMS residual of the best rival (uniform design, 20 dots). Brackets give the $A/\sigma$ needed for $D=D^*$.

| $B$ (slope ratio $\sqrt{1+B}$) | 3 (2×) | 10 (3.3×) | 30 (5.6×) | 100 (10×) | 1000 (32×) | $10^4$ (100×) | $10^5$ |
|---|---|---|---|---|---|---|---|
| **Sqrt vs best Log** | 0.0016 [263] | 0.0045 [97] | 0.0080 [54] | 0.0117 [37] | 0.0161 [27] | 0.0178 [24] | 0.0183 [24] |
| Sqrt vs best Exp | 0.0032 [135] | 0.0084 [52] | 0.0141 [31] | 0.0198 [22] | 0.0262 [17] | 0.0286 [15] | 0.0294 [15] |
| Sqrt vs Line | 0.027 [16] | 0.042 [10] | 0.052 [8] | 0.059 [7] | 0.066 [7] | 0.068 [6] | 0.069 [6] |
| (for comparison) Log vs best Sqrt at same $B$ | 0.0073 | 0.0205 | 0.040 | 0.064 | 0.097 | 0.117 | 0.129 |

- **The asymmetry.** The Log family (with $b$ up to $10^4$) copies a Sqrt curve to within about 2% of amplitude at every curvature. The Sqrt family (with $b$ up to $10^6$) cannot copy a strongly curved Log, because Log's near-step shape at large $B$ is outside the Sqrt range.
- **Consequence.** Sqrt has a **hard SNR floor**: $A/\sigma \gtrsim 24\sqrt{20/n}$ even at $B\to\infty$. With 12 dots the floor is about 31 (a front-loaded design with 12 dots: 22).
- **Where the difference lives.** The difference is the cubic term $+b^2x^3/6$ (§1.3): Sqrt keeps rising where Log flattens, so the deviation needs both the onset and the late end.
  - Deviation profile, Sqrt truth vs best Log ($B=30$, 40 dots): **62%** of $D$ in the first third, 19% in the middle, 18% in the last. Three sign changes; largest $|d|$ at the first dot (Measured, `boxes.py` part 2).
  - At $B=300$: 69% / 17% / 14%.
- **The same holds for every pair in the family.** Log vs Sqrt, Log vs Exp and Sqrt vs Exp all put 53–79% of $D$ in the first third at $B\ge30$, with the maximum at $x=0$.

### 4.4 Identifiability: is 4/8 expected? (Measured)

**Seed-0 curves**, full-window expected margin against Log. Fast fits, which agree with the measured worksheet margins (1.49/1.84/1.63/3.60 measured vs 1.5/1.8/1.6/3.6 here):

| $B$ | dots | $A/\sigma$ | $D_{Log}$ | margin | measured |
|---|---|---|---|---|---|
| 52 | 19 | 26.7 | 1.3 | 1.5 | non-sep |
| 98 | 14 | 26.0 | 1.5 | 1.8 | non-sep |
| 103 | 14 (×3 replicates) | 25.4 | 1.4 | 1.6 | non-sep |
| 215 | 17 | 31.8 | 3.3 | 3.6 | non-sep |
| 352 | 11 | 40.4 | 4.1 | 4.6 | TYPE |
| 557 | 20 | 57.6 | 15.0 | 12.6 | TYPE |
| 630 | 17 | 46.8 | 9.2 | 8.6 | TYPE |
| 4141 | 15 | 109.2 | 79.0 | 30.4 | TYPE |

**MC over the prior** (300 Sqrt curves): **54% separable**, binding rival **Log in 300/300**.

| $A/\sigma$ \ $\log_{10}B$ bin | [1.21, 2.07) | [2.07, 2.40) | [2.40, 4.15] |
|---|---|---|---|
| [20, 30) | 0.00 | 0.00 | 0.13 |
| [30, 45) | 0.13 | 0.40 | 0.70 |
| [45, 70) | 0.85 | 1.00 | 1.00 |
| [70, 250) | 1.00 | 1.00 | 1.00 |

By variant: sharp-onset 0.62, diffusive 0.51. By sampling style: front-loaded 0.65, clustered-gap 0.58, replicates 0.48, uniform-jitter 0.46.

**Conclusion (Measured).**
- 4/8 is what the prior predicts (expected 4.3/8). The noise draw decides most of it: `noise_range = (0.005, 0.045)` gives $A/\sigma = 1/\text{noise\_frac} \in [22, 200]$, and about 57% of draws have $A/\sigma<45$ (noise_frac > 1/45).
- **Replicates.** `expected_window` counts unique dots (`dots = np.unique(tau_obs)` in `worksheets.py`) with a per-observation $\sigma$. A design with $n_{rep}$ replicates carries about $n_{rep}$ times the $D$ (Derived, since the replicate means have variance $\sigma^2/n_{rep}$).
  - The replicate Sqrt curve (×3, $D=1.4$) would sit near $D\approx4.2$ if replicates were credited (Conjecture: not run through the labeler).

```python
# mc.py (scratch): full-window expected margin over the generator prior (fast rival fits)
smp = TypeGenerator(T, config=cfg).sample_positive(rng)
dots = np.unique(observations(smp.trace)[0]); y = np.interp(dots, smp.truth.time, smp.truth.height)
D = best_rss(rival, dots, y)[0] / smp.truth.noise**2       # T-criterion on the sample's own dots
margin = AICc(n - k_r + D, k_r) - AICc(n - k_t, k_t)         # same expected-AICc algebra as evidence.py
# best_rss: closed-form (a, s) least squares on a 120-point log grid of b, then bounded 1-D refine
```

### 4.5 Box rule (Measured)

- All 4 Sqrt boxes start at the first dot and end where the slope ratio reaches **ρ ≈ 17–30** ($\ln\rho$ 2.9–3.4).
- Even at $A/\sigma=109$ the box ($[0, 0.21]$, 10 dots) spans ρ ≈ 30. The narrow box only fits because sharp onsets pack a large slope ratio into early time.
- Sqrt needs the full "parabolic" run, from the steep onset into the slow late regime. Within the generator's range, the evidence is not local.

---

## 5. Box rule for the family: anchor + lever arm (Measured), with testable predictions

**Measured 1: anchored search reproduces every measured box.**
- Restricting the search to windows that start at the first dot, and taking the first end where the expected margin is at least 4 against every rival, reproduces all **11/11** exact box ends and dot counts.
- It also reproduces all **5/5** non-separable verdicts (`boxes.py` part 1: fast fits; rivals Sqrt/Log/Exp/Line, MM omitted).

**Measured 2: the first dot carries most of the evidence.** $D$ against the binding rival:

| box | full | without first dot | without last dot |
|---|---|---|---|
| sqrt (4 boxes) | 4.0 – 5.8 | 0.2 – 0.5 | 2.0 – 3.2 |
| log (7 boxes) | 3.2 – 5.0 | 0.3 – 1.8 | 1.7 – 3.5 |

```python
# dropdot.py (scratch)
x = dots[:k]                                                   # the measured exact box (anchored at 0)
D = lambda xx: min(best_rss(r, xx, np.interp(xx, td, ud))[0] for r in rivals) / sig**2
D(x), D(x[1:]), D(x[:-1])
```

**Why (Derived).**
- A crop $[x_1, x_2]$ of a Log or Sqrt curve has effective curvature $B' = B(x_2-x_1)/(1+Bx_1)$ (autonomy, E-001 C1). For a fixed width this is largest at $x_1 = 0$.
- The discriminating term is cubic with three sign changes (§1.3). The rival's residual is pinned by both ends, and is largest at the steepest point.
- This matches the T-optimal-design picture (Atkinson & Fedorov 1975; Dette, Melas & Shpilev 2012): support at both ends plus interior points (Literature, by analogy).

**Testable predictions** against the worksheet output (each can be checked with `scripts/make_evidence_worksheets.py` at more curves):

| # | Prediction | Basis |
|---|---|---|
| P1 | Every Log/Sqrt exact box starts at the first dot. On a curve cropped to start at $\tau_s>0$, the full-window margin falls with $B_{eff}=B(1-\tau_s)/(1+B\tau_s)$. Removing the first dot alone drops $D$ by ≥ 70%. | Measured 11/11; Derived |
| P2 | Separable fractions over the prior: Sqrt ≈ 0.54 (95% binomial band for 40 curves: about 0.38–0.69); Log ≈ 0.90. | MC, 300 curves |
| P3 | No Sqrt curve with $A/\sigma<24\sqrt{20/n}$ is separable from Log at any $B$. Every Sqrt curve with $A/\sigma\ge70$ is separable. | §4.3, §4.4 |
| P4 | Binding rival: Sqrt → Log (≈ 100%); Log → Exp (≈ 93%), else Sqrt (low $B$). MM is never the binding rival for Log. | MC; $J_{MM}\le0$ |
| P5 | The box's slope ratio $\rho_{box}$ (not its width) is the stable quantity. Log: $\ln\rho_{box}\approx 2$–3.7, decreasing with $A/\sigma$. Sqrt: $\ln\rho_{box}\approx 2.9$–3.4. Box widths vary widely (0.21–1.0) because $B$ varies. | Measured (11 boxes) |
| P6 | Linear exact boxes stay at exactly 6 dots under the current rule (margin 28.27 for rising lines). Any 6-dot window of a Log/Sqrt curve is labeled Linear TYPE (margins ≥ 15). | Measured; §2.4 algebra |
| P7 | Under the Linear equivalence rule (§2.5), the median Linear box widens to ≳ 0.6, and Linear TYPE disappears on windows with whole-box slope drop ≥ 0.5 when $A_w/\sigma\ge20$. | Derived from the §2.3 table |

---

## 6. Expert features computable inside a box (Proposal, built on §1)

All of these use only 0th- and 1st-order quantities (chord slopes between dots), the orders that E-004 C5 measured as stable under noise.

1. **Slope-power exponent $\hat q$.**
   - Split the box into 3–4 **equal-height** bands and take a chord slope $m_i$ at mid-height $u_i$ in each. Choose $q$ so that $m^q$ is most linear in $u$ (a Box–Cox profile on the slopes).
   - Expected values: **Sqrt −1, Log 0, PSO ½, Exp +1**. MM drifts from ≈ +1 (low $S$) towards Linear-like (high $S$). Linear has $m$ constant, so $q$ is undefined; report the slope range instead.
   - This is the single most direct family statistic (Derived, §1.2).
2. **Trend of the slope-decay length** $\hat\ell_i = -\bar m_i\,\Delta u_i/\Delta m_i$ against height. Slope **+1 (Sqrt), 0 (Log), −1 (Exp)**, i.e. $J-1$.
3. **Identifiability gate.** $\ln\hat\rho_{box}$ = ln(slope in the first third / slope in the last third), together with $A_w/\sigma$ and $n$. Look up the §3.3 and §4.3 thresholds: below them the honest answer is UNDERDETERMINED, whatever $\hat q$ says.
4. **Onset flag.** Does the box contain the first dot, and is that dot the steepest chord? (§5: about 90% of the evidence.)
5. **Transform curvature with a fitted offset.**
   - Fit $t_0$, then measure the residual curvature of $u$ vs $\sqrt{t+t_0}$ (concave means Log/Exp-like) and of $u$ vs $\ln(t+t_0)$ (convex means Sqrt-like, concave means Exp-like).
   - Without the offset these transforms are biased at early times (Aharoni & Ungarish 1976).
   - This is redundant with features 1–2, but it matches the Higuchi and Elovich plots familiar from the kinetics literature.
6. **Linear only.** $\hat\delta_s$ with its standard error, the Kroll–Emancipator nonlinearity RMS/σ, and the curvature sign (convex means a kink or onset).

---

## 7. Generator implications

**Measured / Derived facts.**
- **Sqrt.**
  - The prior has $B\in[16, 1.4\times10^4]$, so no mildly curved Sqrt is ever drawn.
  - About 46% of draws are honest UNDERDETERMINED cases, because $A/\sigma<45$ (noise_frac > 0.022) or $B\lesssim100$ with $A/\sigma<45$.
  - Sqrt with $B\lesssim10$ (slope ratio ≲ 3) would need $A/\sigma\gtrsim100$ to be told from Log. In this generator it is effectively always UNDERDETERMINED vs Log.
- **Log.** The prior has $B\in[2, 120]$, and 10% of draws are UNDERDETERMINED, concentrated at $B\lesssim15$ with $A/\sigma<45$.
- **Linear.**
  - *Falling* (38% of draws): Log/Sqrt margins come from the $s\ge0$ bound, not from curvature.
  - *Delayed-ramp* (20%): this variant puts a $C^0$ kink inside 6-dot windows, which are labeled Linear TYPE because there is no convex rival.

**Proposals.**
1. **Keep the UNDERDETERMINED Sqrt/Log curves.** They are the honest "cannot tell" region (E-001 C5, E-006 C3.4). Add **minimal pairs**: the same Sqrt curve and dots with noise_frac 0.04 (UNDERDETERMINED) and 0.01 (TYPE). Only the noise differs, so the Expert learns that the SNR gate (§6 feature 3) decides.
2. **Sample more where the label changes.**
   - Sqrt: $A/\sigma\in[30,70]$, across $\log_{10}B\in[1.2, 3]$, where separability goes from 0 to 1.
   - Log: $B\in[3,30]$ with $A/\sigma\in[20,50]$.
   - Also add a few mildly curved Sqrt ($B\in[2,15]$) labeled UNDERDETERMINED vs Log, so the Sqrt Expert does not learn "Sqrt is always strongly curved".
3. **Cropped-onset windows.** Generate Log/Sqrt windows that start after the first dot (P1). Those windows are still in-family but carry little evidence. This is the most informative negative-vs-UNDERDETERMINED contrast for these Types.
4. **Credit replicates** in `expected_window`: use replicate means with $\sigma/\sqrt{n_{rep}}$, or all observations. Otherwise replicate designs are under-labeled (§4.4; Derived, not yet run).
5. **Linear.**
   - Either adopt the equivalence box (§2.5), or document that Linear TYPE means "AICc-parsimonious at this $n$".
   - Add a hinge or convex rival (or a separate onset label) for delayed-ramp windows.
   - Consider mirrored (decreasing) Log/Sqrt forms if falling lines should be tested on curvature rather than sign (Conjecture: whether decreasing Elovich/parabolic laws belong in the Type list is a modelling decision).
6. **If PSO or any $\lambda\in(-\infty,0)$ law is ever added**, it becomes the tightest rival of both Log and Exp, because it lies between them on the axis (§1.2; Ungarish & Aharoni 1981).

---

## 8. Reproduce

The scratch scripts were run with `uv run python` from `/home/user/retrofit`. They live in the session scratchpad (`/tmp/claude-0/s/505588444660/scratchpad/`), which may be cleared; the essential lines are quoted above.

| script | what it computes |
|---|---|
| `series.py` | sympy series of §1.3 and the rate-law expansions |
| `shapes.py` | $r(B)$ tables of §3.3, §4.3 (uniform and front-loaded, 12 and 20 dots) |
| `samples.py` | per-curve $B$, $A/\sigma$, full-window $D$ for the 16 seed-0 Log/Sqrt curves |
| `mc.py 300` | prior Monte Carlo (§3.4, §4.4); takes about 7 s |
| `boxes.py` | anchored box prediction (§5), deviation location (§4.3), Linear checks (§2.5) |
| `dropdot.py` | first/last-dot ablation (§5) |
| `lin.py` | Linear vs curvature tolerance (§2.3) |

The seed-0 curves are regenerated exactly as in `labeler/worksheets.py`:
`np.random.SeedSequence([0, VALID_SHAPE_TYPES.index(T)]).spawn(8)` → `TypeGenerator(T, config=GeneratorConfig(curve_config=CurveConfig(include_ghosts=False))).sample_positive(np.random.default_rng(seed))`.

---

## References

Quotes marked "abstract" were read from the abstract (PubMed, Consensus or the publisher page). "Search snippet" means the text was seen only in a search result. "Bibliographic" means only the record was verified (via the Crossref API).

- Aharoni, C. (1984). Kinetics of adsorption: the S-shaped z–t plot. *Adsorption Sci. Technol.* 1:1–29. DOI [10.1177/026361748400100101](https://doi.org/10.1177/026361748400100101). Abstract.
- Aharoni, C., & Tompkins, F. C. (1970). Kinetics of adsorption and desorption and the Elovich equation. *Adv. Catal.* 21:1–49. DOI [10.1016/S0360-0564(08)60563-5](https://doi.org/10.1016/S0360-0564(08)60563-5). Bibliographic.
- Aharoni, C., & Ungarish, M. (1976). Kinetics of activated chemisorption. Part 1: the non-Elovichian part of the isotherm. *J. Chem. Soc. Faraday Trans. 1* 72:400. DOI [10.1039/f19767200400](https://doi.org/10.1039/f19767200400). Search snippet.
- Arnold, T. W. (2010). Uninformative parameters and model selection using Akaike's Information Criterion. *J. Wildl. Manage.* 74:1175–1178. DOI [10.1111/j.1937-2817.2010.tb01236.x](https://doi.org/10.1111/j.1937-2817.2010.tb01236.x).
- Atkinson, A. C., & Fedorov, V. V. (1975). The design of experiments for discriminating between two rival models. *Biometrika* 62:57–70. DOI [10.1093/biomet/62.1.57](https://doi.org/10.1093/biomet/62.1.57).
- Box, G. E. P., & Cox, D. R. (1964). An analysis of transformations. *J. R. Stat. Soc. B* 26:211–243. DOI [10.1111/j.2517-6161.1964.tb00553.x](https://doi.org/10.1111/j.2517-6161.1964.tb00553.x). Bibliographic.
- Cabrera, N., & Mott, N. F. (1949). Theory of the oxidation of metals. *Rep. Prog. Phys.* 12:163–184. DOI [10.1088/0034-4885/12/1/308](https://doi.org/10.1088/0034-4885/12/1/308). Bibliographic.
- Chien, S. H., & Clayton, W. R. (1980). Application of Elovich equation to the kinetics of phosphate release and sorption in soils. *Soil Sci. Soc. Am. J.* 44:265–268. DOI [10.2136/sssaj1980.03615995004400020013x](https://doi.org/10.2136/sssaj1980.03615995004400020013x). Search snippet.
- Deal, B. E., & Grove, A. S. (1965). General relationship for the thermal oxidation of silicon. *J. Appl. Phys.* 36:3770–3778. DOI [10.1063/1.1713945](https://doi.org/10.1063/1.1713945). Equations via [Wikipedia: Deal–Grove model](https://en.wikipedia.org/wiki/Deal%E2%80%93Grove_model).
- Debord, J., et al. (2022). The Elovich isotherm equation: back to the roots and new developments. *Chem. Eng. Sci.* Abstract (Consensus); DOI not verified.
- Dette, H., Melas, V. B., & Shpilev, P. (2012). T-optimal designs for discrimination between two polynomial models. *Ann. Statist.* 40:188–205. DOI [10.1214/11-AOS956](https://doi.org/10.1214/11-AOS956); [arXiv:1205.6283](https://arxiv.org/abs/1205.6283). Abstract.
- Dette, H., & Titoff, S. (2009). Optimal discrimination designs. *Ann. Statist.* 37:2056–2082. DOI [10.1214/08-AOS635](https://doi.org/10.1214/08-AOS635). Bibliographic.
- Fehlner, F. P., & Mott, N. F. (1970). Low-temperature oxidation. *Oxid. Met.* 2:59–99. DOI [10.1007/BF00603582](https://doi.org/10.1007/BF00603582). Bibliographic.
- Higuchi, T. (1961). Rate of release of medicaments from ointment bases containing drugs in suspension. *J. Pharm. Sci.* 50:874–875. DOI [10.1002/jps.2600501018](https://doi.org/10.1002/jps.2600501018). Bibliographic.
- Higuchi, T. (1963). Mechanism of sustained-action medication. *J. Pharm. Sci.* 52:1145–1149. DOI [10.1002/jps.2600521210](https://doi.org/10.1002/jps.2600521210). Bibliographic.
- Hu, Q., Pang, S., & Wang, D. (2021). In-depth insights into mathematical characteristics, selection criteria and common mistakes of adsorption kinetic models. *Sep. Purif. Rev.* 51:281–299. DOI [10.1080/15422119.2021.1922444](https://doi.org/10.1080/15422119.2021.1922444). Abstract.
- Hurvich, C. M., & Tsai, C.-L. (1989). Regression and time series model selection in small samples. *Biometrika* 76:297–307. DOI [10.1093/biomet/76.2.297](https://doi.org/10.1093/biomet/76.2.297). Bibliographic (AICc).
- Kroll, M. H., & Emancipator, K. (1993). A theoretical evaluation of linearity. *Clin. Chem.* 39:405–413. PubMed 8448849, DOI [10.1093/clinchem/39.3.405](https://doi.org/10.1093/clinchem/39.3.405). Abstract via PubMed.
- Lima, E. C., Sher, F., Guleria, A., Saeb, M. R., et al. (2021). Is one performing the treatment data of adsorption kinetics correctly? *J. Environ. Chem. Eng.* 9:104813. DOI [10.1016/j.jece.2020.104813](https://doi.org/10.1016/j.jece.2020.104813). Abstract.
- Low, M. J. D. (1960). Kinetics of chemisorption of gases on solids. *Chem. Rev.* 60:267. Cited via search snippets only.
- McLintock, I. S. (1967). The Elovich equation in chemisorption kinetics. *Nature* 216:1204. DOI [10.1038/2161204a0](https://doi.org/10.1038/2161204a0). Search snippet.
- NIST/SEMATECH e-Handbook of Statistical Methods, §4.4.4.6, [lack-of-fit](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd446.htm). Search snippet.
- Obradović, B. (2020). Guidelines for general adsorption kinetics modeling. *Hem. Ind.* 74:65–70. DOI [10.2298/HEMIND200201006O](https://doi.org/10.2298/HEMIND200201006O). Abstract.
- Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *J. Pharmacokinet. Biopharm.* 15:657–680. DOI [10.1007/BF01068419](https://doi.org/10.1007/BF01068419). Bibliographic.
- Siepmann, J., & Peppas, N. A. (2011). Higuchi equation: derivation, applications, use and misuse. *Int. J. Pharm.* 418:6–12. DOI [10.1016/j.ijpharm.2011.03.051](https://doi.org/10.1016/j.ijpharm.2011.03.051). Abstract via PubMed.
- Simonin, J.-P. (2016). On the comparison of pseudo-first order and pseudo-second order rate laws in the modeling of adsorption kinetics. *Chem. Eng. J.* 300:254–263. DOI [10.1016/j.cej.2016.04.079](https://doi.org/10.1016/j.cej.2016.04.079). Abstract.
- Simonin, J.-P., et al. (2016). Intraparticle diffusion-adsorption model to describe liquid/solid adsorption kinetics. *Rev. Mex. Ing. Quím.* 15(1). Abstract (Consensus).
- Tran, H. N., You, S.-J., Hosseini-Bandegharaei, A., & Chao, H.-P. (2017). Mistakes and inconsistencies regarding adsorption of contaminants from aqueous solutions: a critical review. *Water Res.* 120:88–116. DOI [10.1016/j.watres.2017.04.014](https://doi.org/10.1016/j.watres.2017.04.014). Table of contents only.
- Ungarish, M., & Aharoni, C. (1981). Kinetics of chemisorption: deducing kinetic laws from experimental data. *J. Chem. Soc. Faraday Trans. 1* 77:975. DOI [10.1039/f19817700975](https://doi.org/10.1039/f19817700975). Search snippet.
- Vareda, J. P. (2023). On validity, physical meaning, mechanism insights and regression of adsorption kinetic models. *J. Mol. Liq.* 376:121416. DOI [10.1016/j.molliq.2023.121416](https://doi.org/10.1016/j.molliq.2023.121416). Abstract.
- Weber, W. J., & Morris, J. C. (1963). Kinetics of adsorption on carbon from solution. *J. Sanit. Eng. Div. ASCE* 89:31–59. DOI [10.1061/JSEDAI.0000430](https://doi.org/10.1061/JSEDAI.0000430). Bibliographic.
- Wikipedia, [Heat kernel](https://en.wikipedia.org/wiki/Heat_kernel), standing in for EoM *Heat equation*, which was unreachable.
- Wu, F.-C., Tseng, R.-L., & Juang, R.-S. (2009). Characteristics of Elovich equation used for the analysis of adsorption kinetics in dye–chitosan systems. *Chem. Eng. J.* 150:366–373. DOI [10.1016/j.cej.2009.01.014](https://doi.org/10.1016/j.cej.2009.01.014). Abstract.
