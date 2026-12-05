# The theory of the box: how to refine "where the evidence for a Type lives"

Research note, 2026-12-05. Scope: the *box* (evidence window) itself, not any one Type.
Code read, not modified: `src/retrofit/labeler/{evidence,label,worksheets,families}.py`, `docs/evidence_log.md` (Protocol, E-001, E-003, E-005, E-006), `docs/type_evidence_definitions.md`.

**Status labels** (Protocol of `evidence_log.md`):
- **Established**: theorem, definition or published result, cited.
- **Literature**: a published claim, cited, but not re-derived here.
- **Derived**: algebra shown here.
- **Measured**: numbers from this repo, with code.
- **Proposal**: our design choice.
- **Conjecture**: plausible, untested.

**Source caveat.** The Encyclopedia of Mathematics (encyclopediaofmath.org) returned HTTP 502 for every article on 2026-12-05, after repeated tries. Its Wayback mirror is blocked by this sandbox's egress policy. EoM articles are therefore cited by URL only, as the canonical definitions; their existence was confirmed through the Wayback availability API. **Quotes come from primary papers that I could read in full:** Dette & Titoff 2009 (arXiv full text) and Aletti, May & Tommasi 2016 (arXiv full text), plus abstracts. Bibliographic details marked † come from memory and were not re-verified this session.

---

## 0. Summary of findings

1. **At its edge, the current box is a coin flip (Measured).** The expected-margin box sits where $E[M]\approx\delta$. Over noise, the realized AICc margin there has SD ≈ 4–6 units. On three logistic-vs-Gompertz curves, the real labeler said TYPE on **56–63 %** of fresh noise draws inside the exact box. It said "target better at all" ($M>0$) on about 80–85 %. This follows from the noncentral (nested) or normal (non-nested, Vuong) law of the log-likelihood ratio, whose variance grows like $4D$.
2. **A cheap, accurate power estimate exists (Measured).** Linearize each fit at its noise-free optimum and Monte-Carlo the noise. RSS values then become projections of $e/\sigma+\varepsilon$. This reproduced the full nonlinear labeler's $P(\text{TYPE})$ within 0.00–0.08 on 11 windows (MC SE ≈ 0.035). Closed-form normal approximations land within about 0.1.
3. **Discriminating evidence is not local (Established + Measured).** T-optimal discrimination designs sit on the alternation points of the best uniform approximation of the truth by the rival. That is at least $m_R+1$ points, and the T-optimal design can be taken with exactly $m_R+1$ points (Dette & Titoff 2009, Thm 2.1, 3.3, Cor 3.2). For logistic vs Gompertz on our dots, a greedy subset search found **7 dots in 5 sign-alternating clusters spread over the whole curve**. They give expected margin 13 and realized $P(\text{TYPE})=0.95$. The contiguous 14-dot box gives 4.5 and 0.57.
4. **The minimal window is often not unique (Measured).** Shifted windows tie: up to 4 windows of the same minimal size. The box grows quickly with σ, from 11 to 19 dots as σ goes from ×0.5 to ×2.
5. **Two labeler mismatches found by reading the code (Measured).** `expected_window` counts unique dots and ignores replicates; `label_window` uses every replicate. The box also minimizes τ-width, not dot count.
6. **Recommendation (Proposal).** Replace "expected margin ≥ δ" with a **power box**: the fewest contiguous dots whose probability of a TYPE verdict is $\pi(W)\ge\pi_0=0.8$. Emit the **whole window power map** $\pi(i,j)$ as the primary training target, plus a per-dot **support map** (non-contiguous evidence). The Finder learns the map, BMN-style; the box is a derived summary.

---

## 1. Expected margin vs realized margin: what should the label be?

### 1.1 What the code computes (Measured, by reading `evidence.py`)
For a window with $n$ dots, `expected_window` plugs $RSS_M \approx (n-k_M)\sigma^2 + D_M\sigma^2$ into AICc:
$$E[M] := \mathrm{AICc}_R - \mathrm{AICc}_T = n\ln\frac{n-k_R+D_R}{n-k_T+D_T} + \mathrm{pen}(k_R)-\mathrm{pen}(k_T),$$
with $\mathrm{pen}(k)=2(k+1)+\frac{2(k+1)(k+2)}{n-k-2}$, where σ counts as a parameter. This is a *plug-in* (certainty-equivalent) quantity. It says nothing about the spread of $M$.

### 1.2 Distribution of the AICc difference

**Nested, rival smaller, truth in the target (Established).** Linear Gaussian regression, $R\subset T$, $q=k_T-k_R$. Then
- $RSS_R-RSS_T\sim\sigma^2\chi'^2_q(\lambda)$, independent of $RSS_T\sim\sigma^2\chi^2_{n-k_T}$;
- the noncentrality is $\lambda=\|(I-H_R)f\|^2/\sigma^2$, which is **exactly our $D_R$**.

The F statistic is therefore noncentral-F. Wilks (1938) gives the central null law of $2\log LR$. Under local alternatives the law is noncentral χ² (EoM, [Non-central chi-squared distribution](https://encyclopediaofmath.org/wiki/Non-central_chi-squared_distribution); [Likelihood-ratio test](https://encyclopediaofmath.org/wiki/Likelihood-ratio_test)).

Dette & Titoff (2009, §2) tie this to the T-criterion directly. Quote: "the noncentrality parameter of the corresponding likelihood ratio test up to the factor σ² is given by δ² = θ(0)ᵀ M11.2(ξ) θ(0) … and a straightforward calculation shows that δ² = Δ(ξ) + o(1) … Thus a T-optimal design maximizes the power of the likelihood ratio test with respect to local alternatives."

**Nested, rival larger, truth smaller (our `NESTED_IN` case, e.g. Linear target vs an Exp rival) (Established).** Here $D_R=0$, and $RSS_T-RSS_R\sim\sigma^2\chi^2_q$ is central. AIC picks the true smaller model with probability $P(\chi^2_q<2q)$ asymptotically: 0.843 for $q=1$. This is the well-known non-vanishing overfitting probability of AIC (Shibata 1976†). It is why parsimony (margin ≥ 0) instead of δ is the right rule here: a margin ≥ δ is often impossible to reach (Arnold 2010, already in E-001/E-007).

**Non-nested (Literature).** Vuong (1989), quote: "Using the Kullback-Leibler information criterion to measure the closeness of a model to the truth," The LR statistic between two strictly non-nested models has a normal limit, centered at $n\times$(the KL difference), with variance $n\,\omega^2$, where ω² is the variance of the per-observation log-LR. When the two closest members are observationally identical, the limit is instead a weighted sum of χ². Cox (1961†, 1962†) earlier gave the centered statistic $LR-\hat E[LR]$ for separate families, also asymptotically normal. Linhart (1988†) proposed a z-test on the AIC difference. Shimodaira (1997) assessed it, quote: "intolerable violations of the error control are observed for nested models". Shimodaira (1998) built confidence sets of models from standardized AIC differences.

### 1.3 Derived: finite-sample law of the margin under local linearization (Derived)

Linearize each model at its noise-free fit on window $W$:
- $J_M$ is the Jacobian, $H_M$ the hat matrix, $A_M=I-H_M$;
- $e_M=f-g_M(\theta_M^*)$, which satisfies $A_Me_M=e_M$ at a stationary point;
- observations are $y=f+\sigma\varepsilon$ with $\varepsilon\sim N(0,I)$.

Then, to first order,
$$\frac{RSS_M}{\sigma^2}=\big\|A_M(e_M/\sigma+\varepsilon)\big\|^2 .$$
Hence
$$\frac{RSS_R-RSS_T}{\sigma^2}= D_R-D_T + 2\frac{(e_R-e_T)^\top\varepsilon}{\sigma} + \varepsilon^\top(H_T-H_R)\varepsilon,$$
with
- mean $D_R-D_T+(k_T-k_R)$;
- variance $4\|e_R-e_T\|^2/\sigma^2 + 2\,\mathrm{tr}[(H_T-H_R)^2]$.

**Large-$n$ limit, truth in $T$** ($D_T=0$, similar tangent spaces). $M\to N(D,4D)$, so
$$P(M\ge\delta)\approx\Phi\!\Big(\frac{D-\delta}{2\sqrt D}\Big),\qquad P(M>0)\approx\Phi\!\big(\tfrac{\sqrt D}{2}\big).$$
$P(M>0)=\Phi(\sqrt D/2)$ is exactly the Neyman–Pearson error of the simple-vs-simple test between $N(f_T,\sigma^2I)$ and $N(f_{R^*},\sigma^2I)$. Those two Gaussians have Mahalanobis distance $\sqrt D$ and KL divergence $D/2$ (EoM, [Neyman–Pearson lemma](https://encyclopediaofmath.org/wiki/Neyman%E2%80%93Pearson_lemma); [Kullback–Leibler information](https://encyclopediaofmath.org/wiki/Kullback-Leibler_information)). So **$D=2\,\mathrm{KL}$**, and T-optimality coincides with KL-optimality for homoscedastic Gaussians (López-Fidalgo, Tommasi & Trandafir 2007; Aletti, May & Tommasi 2016, §1: "In [3, 4], the authors provided the T-optimality criterion to select between two, or more, competing homoscedastic Gaussian models … KL-optimality … may be seen as an extension of the T-criterion").

Aletti et al. (§2) also state the power interpretation. Quote: "If a design ξ is chosen to maximize the power function in the worst case in a hypothesis test where f1(y|x;β1) is the true completely known model under the alternative f2(y|x;β2), then this design is the maximum of the KL–optimality criterion".

**Finite-$n$ AICc (delta method).** Let $a=n/(n-k_R+D_R)$, $b=n/(n-k_T)$, $m=n-k_T$, with near-equal tangent spaces. Then $\mathrm{Var}(M)\approx 4D_Ra^2+2m(a-b)^2$, and
$$\pi(W)=P(M\ge\delta)\approx\Phi\big((E[M]-\delta)/\sqrt{\mathrm{Var}(M)}\big).$$
**Consequence (Derived):** at the boundary of the current box ($E[M]=\delta$), $\pi\approx 0.5$. The current rule labels as "the box" a window in which the verifier would say TYPE about half the time.

**Exact law under linearization (Established tool).** $P(M\ge\delta)=P(RSS_R-cRSS_T\ge0)$ with $c=\exp((\delta-\Delta\mathrm{pen})/n)$. That is the CDF of an indefinite noncentral quadratic form in Gaussian ε (a generalized χ²), computable by Imhof (1961†) or Davies (1980†, AS 155) numerical inversion. For the joint event "beats **every** rival", the forms share the same ε, so Monte Carlo is simpler (below).

### 1.4 Measured: realized vs expected margin (logistic target, Gompertz rival)

Setup:
- generator `GeneratorConfig(curve_config=CurveConfig(include_ghosts=False))`, `TypeGenerator(LOGISTIC).sample_positive(np.random.default_rng(seed))`;
- unique dots, one observation per dot, `neighbors=(GOMPERTZ,)`;
- "nonlinMC": K = 150–200 fresh noise draws through the real `label_window` (multi-start TRF fits);
- "linMC": 20 000 draws through the linearized projections above;
- "Gauss": the delta-method normal approximation.

Scripts:
- `/tmp/claude-0/s/505588444660/scratchpad/mc_margin.py`
- `/tmp/claude-0/s/505588444660/scratchpad/gauss.py`

Core of the linearized MC:
```python
HT, HR = hat(jac(formT, x, fT.params)), hat(jac(formR, x, fR.params))   # QR-based hat matrices
E = rng.standard_normal((20000, n))
rssT = (((dT/sig + E) @ (I - HT))**2).sum(1); rssR = (((dR/sig + E) @ (I - HR))**2).sum(1)
M = aicc(rssR, kR) - aicc(rssT, kT)        # same AICc as label.aicc, var_floor 0.1 sigma^2
```

| curve/window | n | E[M] (code) | D_R | linMC P(M≥4) | nonlinMC P(TYPE) | Gauss P(M≥4) | nonlinMC P(M>0) | Gauss Φ(√D/2) |
|---|---|---|---|---|---|---|---|---|
| s3 (2,15) **exact box** | 14 | 4.48 | 3.77 | 0.57 | **0.57** | 0.54 | 0.85 | 0.83 |
| s3 (3,15) narrower | 13 | 3.31 | 2.61 | 0.46 | 0.45 | 0.43 | 0.76 | 0.79 |
| s3 (2,14) narrower | 13 | 3.35 | 2.65 | 0.46 | 0.54 | 0.43 | 0.82 | 0.79 |
| s3 (1,16) wider | 16 | 7.38 | 7.03 | 0.76 | 0.70 | 0.75 | 0.90 | 0.91 |
| s3 (0,23) full | 24 | 20.62 | 27.22 | 0.99 | 0.97 | 0.99 | 0.98 | 1.00 |
| s6 (5,14) **exact box** | 10 | 4.36 | 3.28 | 0.58 | **0.56** | 0.53 | 0.80 | 0.82 |
| s6 (6,14) narrower | 9 | 3.54 | 2.41 | 0.51 | 0.48 | 0.46 | 0.76 | 0.78 |
| s6 (4,15) wider | 12 | 7.56 | 7.02 | 0.77 | 0.79 | 0.76 | 0.91 | 0.91 |
| s6 (0,15) full | 16 | 11.42 | 12.50 | 0.89 | 0.89 | 0.90 | 0.96 | 0.96 |
| s1 (11,17) **exact box** | 7 | 5.66 | 3.74 | 0.68 | **0.63** | 0.63 | 0.82 | 0.83 |
| s1 (10,17) wider | 8 | 6.78 | 5.34 | 0.74 | 0.69 | 0.71 | 0.89 | 0.88 |

Reading:
- The mean of the realized margin matches $E[M]$ within about 0.5. The plug-in expectation is unbiased here.
- The realized margin's SD is 4.3–7.9 AICc units, larger than δ itself.
- Exact boxes have $P(\text{TYPE})$ of only 0.56–0.63.
- The linearized MC agrees with the full nonlinear labeler within the MC error (SE ≈ 0.035 at K = 200). The worst gap is 0.08, at s3 (2,14).

**Caveat:** this covers one rival pair, three curves, and closed-form families. The linearization is expected to degrade where bounds are active, or for multi-modal fits (Hill, BiExp with Δ near its bound). **Conjecture**; to be tested in E-B below.

### 1.5 What should the label be? (Established basis, Proposal)

- **Two different targets answer two different questions (Established basis).** A classifier trained with a strictly proper scoring rule (log-loss, Brier) converges to the conditional probability of its target given its input (Gneiting & Raftery 2007†).
  - Train the **Expert** on the *realized* verdict of the dots it is shown, `label_window` on the actual noisy sample. It then learns $P(\text{verifier says TYPE}\mid\text{data})$. That is what the Expert amortizes (E-003 C2: Expert = amortized verifier).
  - Train on the truth-conditional label $1\{E[M]\ge\delta\}$ instead, and it learns $E[1\{\cdot\}\mid\text{data}]$. That is a design property ("this place is informative"), not a verdict on these dots.
- **Proposal:** use the **power $\pi(W)=P_\varepsilon(\text{verdict}=\text{TYPE}\mid f,W,\sigma)$** as the soft, truth-conditional label for the **Finder** (where to look). Use the **realized verdict**, or a soft label that mixes in $\pi$, for the **Expert** (is it decided on these dots).
  - The power is the expectation of the realized label over noise, so the two are consistent.
  - A soft target $\pi$ lowers label variance relative to a single noisy draw (Rao–Blackwell-style averaging; Conjecture for the training benefit).
- **δ and π₀ are the two Neyman–Pearson knobs (Derived).**
  - δ sets the false-TYPE rate when the rival is true. By symmetry of the normal law, $P(M\ge\delta\mid R\text{ true})\approx\Phi((-E[M_R]-\delta)/s)$.
  - π₀ sets the miss rate when the target is true.
  - The current rule fixes δ and implicitly takes π₀ ≈ 0.5.
  - **Proposal:** δ = 4 (unchanged Convention, E-001 C3) and π₀ = 0.8, the conventional power level (Cohen 1988†). For logistic vs Gompertz this needs $E[M]\approx\delta+0.84\,s\approx 8$.

**Cheap computation (Proposal):**
1. **Screen:** the Gauss formula per rival. It needs only $D_R$, $D_T$, $n$, $k$, which the code already has.
2. **Label:** linearized MC with shared ε across rivals and the target (the joint min over rivals, the misfit check and parsimony are applied exactly as `verdict_from_margins` does). Per window this needs only the Jacobians at the noise-free fits plus a $K\times n$ matrix product. With K = 2000 and n ≤ 30 it takes microseconds next to the fits.
3. **Audit:** full nonlinear MC on a 1–2 % subsample (GPU, §5.3).

**Key computational fact (Derived).** The noise-free fits $\theta_M^*(W)$, residuals $e_M(W)$ and Jacobians do **not depend on σ or δ**. One pass over all windows of a curve can be re-thresholded for any σ, δ or π₀. It can also be reused for σ-augmentation in training at zero extra fit cost. `wmap.py` (§3) uses this.

---

## 2. Contiguous vs non-contiguous support

### 2.1 Support-point theory (Established)
- **Design as a measure; equivalence theorem.** A (continuous) design is a probability measure ξ on the design region (Kiefer & Wolfowitz 1960†; EoM, [Optimal design of experiments](https://encyclopediaofmath.org/wiki/Optimal_design_of_experiments)).
  - T-criterion: $\Delta(\xi)=\inf_{\theta_2}\int(\eta(x)-\eta_2(x,\theta_2))^2\,d\xi(x)$ (Atkinson & Fedorov 1975; Dette & Titoff 2009, eq. 2.4).
  - Equivalence theorem for T-optimality (Atkinson & Fedorov 1975): ξ\* is optimal iff $(\eta(x)-\eta_2(x,\theta_2^*))^2\le\Delta(\xi^*)$ for all $x$, with equality on supp ξ\*.
  - KL version: Aletti et al. 2016, eq. 11, quote: "It is well known that a design ξ\* is optimum if and only if ψ(x, ξ\*) ≤ 0 for any x."
- **Support points sit at the Chebyshev alternation points** (Dette & Titoff 2009, Thm 2.1). Quote: "supp(ξ\*) ⊆ A := {x : |η(x) − η2(x,θ\*(2))| = ‖η − η2(·,θ\*(2))‖∞}". The optimal rival parameter "corresponds to a best uniform approximation of η by the functions η(·,θ(2))".
- **Number of support points.** Quote: "Roughly speaking the number of support points of the T-optimal design is at most m2 + 1, independently of the dimension m1" (Cor. 3.2, from Pukelsheim's Cor. 8.3). For Chebyshev systems on an interval, the set A "has at least m2 + 1 points" (Thm 3.3). For varisolvent rival classes (they cite sums of exponentials and rational functions), η₂ is a best approximation iff the difference "alternates m(θ̄(2)) + 1 times" (Thm 4.2, Braess). T-optimal designs "are usually not unique" (abstract).
- **Alternation (Established):** EoM, [Chebyshev alternation](https://encyclopediaofmath.org/wiki/Chebyshev_alternation).

**Implication (Derived from the above).** Against an $m_R$-parameter rival, the evidence concentrates at about $m_R+1$ points where the deviation hits its extreme with **alternating sign**. Those points are spread across whatever range pins the rival's parameters. A contiguous box must contain all of them, so it is forced to their hull. With several rivals, each has its own alternation set, and the box is forced to the hull of the union.

### 2.2 Measured: the support set on our dots
`/tmp/claude-0/s/505588444660/scratchpad/subset.py` runs greedy backward elimination over **arbitrary** dot subsets. It uses the expected margin vs Gompertz and noise-free refits on each subset with warm starts. `subset_power.py` then takes the realized power of the subset from the real labeler (K = 200).

Seed 3 (24 dots). Full-graph deviation $d_R/\sigma$ per dot:
`[1.9, 1.25, 0.31, -0.58, -1.67, -1.82, -1.22, -0.02, 1.0, 1.54, 1.27, 0.45, -0.08, -0.88, -1.22, -1.26, -1.14, -0.67, -0.42, -0.03, 0.44, 0.71, 0.96, 1.19]`

| design | dots | E[M] | realized P(TYPE) |
|---|---|---|---|
| contiguous exact box (2..15) | 14 | 4.48 | 0.57 |
| greedy subset {0, 4, 5, 9, 14, 15, 23} | 7 | 12.98 | **0.95** |
| greedy subset, 11 dots | 11 | 16.06 | 0.97 |
| full graph | 24 | 20.62 | 0.97 |

On seed 3, the 7 kept dots form **5 clusters with alternating deviation sign**: (+) 0 | (−) 4, 5 | (+) 9 | (−) 14, 15 | (+) 23. That is $m_R+1=5$ for the 4-parameter Gompertz, the pattern Thm 3.3/4.2 predict. Seed 6 (16 dots) shows the same pattern: kept {0 | 7, 8 | 11, 12 | 13 | 15}, signs − | + | − | + | −, with E[M] = 9.8 against 4.4 for the 10-dot contiguous box.

Two further effects (Derived):
1. Seven is the smallest evaluable $n$ for a 4-parameter model plus σ under AICc ($n-k-1>0$).
2. With $D$ fixed, $n\ln(1+D/(n-k))$ *decreases* in $n$. Uninformative filler dots between support points therefore lower the AICc margin.

So the contiguous minimal box and the evidence support are different objects. For this pair, **the evidence is global**: it lives at the alternation points spanning both plateaus and the transition. This matches the Part A table entry ("max-slope point plus enough of both plateaus").

### 2.3 Which representation? (Proposal)
- **(a) Contiguous box: keep it as the Composer-facing object.** Composite curves are sequences of contiguous episodes. A sub-window of an autonomous solution is in-family (E-001 C1), and the Composer needs time intervals. The contiguous box answers "what stretch of time does this Type govern, at what minimum extent".
- **(b) Union of intervals: not recommended as a training target.** The search space is $O(N^4)$ for two pieces, and in general combinatorial. The optimum is non-unique (Dette & Titoff). And it does not make sense to the Composer.
- **(c) Per-dot support map: add it as an auxiliary target.** It tells the Finder/Expert *why* the box has its extent. Evidence is a **set function**: the rival refits to whatever dots are present, so the per-dot evidence $d_R(x)^2/\sigma^2$ depends on the context set. That is the plot caveat in E-006 C2.

  Two principled per-dot quantities, given a context set $S$ (normally the box):
  - **Deletion evidence:** $s_i = D_R(S)-D_R(S\setminus\{i\})\approx e_{R,i}^2/((1-h_{R,ii})\sigma^2)$. This is the classical least-squares deletion identity $RSS-RSS_{(i)}=e_i^2/(1-h_{ii})$ (Cook 1977†; Belsley, Kuh & Welsch 1980†), applied to the linearized rival fit. Dots with large $s_i$ are where the rival cannot copy the truth.
  - **T-optimal weights restricted to the observed dots:** run the Atkinson–Fedorov / first-order algorithm (Aletti et al. 2016, §4) with candidate set = the sample's dots. The weights $w_i$ form a probability vector over dots. Its support marks the alternation dots.

  An **HPD-like** "highest evidence region" is then the smallest set of dots holding a fraction $1-\alpha$ of $\sum_i s_i$. That is the 1-D analogue of a highest-density region (Hyndman 1996†; EoM, [Confidence region](https://encyclopediaofmath.org/wiki/Confidence_region)). Its **hull** is a natural contiguous box candidate, and it is reported as a diagnostic (§6).
- **Diagnostic (Proposal):** for each (Type, rival) pair, record **spread** = hull(support)/width(contiguous box). Spread ≈ 1 means local evidence (e.g. Pulse's first rising dots vs BiExp). Spread ≫ 1 means global-shape evidence (logistic vs Gompertz). Pairs with global evidence should not get "narrow box" worksheets at all.

---

## 3. Uniqueness, stability, and scaling of the box

### 3.1 Measured: ties and σ-scaling
`/tmp/claude-0/s/505588444660/scratchpad/wmap.py` makes one pass of noise-free fits over every window with ≥ 7 dots. It then re-thresholds for each σ multiplier (power from the Gauss approximation of §1.3). "min dots" is the smallest dot count that passes; "ties" are the windows of that size that also pass.

| seed | σ × | min dots by E[M]≥4 (ties) | min dots by π≥0.8 (ties) | full-graph π |
|---|---|---|---|---|
| 3 | 0.5 | 11 (2) | 13 (3) | 1.00 |
| 3 | 1.0 | 14 (3: (1,14), (2,15), (3,16)) | 17 (3) | 0.99 |
| 3 | 1.5 | 16 (1) | 21 (2) | 0.89 |
| 3 | 2.0 | 19 (2) | none | 0.73 |
| 6 | 0.5 | 7 (2) | 8 (1) | 1.00 |
| 6 | 1.0 | 9 (1) | 13 (1) | 0.90 |
| 6 | 1.5 | 13 (1) | none | 0.67 |
| 6 | 2.0 | none | none | 0.47 |

Readings:
- Minimal windows are non-unique: they slide by one dot.
- At the native σ, the π ≥ 0.8 box needs about 3–4 more dots than the E[M] ≥ 4 box.
- At 2σ, seed 6 is non-separable even on the full graph (π = 0.47).

Code note (Measured, by reading the code): `minimal_evidence_window` minimizes τ-**width** with ties broken by margin. It does not minimize dot count. On seed 6 its box is (5,14), with 10 dots, while (7,15) with 9 dots also passes; (7,15) presumably spans a longer τ-width under irregular sampling.

### 3.2 Scaling law (Derived)
$D_R(W)=\sum_{i\in W} r_i e_{R,i}(W)^2/\sigma^2$, where $r_i$ is the replicate count and $e_{R,i}(W)$ is σ-free. For roughly uniform sampling at density ρ (dots per unit τ):
$$D_R(W)\approx \frac{\rho\,\bar r}{\sigma^2}\int_W e_R(x;W)^2\,dx .$$
So the box depends on the sampling and noise only through the **information density** $\rho\bar r/\sigma^2$, to first order. The AICc $n$-terms are second-order corrections.

Consequences:
- Halving σ is worth four times the dots.
- Doubling replicates is worth doubling the density.
- Because $e_R(x;W)$ itself shrinks as $W$ shrinks (the rival copies short stretches better), the minimal box does not scale like $\sigma^2$ in width. It is set by where $\int_W e_R^2$ crosses $D^*\sigma^2/(\rho\bar r)$, where $D^*$ is the D needed for π₀. With large-$n$ Gauss and δ = 4, π₀ = 0.8: $D^*$ solves $(D-4)/(2\sqrt D)=0.84$, i.e. $D^*\approx 10$.

**Replicate mismatch (Measured, by reading the code).**
- `worksheets_for_curve` passes `dots = np.unique(tau_obs)` to `expected_window`, which uses $n$ = number of unique dots and $D=\sum$ over unique dots.
- `label_window` fits on every replicate observation.
- For samples with replicates, `find_case.py` found seeds 4, 5, 9 and 10 with 2–4 observations per dot. On those samples the expected label **understates** $D$ by the replicate factor, so the "exact" box is too wide relative to what the verifier sees.

**Proposal:** weight each dot by $r_i$ in $D$ and use $n=\sum r_i$.

### 3.3 Canonical choice (Proposal)
Order of preference, all from the window power map $\pi(i,j)$:
1. **Primary:** the fewest dots $n(W)$ with $\pi(W)\ge\pi_0$. Dots are the unit of evidence, and $D$ is a sum over dots; τ-width is the secondary key.
2. **Tie-break:** max π, then minimal τ-width, then the window whose centre is closest to the centroid of the support map (§2.3).
3. **Report the tie set:**
   - **core** = intersection of all minimal windows: dots every minimal box needs;
   - **hull** = union of all minimal windows.

   For seed 3 at the native σ (E[M] rule): core = dots 3..14, hull = dots 1..16.
4. **Profile:** keep $\pi$ as a function of window, the whole upper-triangular map. A box is a level set of this map ($\{W:\pi(W)\ge\pi_0\}$) reduced to its minimal elements. The map is stable under small perturbations because π is a smooth function of σ and of the dots. The argmin is not.

---

## 4. Sequential and localized testing

- **SPRT: how many dots until decided (Established).** Wald (1945†); EoM, [Sequential probability ratio test](https://encyclopediaofmath.org/wiki/Sequential_probability_ratio_test) and [Sequential analysis](https://encyclopediaofmath.org/wiki/Sequential_analysis).
  - For simple vs simple, the expected cumulative KL at stopping is $\approx(1-\beta)\ln\frac{1-\beta}{\alpha}+\beta\ln\frac{\beta}{1-\alpha}$.
  - **Derived:** with Gaussian noise the per-dot KL is $d_i^2/(2\sigma^2)$, so the cumulative KL is $D/2$. For α = β = 0.05 this gives $D\approx 5.3$ on average.
  - A fixed-sample NP test with the same α, β needs $\sqrt D\ge z_\alpha+z_\beta=3.29$, i.e. $D\ge10.8$. The current box ($D\approx 3$–4 at $E[M]=4$) is below both.
  - SPRT assumes known parameters for both hypotheses. With refitting, the composite analogue is the GLR/CUSUM family (Page 1954†; Siegmund & Venkatraman 1995†).
  - **Use for us (Proposal):** "dots until decided" reading left-to-right (and right-to-left) is a natural, *directional* box definition for `next_sample_t` / active sampling (E-006 C3.5). It is not a replacement for the symmetric box.
- **Scan statistics and multiscale tests (Literature).**
  - Dümbgen & Spokoiny (2001), *Ann. Statist.* 29:124–152, doi:10.1214/aos/996986504: tests over **all** intervals, with a scale-dependent calibration from Lévy's modulus of continuity. Small windows get an additive penalty of order $\sqrt{2\log(1/|W|)}$, so short windows do not win by multiplicity.
  - Related: SMUCE (Frick, Munk & Sieling 2014†, JRSS-B 76:495–580) for multiscale change-point inference; scan statistics in general (Glaz, Naus & Wallenstein 2001†; Kulldorff 1997†; Walther 2010†).
  - EoM has no "Scan statistic" article that I could confirm (no Wayback snapshot exists under that title).
- **Implication for the Finder (Derived + Conjecture).**
  - At inference, the Finder sees only noisy data. If it proposes the window with the largest *realized* margin among ~200 candidates, that margin is the maximum of correlated, roughly normal variables with SD ≈ 5. It is biased upward (winner's curse), so the verifier's δ is not a calibrated threshold for a Finder-selected window.
  - **Conjecture:** a multiscale-penalized scan $\max_W [M(W) - c\sqrt{2\log(N_{\text{dots}}/n(W))}\cdot s(W)]$ gives a calibrated data-side Finder target. Test this in E-D.
  - Training the Finder on the truth-side power map (§1.5) sidesteps the bias. The bias returns at test time if the Composer trusts the argmax.

---

## 5. Learning the Finder and the Expert

### 5.1 Candidate targets
| target | what it learns | fit to 10–30 dots |
|---|---|---|
| Box regression with IoU loss (Faster R-CNN style, E-001 C4) | one argmin window | poor: the argmin is non-unique and unstable (§3) |
| **Window power map** $\pi_T(i,j)$, all start/end pairs | the whole level-set structure | **best**: ≤ 435 pairs per Type; this is exactly BMN's "boundary-matching confidence map" (Lin et al. 2019, ICCV, arXiv:1907.09702), which scores all (start, end) proposals densely in one pass |
| Per-dot support or deletion-evidence map | where the rival cannot copy | good auxiliary; segmentation-style per-token head |
| Amortized model posterior (Radev et al. 2021, IEEE TNNLS, doi:10.1109/TNNLS.2021.3124052; BayesFlow, Radev et al. 2020†) | $p(\text{Type}\mid\text{data})$ for the whole curve | good for the global Composer prior, but does not localize |

Radev et al. (2021), quotes: the method "is purely simulation-based" and "is designed to amortize the cost of simulation over multiple models, datasets, and dataset sizes". It is trained to "minimize the expected logarithmic loss over all simulated datasets", with a Dirichlet over model probabilities. The paper itself notes that "the introduction of the KL regularizer renders the loss no longer strictly proper", which induces "a trade-off between calibration and epistemic uncertainty". For simulation-based inference in general, see Cranmer, Brehmer & Louppe (2020†, PNAS, doi:10.1073/pnas.1912789117).

**Proposal:** one shared encoder with three heads.
1. **Window head:** for each Type $T$, $\hat\pi_T(i,j)=\sigma(\langle u_T(h_i),v_T(h_j)\rangle + b_T(n_{ij}))$, a bilinear start-end scorer (BMN / span-extraction style). Loss: BCE against the soft $\pi_T(i,j)$, masked to windows with ≥ $k_T+3$ dots.
2. **Dot head:** per-dot, per-Type support $\hat s_{T,i}$. Loss: BCE or KL against normalized deletion evidence, or against the T-optimal weights.
3. **Curve head:** per-Type OvR "whole curve is TYPE" (= $\pi_T(1,N)$), plus an "is decided" logit.

The Expert keeps the E-003 C4 input (box mask on a wider view). It is trained on realized verdicts, with π as an auxiliary soft target.

### 5.2 Why a power map rather than boxes (Established + Proposal)
- Proper-scoring training on a soft target yields calibrated $\hat\pi$ (Gneiting & Raftery 2007†). Any box rule (π₀, tie-breaks, core/hull) can be derived **after** training without relabeling. δ and π₀ remain tunable on a dev set without touching the frozen holdout (E-008 C4).
- IoU-regression on an unstable argmin teaches a fixed box shape. That is the hand-rule problem of E-005 C2 again.

### 5.3 Colab L4 plan (Proposal; throughput figures are Conjecture until benchmarked)

**Labeling is the bottleneck, not training.** Per curve and target: ~200–400 windows × (1 + 3) families × multistart.
- On CPU today: about 1–15 s per curve for closed forms (`find_case.py`: 0.5–15 s for one rival with the pruned search), and much more with Hill ODE fits (E-005 C3).
- **GPU batching:** write the closed-form families in JAX or PyTorch and run batched Levenberg–Marquardt with `vmap` over curves × windows × starts. All windows of all curves in a batch are independent ≤ 30-point, ≤ 6-parameter least-squares problems: about $10^5$–$10^6$ tiny problems per batch. They fit easily in 24 GB.
  - Warm starts: global-τ parameters from the full-curve fit (E-001 C1, already used by `warm`).
  - Hill: integrate with a batched fixed-step RK4/Radau in JAX (e.g. diffrax) on a fine grid, or label Hill on CPU in parallel.
- **Linearized-MC power:** Jacobians come from autodiff at the optimum. π for every window and every σ multiplier follows from batched $K\times n$ matmuls. This is negligible next to the fits.
- **Audit:** full nonlinear MC (K = 200 refits) on 1–2 % of windows, to check calibration of the linearization (experiment E-B).

**Dataset:**
- **Size:** 200k–1M curves over 11 Types; balanced; variants; σ, density and replicate ranges wider than at test (E-003 C3).
- **Free augmentation:** σ-rescaling re-uses the same fits (§1.5).
- **Model:** transformer encoder over ≤ 30 dot tokens $(\tau,y,\Delta\tau,\text{replicate count},\text{mask})$ plus a σ token when known; 4–6 layers, $d$ = 128–256, about 1–5M parameters.
- **Training:** a few epochs over 1M curves × 30 tokens should take tens of minutes on an L4 (Conjecture).
- **Labeling estimate (Conjecture, to benchmark first):** 10⁵ closed-form curves in a few GPU-hours.

---

## 6. Concrete recommendation

### 6.1 Refined box definition (Proposal)
Inputs:
- the noise-free truth $f$ on dots $x_1<\dots<x_N$ with replicate counts $r_i$;
- noise σ, target $T$, rivals $\mathcal R=$ `CONFUSABLE_NEIGHBORS[T]`;
- δ = 4, π₀ = 0.8, $K$ = 2000.

For every contiguous window $W=[i,j]$ with $n_W=\sum_{l\in W}r_l$:
1. **Noise-free fits (σ-free; cached).** For each $M\in\{T\}\cup\mathcal R$, fit $\theta_M^*(W)$ to $f$ on $W$ with weights $r_l$. Keep the residuals $e_M$ and the QR basis $Q_M$ of the weighted Jacobian.
2. **Power by linearized MC (shared noise).** Draw $\varepsilon^{(k)}\sim N(0,\mathrm{diag}(1/r))$, $k\le K$. Let $\mathrm{RSS}_M^{(k)}=\|(I-Q_MQ_M^\top)(e_M/\sigma+\varepsilon^{(k)})\|_r^2$ and $\mathrm{verdict}^{(k)}$ = `verdict_from_margins` on the AICc margins, after the misfit check on $\mathrm{RSS}_T^{(k)}$. Set
   - $\pi(W)=\frac1K\sum_k 1\{\mathrm{verdict}^{(k)}=\text{TYPE}\}$;
   - $\pi_R(W)$ per rival, for diagnostics.
3. **Box:** $B^*=\arg\min_{W:\pi(W)\ge\pi_0}\big(n_W,\,-\pi(W),\,\text{width}(W)\big)$. **core** = $\bigcap$ and **hull** = $\bigcup$ over all windows that tie with $B^*$ on $n_W$.
4. **Support map on $B^*$** (and on the full curve): per rival, $s_{R,l}=r_l e_{R,l}^2/((1-h_{R,ll})\sigma^2)$. Report $\min_R$ and the arg-min rival per dot. **spread** = hull of the dots holding 90 % of $\sum_l s_l$, divided by width($B^*$), with $s$ computed on the full curve.
5. If no window reaches π₀, the curve is non-separable at π₀. Report $\pi(1,N)$ as its separability.

Pseudo-code:
```python
def power_map(td, ut, dots, reps, target, rivals, sigma, delta=4.0, pi0=0.8, K=2000, rng=...):
    fits = {}                                    # sigma-free cache: (i,j,M) -> (e, Q, k)
    for i, j in windows(dots, min_n=k_min+3):
        for M in (target, *rivals):
            fits[i, j, M] = noise_free_fit(M, dots[i:j+1], f(dots[i:j+1]), w=reps[i:j+1], warm=...)
    eps = rng.standard_normal((K, N)) / np.sqrt(reps)   # one draw shared by all windows and models
    pi = {}
    for (i, j) in windows:
        rss = {M: weighted_proj_rss(fits[i,j,M], eps[:, i:j+1], sigma) for M in (target, *rivals)}
        n = reps[i:j+1].sum()
        ok = rss[target] / ((n - k(target)) ) <= misfit_chi2          # same misfit rule as label_window
        margins = {R: aicc(rss[R], n, k(R)) - aicc(rss[target], n, k(target)) for R in rivals}
        type_ = ok & all_(margins[R] >= required_margin(target, R, delta) for R in rivals)
        pi[i, j] = type_.mean()
    box = min((w for w in pi if pi[w] >= pi0), key=lambda w: (n_of(w), -pi[w], width(w)), default=None)
    return pi, box, core_hull(pi, box, pi0), support_map(fits, box, sigma)
```

### 6.2 Code changes (Proposal; not implemented)
- **`evidence.py`**
  - Add `WindowFit` (σ-free cache: residuals, QR of the Jacobian, $k$, form) and `fit_all_windows(...)`. This reuses the `warm` logic and replaces the per-σ refits.
  - Add `power(window_fits, sigma, delta, K, rng)` → π and per-rival π, plus `gauss_power(...)` as a fast screen.
  - Add `power_box(...)` with the (n, −π, width) ordering, core and hull.
  - Add `support_map(...)` (deletion evidence).
  - Weight by replicate counts in `expected_window`; this fixes the unique-dots mismatch.
  - Keep `minimal_evidence_window` for backward compatibility and comparison.
- **`worksheets.py`**
  - Per sheet, add `power`, `power_by_rival`, `label_expected` (the current rule), `label_realized` (`label_window` on the shown noisy dots), `core`, `hull` and `support`.
  - Add a per-curve `power_map` record (upper-triangular, rounded to 2 decimals).
  - Rebase `exact` on `power_box`.
  - Sample `wider` and `narrower` from the map, so their π values straddle π₀.
  - Emit a `near-miss` kind with $0.3<\pi<\pi_0$, flagged so that training can ignore it as in the Faster R-CNN ignore band (E-001 C4).
  - Define `featureless` by low π *and* low oracle discriminability, $\Phi(\sqrt{D}/2)<0.65$, rather than by the full-graph-fit deviation weights. That removes the plot caveat of E-006 C2.
- **`label.py`:** no rule change. `verdict_from_margins` stays the single source of the verdict, and the power computation calls it.

### 6.3 Validation experiments (Proposal; measurable criteria)
- **E-A, calibration of the label.** 30 curves per Type (Hill included, run on CPU) × {box, box ± 2 dots, full}. Compare linearized-MC π against full nonlinear MC (K = 200 `label_window` refits).
  - *Success:* mean |Δπ| ≤ 0.05 and max |Δπ| ≤ 0.12 per Type.
  - *If it fails:* use the nonlinear MC only for the failing Types.
  - Status so far: logistic/Gompertz at 11 windows, mean |Δπ| ≈ 0.03, max 0.08 (Measured, §1.4).
- **E-B, does the box deliver what it promises?** For each Type, draw fresh noise on the shown design and run `label_window` on (a) the current expected-margin box and (b) the power box.
  - *Success:* (b) has realized P(TYPE) in [0.75, 0.85] for every Type, against (a) ≈ 0.5–0.65 (Measured on 3 logistic curves).
  - Also report the median dot count of (a) and (b), and the non-separable fraction.
- **E-C, stability.** Perturb σ by ±10 %, jitter the dot times within the sampling style, and redraw the replicate pattern.
  - *Success:* the median 1-D IoU between perturbed and unperturbed power boxes is ≥ 0.8. For the map, the Spearman ρ between perturbed π maps is ≥ 0.9.
  - Compare against the current box.
- **E-D, Finder learnability and the winner's curse.** Train the §5 model on Colab (start with 100k curves).
  - *Success:*
    - held-out calibration ECE ≤ 0.05 on $\hat\pi(i,j)$;
    - the box derived from $\hat\pi$ has realized P(TYPE) within 0.05 of the box derived from the true π;
    - on Finder-selected windows, the realized-margin threshold that gives a 5 % false-TYPE rate (rival-true curves) is reported and compared with δ = 4. This measures the selection bias.
- **E-E, non-locality census.** For every (Type, rival) pair, the median *spread* (§6.1 step 4) and the size of the greedy support subset.
  - *Deliverable:* a table that adds a "local / global evidence" column to Part A of `type_evidence_definitions.md`.
  - *Prediction (Conjecture):* logistic/Gompertz, Sqrt/Log and Exp/MM are global; Pulse/BiExp and DampedWave/Pulse are local.

---

## 7. Claim status table

| # | Claim | Status |
|---|---|---|
| 1 | Nested LR (F) statistic is noncentral with noncentrality = D (T-criterion) | Established (Dette & Titoff 2009 §2; EoM noncentral χ²) |
| 2 | Non-nested LR is asymptotically normal (Vuong) / Cox-centered | Literature |
| 3 | Margin ≈ N(D, 4D) for large n; P(M>0) ≈ Φ(√D/2) = NP oracle; D = 2 KL | Derived (+ Established NP/KL) |
| 4 | At E[M] = δ the realized P(TYPE) ≈ 0.5; measured 0.56–0.63 on exact boxes | Derived + Measured |
| 5 | Linearized MC reproduces the nonlinear labeler's P(TYPE) within ≈ 0.05 | Measured (one rival pair, 11 windows) |
| 6 | T-optimal support ⊆ alternation set; ≥ m₂+1 points for Chebyshev systems; an optimal design with m₂+1 support points exists; not unique | Established (Dette & Titoff 2009) |
| 7 | 7 alternating dots beat the 14-dot contiguous box (P 0.95 vs 0.57) | Measured (2 curves) |
| 8 | Minimal windows are non-unique; the box grows with σ, roughly through ρ r̄/σ² | Measured + Derived |
| 9 | Replicates are ignored by `expected_window`; the box minimizes width, not dots | Measured (code reading) |
| 10 | Train the Finder on the power map (BMN-style), the Expert on realized verdicts | Proposal |
| 11 | A multiscale-penalized scan gives a calibrated data-side Finder target | Conjecture |
| 12 | GPU labeling throughput figures | Conjecture |

---

## 8. Reproduction

All scripts are in `/tmp/claude-0/s/505588444660/scratchpad/` and are run with `uv run python` from `/home/user/retrofit`. Each uses only repo functions (`fit_type`, `label_window`, `expected_window`, `window_edges`, `_expected_aicc`).
- `find_case.py`: logistic curves (seeds 0–11) with a Gompertz-only evidence box.
- `mc_margin.py <seed> <K> "<windows>"`: expected vs linearized-MC vs nonlinear-MC margins (§1.4).
- `gauss.py`: closed-form normal approximations (§1.4).
- `subset.py <seed>`, `subset_power.py <seed> "<subset>" <K>`: non-contiguous support (§2.2).
- `wmap.py <seed>`: σ-free window map, ties and σ-scaling (§3.1).

---

## References

EoM entries were unreachable during this session (HTTP 502); they are cited as canonical definitions.
- EoM, Optimal design of experiments. https://encyclopediaofmath.org/wiki/Optimal_design_of_experiments
- EoM, Kullback–Leibler information. https://encyclopediaofmath.org/wiki/Kullback-Leibler_information
- EoM, Neyman–Pearson lemma. https://encyclopediaofmath.org/wiki/Neyman%E2%80%93Pearson_lemma
- EoM, Non-central chi-squared distribution. https://encyclopediaofmath.org/wiki/Non-central_chi-squared_distribution
- EoM, Likelihood-ratio test. https://encyclopediaofmath.org/wiki/Likelihood-ratio_test
- EoM, Statistical hypotheses, verification of. https://encyclopediaofmath.org/wiki/Statistical_hypotheses,_verification_of
- EoM, Sequential probability ratio test. https://encyclopediaofmath.org/wiki/Sequential_probability_ratio_test
- EoM, Sequential analysis. https://encyclopediaofmath.org/wiki/Sequential_analysis
- EoM, Chebyshev alternation. https://encyclopediaofmath.org/wiki/Chebyshev_alternation
- EoM, Confidence region. https://encyclopediaofmath.org/wiki/Confidence_region

Papers:
- Aletti, G., May, C. & Tommasi, C. (2016). KL-optimum designs: theoretical properties and practical computation. *Statistics and Computing*. doi:10.1007/s11222-014-9515-8; arXiv:1212.3556 (read in full).
- Atkinson, A. C. & Fedorov, V. V. (1975). The design of experiments for discriminating between two rival models. *Biometrika* 62:57–70. doi:10.1093/biomet/62.1.57†
- Belsley, D. A., Kuh, E. & Welsch, R. E. (1980). *Regression Diagnostics*. Wiley.†
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed.†
- Cook, R. D. (1977). Detection of influential observation in linear regression. *Technometrics* 19:15–18.†
- Cox, D. R. (1962). Further results on tests of separate families of hypotheses. *JRSS B* 24:406–424.†
- Cranmer, K., Brehmer, J. & Louppe, G. (2020). The frontier of simulation-based inference. *PNAS* 117:30055–30062. doi:10.1073/pnas.1912789117†
- Davies, R. B. (1980). Algorithm AS 155: the distribution of a linear combination of χ² random variables. *Applied Statistics* 29:323–333.†
- Dette, H. & Titoff, S. (2009). Optimal discrimination designs. *Ann. Statist.* 37(4):2056–2082. doi:10.1214/08-AOS635; arXiv:0908.1912 (read in full).
- Dümbgen, L. & Spokoiny, V. G. (2001). Multiscale testing of qualitative hypotheses. *Ann. Statist.* 29(1):124–152. doi:10.1214/aos/996986504
- Frick, K., Munk, A. & Sieling, H. (2014). Multiscale change point inference. *JRSS B* 76:495–580.†
- Glaz, J., Naus, J. & Wallenstein, S. (2001). *Scan Statistics*. Springer.†
- Gneiting, T. & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102:359–378.†
- Hurvich, C. M. & Tsai, C.-L. (1989). Regression and time series model selection in small samples. *Biometrika* 76:297–307.†
- Hyndman, R. J. (1996). Computing and graphing highest density regions. *The American Statistician* 50:120–126.†
- Imhof, J. P. (1961). Computing the distribution of quadratic forms in normal variables. *Biometrika* 48:419–426.†
- Kiefer, J. & Wolfowitz, J. (1960). The equivalence of two extremum problems. *Canad. J. Math.* 12:363–366.†
- Kulldorff, M. (1997). A spatial scan statistic. *Comm. Statist. Theory Methods* 26:1481–1496.†
- Lin, T., Liu, X., Li, X., Ding, E. & Wen, S. (2019). BMN: Boundary-Matching Network for temporal action proposal generation. *ICCV*. arXiv:1907.09702
- Linhart, H. (1988). A test whether two AIC's differ significantly. *S. Afr. Statist. J.* 22:153–161 (venue not re-verified).†
- López-Fidalgo, J., Tommasi, C. & Trandafir, P. C. (2007). An optimal experimental design criterion for discriminating between non-normal models. *JRSS B* 69(2):231–242. doi:10.1111/j.1467-9868.2007.00586.x
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika* 41:100–115.†
- Radev, S. T., D'Alessandro, M., Mertens, U. K., Voss, A., Köthe, U. & Bürkner, P.-C. (2021). Amortized Bayesian model comparison with evidential deep learning. *IEEE TNNLS*. doi:10.1109/TNNLS.2021.3124052; arXiv:2004.10629
- Radev, S. T. et al. (2020). BayesFlow: learning complex stochastic models with invertible neural networks. *IEEE TNNLS* 33:1452–1466.†
- Shibata, R. (1976). Selection of the order of an autoregressive model by Akaike's information criterion. *Biometrika* 63:117–126.†
- Shimodaira, H. (1997). Assessing the error probability of the model selection test. *Ann. Inst. Statist. Math.* 49 (https://www.ism.ac.jp/editsec/aism/49/26.html).
- Shimodaira, H. (1998). An application of multiple comparison techniques to model selection. *Ann. Inst. Statist. Math.* 50:1–13. doi:10.1023/A:1003483128844
- Siegmund, D. & Venkatraman, E. S. (1995). Using the generalized likelihood ratio statistic for sequential detection of a change-point. *Ann. Statist.* 23:255–271.†
- Vuong, Q. H. (1989). Likelihood ratio tests for model selection and non-nested hypotheses. *Econometrica* 57(2):307–333. doi:10.2307/1912557
- Wald, A. (1945). Sequential tests of statistical hypotheses. *Ann. Math. Statist.* 16:117–186.†
- Walther, G. (2010). Optimal and fast detection of spatial clusters with scan statistics. *Ann. Statist.* 38:1010–1033.†
- Wilks, S. S. (1938). The large-sample distribution of the likelihood ratio for testing composite hypotheses. *Ann. Math. Statist.* 9:60–62.†
