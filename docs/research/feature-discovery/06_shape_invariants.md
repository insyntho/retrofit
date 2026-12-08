# Shape invariants, transformations and descriptors for curve families

Scope: invariants and transformations of the 10 curve families, log-derivative diagnostics, elastic shape analysis, multiscale/symbolic/signature representations, landmark detection from sparse dots, and principled exponential-vs-Michaelis–Menten separation.

Convention: **F#** = finding supported by a source; **I#** = inference or derivation made from the cited findings (not a claim of the source). Every F carries a source with a link, and author/year/venue where the source provides them.

---

## Q1. Which family distinctions are invariant under which transformations?

### Findings

**F1. The logarithmic derivative is the coordinate-free "rate".** For a positive curve $u(t)$, relative growth rate is $r(t)=\frac{u'}{u}=\frac{d}{dt}\log u$. This is the standard definition in mathematical biology and forestry.
— Pommerening & Muszta (2016), *Ecological Modelling* 320:383–392, [PDF](https://pommerening.org/wiki/images/0/05/PommereningMuszta2016.pdf); see also [RGR concepts, rseco.org](https://rseco.org/book/export/html/100.html).

**F2. Constant relative rate ⇔ exponential, and then halving/doubling time is constant.** "If a population or an organism has a constant relative growth rate then doubling time is also constant, and that population must be growing at an exponential rate." Doubling time $T_d=\ln 2/r$.
— [RGR concepts, rseco.org](https://rseco.org/book/export/html/100.html); Pommerening & Muszta (2016), [PDF](https://pommerening.org/wiki/images/0/05/PommereningMuszta2016.pdf).

**F3. Exponential = affine in log-height.** Taking logs of $u=Ae^{kt}$ gives $\log u=\log A+kt$, i.e. a straight line; ln-transformed exponential growth data yield straight lines whose slope is $r$.
— [RGR concepts, rseco.org](https://rseco.org/book/export/html/100.html); ["Scaling in biology", *Current Biology* (2009)](https://www.cell.com/current-biology/fulltext/S0960-9822(08)01411-5).

**F4. Power law = affine in log-log.** $y=Cx^a \Rightarrow \log y=\log C+a\log x$. Allometric relations "typically … are close to straight lines" on double-log plots, with the exponent as slope.
— Huxley & Tessier (1936), summarized in [Scitable, "Allometry: The Study of Biological Scaling"](https://www.nature.com/scitable/knowledge/library/allometry-the-study-of-biological-scaling-13228439/); Cornette & Ackerman (2013), *Calculus for the Life Sciences I*, Def. 5.5.1 and Eq. 5.30, [PDF](https://ocw.nthu.edu.tw/upload/news_attach/645/Calc_for_Life%20_Sciences_I.pdf).

**F5. Power laws are forced by self-similarity, not just convenient.** Homogeneous ("self-similar") equations admit only power-function solutions; whenever evolution conserves organ shape up to stretching, Huxley's power law must arise.
— Stevens (2009), *Journal of Biology* 8:14, [link](https://jbiol.biomedcentral.com/articles/10.1186/jbiol119); [PMC version](https://pmc.ncbi.nlm.nih.gov/articles/PMC2687774/).

**F6. Allometry is exactly proportionality of relative growth rates.** If $y=Cx^a$ then $\frac{y'}{y}=a\frac{x'}{x}$.
— Cornette & Ackerman (2013), *Calculus for the Life Sciences I*, Eq. 5.30 and Exercise 5.5.9, [PDF](https://ocw.nthu.edu.tw/upload/news_attach/645/Calc_for_Life%20_Sciences_I.pdf).

**F7. Logistic = point symmetry about the half-maximum.** The logistic satisfies $1-f(x)=f(-x)$, so $x\mapsto f(x)-\tfrac12$ is odd: the graph is rotationally symmetric about $(0,\tfrac12)$ (after centering time and scaling height).
— [Logistic Growth Model, UTSA Math wiki](https://mathresearch.utsa.edu/wiki/index.php?title=Logistic_Growth_Model); [Wolfram MathWorld, "Sigmoid Function"](https://mathworld.wolfram.com/SigmoidFunction.html).

**F8. Logistic = affine in logit coordinates.** The sigmoid is the solution of $s'=s(1-s)$; equivalently $\mathrm{logit}(s)=\log\frac{s}{1-s}$ is linear in $t$. The logistic has its inflection exactly at half the carrying capacity, where absolute growth rate is maximal.
— [Wolfram MathWorld, "Sigmoid Function"](https://mathworld.wolfram.com/SigmoidFunction.html); [OpenStax/LibreTexts, "The Logistic Equation"](https://math.libretexts.org/Bookshelves/Calculus/Calculus_(OpenStax)/08%3A_Introduction_to_Differential_Equations/8.04%3A_The_Logistic_Equation); [UTSA wiki](https://mathresearch.utsa.edu/wiki/index.php?title=Logistic_Growth_Model).

**F9. Michaelis–Menten is a saturating hyperbola with a half-saturation constant, and it linearizes in reciprocals.** $dS/dt=-\nu S/(K+S)$, with $K$ the half-saturation constant. The classic linearizations tabulate exactly this: inverse $Y=1/(a+bX)$ becomes $Y'=1/Y$, $X'=X$ (Lineweaver–Burk); logarithm $Y=a+b\ln X$ becomes $Y'=Y$, $X'=\ln X$; power $Y=aX^b$ becomes $Y'=\ln Y$, $X'=\ln X$.
— Subramanian et al. (2025), arXiv:2502.04867, [link](https://arxiv.org/html/2502.04867v2); FAO/CIRAD, *Manual for building tree volume and biomass allometric equations* (2013), [PDF](https://foris.fao.org/static/allometric/Manual_EN_WEB.pdf) (model-linearization table).

**F10. Michaelis–Menten collapses to exponential at low substrate.** For $S\ll K$, $dS/dt\approx-(\nu/K)S$, a first-order exponential decay, and this is exactly the regime where $K$ becomes practically non-identifiable.
— Subramanian et al. (2025), arXiv:2502.04867, [link](https://arxiv.org/html/2502.04867v2).

**F11. Biexponential degenerates to monoexponential at equal rates.** Fitting a biexponential to monoexponential decay data gives "a degenerate solution showing two components with $T_2$'s equal to the simulated monoexponential input value"; model choice is typically settled by AIC or Bayesian evidence, not by fit quality alone.
— ["Anomalous T2 Relaxation in Normal and Degraded Cartilage", *PMC4779070*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4779070/); [IVIM model-selection abstract, ISMRM 2012](https://cds.ismrm.org/protected/12MProceedings/PDFfiles/2029.pdf); Beeman et al. (2015), *Tomography*, [PMC6024409](https://pmc.ncbi.nlm.nih.gov/articles/PMC6024409).

**F12. Time warping is a group action, and the principled quotient is the SRVF/Fisher–Rao one.** Under reparameterization $\gamma$, the square-root velocity function transforms as $(q\circ\gamma)\sqrt{\gamma'}$, and the $L^2$ distance is invariant; the shape space is the quotient of (a submanifold of) the unit Hilbert sphere by rotation and reparameterization.
— Srivastava et al. (2011), *IEEE TPAMI*, [IEEE](http://ieeexplore.ieee.org/document/5601739); Srivastava & Klassen (2016), *Functional and Shape Data Analysis*, Springer; tutorial [PMC6612445](https://pmc.ncbi.nlm.nih.gov/articles/PMC6612445).

**F13. Path signatures are reparameterization-invariant and order-sensitive.** The signature is the collection of iterated integrals; it characterizes a path up to reparameterization, satisfies Chen's identity $S(X\star Y)=S(X)\otimes S(Y)$, and gives universal nonlinear features whose dimension depends on channel count and depth, not on the number of samples.
— Lyons (1998), rough path theory, as surveyed in ["Signature methods in machine learning", *EMS Press* (2025)](https://ems.press/journals/emss/articles/14298608); [sktime signature docs](https://www.sktime.net/docs/examples/transformation/signature-method).

### Inferences

- **I1. The 10 labels are not 10 distinct shapes.** Under the charts above: linear, sqrt and log are the same power-law family ($a=1$, $a=\tfrac12$, and the $a\to0$ limit after the Box–Cox-style offset); Michaelis–Menten is Hill with $n=1$; Hill in $x$ is exactly logistic in $t=\log x$ (put $x=e^{t}$: $\frac{x^n}{K^n+x^n}=\frac{1}{1+e^{-n(t-t_0)}}$); and exponential is the small-$x$ limit of Michaelis–Menten (F10). So the generator graph is roughly: **{linear, sqrt, log} ⊂ power**, **{exponential} ⊂ {MM} ⊂ {Hill ≡ logistic}**, plus the two non-monotone families (pulse, damped wave) and biexponential mixtures.
- **I2. Invariance groups, family by family.** Exponential is invariant under simultaneous time translation and log-height translation ($t\mapsto t+b$, $\ln u\mapsto\ln u-kb$; F3). Power law is invariant under simultaneous scaling ($t\mapsto st$, $u\mapsto s^a u$; F4–F5). Logistic is invariant under the point reflection $(t,u)\mapsto(2t_0-t,\,L-u)$ plus horizontal scaling (F7–F8). MM is invariant under the reciprocal chart $(t,u)\mapsto(1/t,1/u)$ (F9). Biexponential is invariant under permutation of the two components. Pulse is invariant under time translation but not scaling. Damped wave is invariant under time translation and under the log-envelope affine map.
- **I3. What is *not* invariant.** Arbitrary monotone time warping destroys every parameter in the list except the number of extrema and the sign of the derivative; only the SRVF/Fisher–Rao quotient (F12) or a signature (F13) makes warping a nuisance. Vertical affine maps $u\mapsto cu+d$ preserve exponential *only if $d=0$*; they preserve logistic with $L\mapsto cL+d$; they preserve power law only through the log-slope. So "is this family X?" is ill-posed unless the allowed vertical offset is fixed.

### Gaps

- No source found that states the full group-theoretic classification of these families as a group action; I1–I3 are my derivation from the cited linearizations.
- No source found on invariant descriptors under the full affine group for *short* segments; the elastic literature treats continuous curves, not 6–25 points.

---

## Q2. Logarithmic derivative, characteristic time and higher-order ratios

### Findings

**F14. Relative growth rate is the standard diagnostic across mathematical biology.** $p(t)=y'/y=\frac{d}{dt}\log y$; "studying the relative growth of $y(t)$ is … equivalent to studying the absolute growth of $\log y(t)$."
— Pommerening & Muszta (2016), *Ecological Modelling* 320:383–392, [PDF](https://pommerening.org/wiki/images/0/05/PommereningMuszta2016.pdf).

**F15. The reciprocal relative rate is a characteristic time, and it is model-specific.** Doubling time $T_d=\ln 2/r$; for decay the e-folding time is $-u/u'$. Constant for exponential, growing for any decelerating curve.
— [RGR concepts, rseco.org](https://rseco.org/book/export/html/100.html); Pommerening & Muszta (2016), [PDF](https://pommerening.org/wiki/images/0/05/PommereningMuszta2016.pdf).

**F16. Relative growth rate of standard growth models declines in a "reverse sigmoid".** The paper tabulates relative growth rate functions for Chapman–Richards, Gompertz, Korf, logistic, monomolecular and Weibull models; RGR starts near 1 (exponential phase), declines fastest around the inflection, then approaches zero.
— Pommerening & Muszta (2016), *Ecological Modelling* 320:383–392, Table and Fig. 1, [PDF](https://pommerening.org/wiki/images/0/05/PommereningMuszta2016.pdf).

**F17. Growth-rate quantities are confounded with one another.** RGR is not independent of its components (net assimilation rate × leaf mass ratio), and comparisons of derived rates require care; this is the formal version of "ratios of ratios are unstable."
— Pommerening & Muszta (2016), [PDF](https://pommerening.org/wiki/images/0/05/PommereningMuszta2016.pdf); Hunt (1982) via [Methods of modelling relative growth rate, *Forest Ecosystems* (2015)](https://link.springer.com/article/10.1186/s40663-015-0029-4).

**F17a. Relative derivatives form an algebra, so descriptors compose.** For positive functions, $\frac{(fg)'}{fg}=\frac{f'}{f}+\frac{g'}{g}$, $\frac{(f/g)'}{f/g}=\frac{f'}{f}-\frac{g'}{g}$, and $\frac{(f^k)'}{f^k}=k\frac{f'}{f}$; in particular the relative derivative of $e^{\alpha t}$ is the constant $\alpha$, and of $t^k$ is $k/t$.
— Lecomte (2025), "Relative derivatives", [notes](https://victorlecomte.com/notes/relative-derivatives.html).

**F18. Which ratios are estimable is governed by practical identifiability (Fisher information / profile likelihood), not by algebraic invertibility.** Michaelis–Menten is structurally identifiable but practically non-identifiable when $S(0)\ll K$; profile likelihoods for $K_m$ can be bounded only from below.
— Heinrich et al. (2025), *Current Opinion in Systems Biology* 42:100556, [PDF](https://jeti.uni-freiburg.de/papers/1-s2.0-S2452310025000162-main.pdf); ["A Systematic Computational Framework for Practical Identifiability Analysis", PMC12463036](https://pmc.ncbi.nlm.nih.gov/articles/PMC12463036/).

### Inferences

- **I4. The first three log-derivative invariants, and their family fingerprints.** Define $r=u'/u$ (rate), $\varepsilon=tu'/u=d\log u/d\log t$ (elasticity), $\tau=1/r$ (characteristic time), $\kappa=u u''/(u')^2$:

| family | $u$ | $r$ | $\varepsilon$ | $\tau$ |
|---|---|---|---|---|
| exponential | $e^{kt}$ | $k$ | $kt$ | $1/k$ (constant) |
| power (incl. sqrt, linear) | $t^a$ | $a/t$ | $a$ (constant) | $t/a$ |
| log | $a\ln t+b$ | $\frac{a}{t(a\ln t+b)}$ | $\frac{a}{a\ln t+b}$ | $\frac{t(a\ln t+b)}{a}$ |
| Michaelis–Menten | $\frac{Vt}{K+t}$ | $\frac{K}{t(K+t)}$ | $1-\frac{u}{V}$ | $\frac{t(K+t)}{K}$ |
| Hill | $\frac{Vt^n}{K^n+t^n}$ | $\frac{nK^n}{t(K^n+t^n)}$ | $n\left(1-\frac{u}{V}\right)$ | $\frac{t(K^n+t^n)}{nK^n}$ |
| logistic | $\frac{L}{1+e^{-k(t-t_0)}}$ | $k\left(1-\frac{u}{L}\right)$ | $kt\left(1-\frac{u}{L}\right)$ | $\frac{1}{k(1-u/L)}$ |
| biexponential | $a e^{-k_1t}+(1-a)e^{-k_2t}$ | mixture-weighted mean of $k_1,k_2$ | between $k_1t$ and $k_2t$ | between $1/k_1$ and $1/k_2$ |

  Consequences: exponential has **flat** $\tau$; power law has $\varepsilon$ **constant**; MM and Hill lie on the **straight lines** $\varepsilon=1-h$ and $\varepsilon=n(1-h)$ in the plane of normalized height $h=u/V$ versus elasticity (the Hill slope directly reads out $n$); logistic is $\varepsilon=(1-h)\,[\mathrm{logit}(h)+kt_0]$. $\kappa=1$ for exponential, $(a-1)/a$ for power, and $-u/a$ for log.
- **I5. $\tau$ diverges differently and that is a fingerprint.** $\tau=t/a$ (linear) for power, $t^2/K$ (quadratic) for MM at large $t$, and $1/(k(1-h))$ (hyperbolic) for logistic as $h\to1$. For biexponential, $\tau$ interpolates monotonically between $1/k_1$ and $1/k_2$.
- **I6. All these descriptors are invariant under vertical scaling (and time affine maps), not under vertical translation.** $\varepsilon$ and $\kappa$ are invariant under $u\mapsto cu$ and $t\mapsto at+b$; $r$ and $\tau$ carry units. So they must be evaluated on background-subtracted, normalized curves, and the normalization choice is itself a modelling decision.

### Gaps

- No primary source found for "higher-order ratios" as a named diagnostic in allometry; the elasticity/$\kappa$ treatment is my derivation from the log-derivative definition (F14).
- The specific "characteristic time" terminology appears mostly in pharmacokinetics and physics; I found no single review tying it to curve-family classification.

---

## Q3. Elastic shape analysis: comparing segments of different lengths

### Findings

**F19. SRVF turns an elastic metric into $L^2$ and makes reparameterization an isometry.** $q(t)=\dot\beta(t)/\sqrt{|\dot\beta(t)|}$; the natural metric on SRVF space is $L^2$; the map is a bijection between absolutely continuous curves and $L^2$ functions (up to translation). Translation is automatically removed because $q$ depends only on the derivative.
— Srivastava et al. (2011), *IEEE TPAMI*, [IEEE](http://ieeexplore.ieee.org/document/5601739); [Srivastava lecture PDF](https://www.asc.ohio-state.edu/kurtek.1/Lecture3_Srivastava.pdf); tutorial [PMC6612445](https://pmc.ncbi.nlm.nih.gov/articles/PMC6612445).

**F20. Shape space is a quotient of the unit sphere.** Scale is removed by restricting to unit length ($\|q\|=1$), rotation by $SO(2)$, and time warping by the group $\Gamma$ of orientation-preserving diffeomorphisms. Geodesics on this quotient give optimal matching and distance.
— Srivastava et al. (2011), *IEEE TPAMI*, [IEEE](http://ieeexplore.ieee.org/document/5601739); ["Aggregated pairwise classification of elastic planar shapes", *Annals of Applied Statistics* (2021)](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-15/issue-2/Aggregated-pairwise-classification-of-elastic-planar-shapes/10.1214/21-AOAS1452.pdf).

**F21. Fisher–Rao provides a proper phase–amplitude separation.** Elastic registration decomposes a function into an amplitude component (post-registration residual) and a phase component (the warping); these are proper metrics invariant to shape-preserving transformations.
— ["Dimensionality Reduction using Elastic Measures", arXiv:2209.04933](https://arxiv.org/html/2209.04933v3).

**F22. Landmark-constrained elastic analysis handles sparse or anatomically fixed points.** Strait et al. (2017) extend SRVF to hard landmark constraints; the review also notes model-based landmark *selection* (likelihood + prior, reversible-jump MCMC).
— ["Analysis of shape data: From landmarks to elastic curves" (2017), PMC8357314](https://pmc.ncbi.nlm.nih.gov/articles/PMC8357314).

### Inferences

- **I7. For 6–25 dots, the dots *are* landmarks.** The principled way to compare two segments of different length is: normalize both to unit length, treat dot indices as landmarks, optimize over $\Gamma$ (or restrict to a low-dimensional warping group), and use the amplitude distance for "shape of the family" while treating phase distance as a nuisance or as a separate descriptor. This directly answers the different-length comparison question.

### Gaps

- No source applies elastic shape analysis to 6–25-point sparse curves with noise; the theory is continuous-curve, discrete implementations are yours to validate.

---

## Q4. Wavelet scattering, shapelets, SAX, signatures, TDA on short noisy series

### Findings

**F23. Scattering builds translation invariance and deformation stability into a fixed cascade.** Wavelet convolutions + complex modulus + local averaging; the representation is invariant to translations up to the chosen invariance scale and continuous to small deformations. Filters are fixed a priori, which is why it works with limited training data.
— [MATLAB, "Wavelet Scattering"](https://www.mathworks.com/help/wavelet/ug/wavelet-scattering.html); Larrubia, Morettin & Chiann (2025), arXiv:2506.12039, [link](https://arxiv.org/html/2506.12039v1).

**F24. Scattering is empirically strong on physiological signals, but on long ones.** ECG beat classification with scattering + KNN reached 99.3% accuracy under tenfold cross-validation (signals of hundreds of samples, not 6–25).
— Liu et al. (2020), *Computational and Mathematical Methods in Medicine*, [Wiley](https://onlinelibrary.wiley.com/doi/10.1155/2020/3215681).

**F25. Shapelets are interpretable discriminative subsequences, but expensive and weak in a tree.** Exhaustive enumeration is $O(n^2m^4)$; the decision-tree embedding was not especially accurate; the shapelet *transform* (distance features fed to a standard classifier) improved accuracy while keeping interpretability.
— Ye & Keogh (2011), *Data Mining and Knowledge Discovery* 22:149–182, [Springer](https://link.springer.com/article/10.1007/s10618-010-0179-5); Bagnall et al. (2017), "The great time series classification bake off", *DMKD*, [Springer](https://link.springer.com/article/10.1007/s10618-016-0483-9); Hills et al. (2014), "Classification of time series by shapelet transformation", *DMKD*, [Springer](https://link.springer.com/article/10.1007/s10618-013-0322-1).

**F26. SAX = PAA + equiprobable Gaussian breakpoints with a lower-bounding symbolic distance.** It requires z-normalization, reduces a series to a short word, and is competitive with DWT/DFT representations while being indexable as strings.
— Lin et al. (2007), "Experiencing SAX", *DMKD* 15:107–144, cited in [pyts SAX source](https://pyts.readthedocs.io/en/stable/_modules/pyts/approximation/sax.html); [Keogh's SAX page](http://www.cs.ucr.edu/~eamonn/SAX.htm).

**F27. 1d-SAX keeps a slope per segment.** Each PAA segment is represented by an affine function (mean + slope), which matters when within-segment shape is the signal.
— [tslearn, "PAA and SAX features"](https://tslearn.readthedocs.io/en/stable/auto_examples/misc/plot_sax.html).

**F28. Signatures are a universal, reparameterization-invariant feature map of fixed dimension.** For a $d$-channel path truncated at depth $K$ the signature has $\sum_{m\le K}d^m$ components — independent of the number of samples $N$; the tail decays factorially ($|S^I|=O(1/n!)$), so few levels suffice; for a piecewise-linear path the signature is the tensor exponential of the increments, $\exp_\otimes(x_{j+1}-x_j)$, and concatenation is Chen's identity.
— ["Signature methods in machine learning", *EMS Press* (2025)](https://ems.press/journals/emss/articles/14298608); Morley & Lyons (2024), *SciPy Proceedings*, [RoughPy PDF](https://ora.ox.ac.uk/objects/uuid:10ed5f47-e36b-448c-b710-d98699d072dc/files/s37720f91z); ["Rough Transformers", *NeurIPS 2024*](https://proceedings.neurips.cc/paper_files/paper/2024/file/bfe167fee3be2d862a56af82dee77720-Paper-Conference.pdf).

**F29. The lead–lag transform recovers what a 1-D signature loses.** Embedding a univariate series into a 2-D lead–lag path recovers realized quadratic variation as the Lévy area.
— Choi et al. (2026), *Journal of Forecasting*, [Wiley](https://onlinelibrary.wiley.com/doi/full/10.1002/for.70176).

**F30. Persistent homology is stable to noise, and in 1-D its $H_0$ part is essentially the merge tree of extrema.** Stability theorems justify PH on noisy data; time-series applications use delay embeddings or recurrence plots, then vectorize persistence diagrams.
— ["Persistent Homology for Time Series: a Selective Review", *TMLR* (2026)](http://www.laurentoudre.fr/publis/TMLR2026.pdf); Heo & Jung (2024), *AIMS Mathematics* 9(10):27028–27057, [link](http://www.aimspress.com/article/doi/10.3934/math.20241315?viewType=HTML); Ichinomiya (2025), *Scientific Reports* 15:20508, [Nature](https://www.nature.com/articles/s41598-025-06551-3).

### Inferences

- **I8. The published evidence does not transfer to 6–25 dots.** Scattering needs a length comparable to its invariance scale (F23) and the reported wins are on hundreds-to-thousands of samples (F24); shapelet enumeration is trivial at $m\le25$ but the discriminative subsequence may be the entire segment (F25); SAX with $w\ll25$ symbols destroys within-segment shape (F26–F27); signature dimension is independent of $N$ (F28), which is exactly the property wanted here. For 1-D short curves the most appropriate of these is the low-depth signature (with lead–lag only if oscillation matters) + scale-space features, not scattering or shapelets. This is a gap in the literature, not a proven ranking.

### Gaps

- No benchmark exists (that I found) for time-series representation methods on series of length 6–25 drawn from parametric curve families; all evidence is indirect.

---

## Q5. Landmark detection (inflection, peak, half-max) from spline reconstructions

### Findings

**F31. Cubic spline interpolation is not monotone and can invent extrema between dots.** A cubic spline through strictly monotone data can dip below the minimum and above the maximum of the data. The maximum number of extrema of an interpolating cubic spline through $n+1$ points is $n-1$, and this bound is tight.
— Heckbert (1999), "Non-overshooting Hermite cubic splines for keyframe interpolation", [ResearchGate](https://www.researchgate.net/publication/2511970_Non-Overshooting_Hermite_Cubic_Splines_For_Keyframe_Interpolation); Hanniel (2018), MathOverflow answer, [link](https://mathoverflow.net/questions/283489/cubic-interpolating-spline-number-of-extremum-points); Orcina, "Interpolation methods", [link](https://www.orcina.com/webhelp/OrcaFlex/Content/html/Interpolationmethods.htm).

**F32. Monotone (PCHIP) interpolation guarantees extrema only at knots.** Fritsch–Carlson slope conditions preserve monotonicity piecewise; Heckbert proves that constraining each knot slope between 0 and three times the neighbouring secant slope forces all extrema to occur at knots.
— Fritsch & Carlson (1980), "Monotone piecewise cubic interpolation", *SIAM J. Numer. Anal.*, [DOI](https://doi.org/10.1137/0717021); Heckbert (1999), [ResearchGate](https://www.researchgate.net/publication/2511970_Non-Overshooting_Hermite_Cubic_Splines_For_Keyframe_Interpolation).

**F33. The overshoot is quantitatively bounded near jumps.** For a cubic spline at a step discontinuity the overshoot is bounded by $0.1068a<\|g-f\|_\infty<0.1089a$ for jump amplitude $a$ — i.e. ~11% of the jump, on the wrong side.
— Amat et al. (2021), "On a class of splines free of Gibbs phenomenon", *ESAIM: M2AN*, [PDF](https://www.esaim-m2an.org/articles/m2an/pdf/2021/01/m2an190072.pdf).

**F34. Gaussian scale-space is the principled multi-scale alternative, and it provably creates no new extrema as scale increases.** Linearity + shift invariance + a causality axiom (structures at coarse scale must be simplifications of fine-scale structures) single out the Gaussian kernel and its derivatives in the continuous case.
— Lindeberg (1994), *Scale-Space Theory in Computer Vision*, Springer, [book](https://link.springer.com/book/10.1007/978-1-4757-6465-9); Lindeberg (1997), "Scale-space: A framework for handling image structures at multiple scales", [CERN PDF](https://cds.cern.ch/record/400314/files/p27.pdf).

**F35. Scale selection fixes the "which scale is the feature" problem.** With $\gamma$-normalized derivatives, a feature's scale is where the normalized response is locally maximal in scale; for a 1-D blob of width $w$ and Gaussian model, the normalized second-derivative response peaks at $\sigma=w/2$, at the blob centre.
— Lindeberg (1997), [CERN PDF](https://cds.cern.ch/record/400314/files/p27.pdf); Langer (2009), COMP 558 lecture notes, [McGill PDF](https://cim.mcgill.ca/~langer/558/2009/lecture11.pdf).

### Inferences

- **I9. Extrema that fall between dots should not be read off an interpolating spline.** Use either (a) shape-preserving interpolation, where by construction extrema coincide with knots (F32), or (b) Gaussian scale-space of the dot cloud, where scale-space causality guarantees monotone simplification and the scale of a feature is chosen by normalized-response maxima (F34–F35). The scale-space route additionally gives a principled definition of "peak width" and "half-max" (level set at half of the scale-space extremum).

### Gaps

- No source on half-max landmark detection specifically from sparse noisy samples; only the general scale-space and monotone-spline results.

---

## Q6. Principled separation of exponential from Michaelis–Menten (and Hill, logistic)

### Findings

**F36. Michaelis–Menten is structurally identifiable, but its parameters are practically unidentifiable in the low-range regime where it is indistinguishable from exponential.** $K_m$ has little effect on the dynamics when it is low; profile likelihoods bound it only from below; a two-parameter MM fit to mass-action data is over-parametrized even though the fit is perfect.
— Subramanian et al. (2025), arXiv:2502.04867, [link](https://arxiv.org/html/2502.04867v2); Heinrich et al. (2025), *Current Opinion in Systems Biology* 42:100556, [PDF](https://jeti.uni-freiburg.de/papers/1-s2.0-S2452310025000162-main.pdf); ["Beyond the Michaelis-Menten equation", *Scientific Reports* (2017)](https://www.nature.com/articles/s41598-017-17072-z).

**F37. A priori identifiability can be fine while the practical problem is experimental design.** In TMDD models the MM approximation was shown fully identifiable a priori; the convergence difficulties are attributed to experimental design and sampling, not to the mathematics.
— Eudy, Riggs & Gastonguay (2015), *AAPS Journal*, [PMC4540726](https://pmc.ncbi.nlm.nih.gov/articles/PMC4540726).

**F38. Model selection between nested decay models is standard, and must penalize parameters.** AIC/Akaike weights and Bayesian posterior probabilities are the routine tools for choosing mono- vs biexponential, stretched exponential, kurtosis, etc.; complex models can win spuriously at low SNR.
— Beeman et al. (2015), *Tomography*, [PMC6024409](https://pmc.ncbi.nlm.nih.gov/articles/PMC6024409); [IVIM AIC abstract, ISMRM 2012](https://cds.ismrm.org/protected/12MProceedings/PDFfiles/2029.pdf); ["Comparison of Monoexponential, Biexponential, Stretched-Exponential, and Kurtosis Models …", PMC6470087](https://pmc.ncbi.nlm.nih.gov/articles/PMC6470087).

**F39. Biexponential estimation has null points where the model is underdetermined.** At inversion times nulling one component, the signal is monoexponential; fitting the full biexponential there is unstable, and BIC identifies the ranges where the mono model is preferred.
— Hampton et al. (2023), APS April Meeting abstract, [link](https://meetings.aps.org/Meeting/APR23/Session/JJ03.3).

### Inferences

- **I10. The exponential/MM distinction is a statement about dynamic range, not shape.** In the $(h,\varepsilon)$ plane ($h=u/V$, $\varepsilon=d\log u/d\log t$) MM/Hill lie on $\varepsilon=n(1-h)$ while exponential lies on $\varepsilon=kt=\ln(hV/A)$. They share the tangent at $h\to0$ (F10). Therefore any classifier that separates them without observing substantial saturation ($h$ approaching 1) is fitting noise. The principled descriptor is the *distance from the exponential locus* together with the estimated saturation level, and the output should include an identifiability/uncertainty flag.
- **I11. For Hill vs MM, the slope of $\varepsilon$ against $h$ is the Hill coefficient $n$.** This is a direct, interpretable descriptor (from I4), and logistic is the same locus with $t$ replaced by $\log t$ (I1).

### Gaps

- No source gives a closed-form discriminant between exponential and MM at fixed noise and sample count; it must be computed from profile likelihood or simulation.

---

## Q7. Is there a descriptor set that separates the families in principle?

### Findings

**F40. Four canonical coordinate charts linearize essentially all monotone families.** $Y$ vs $X$ (linear), $\ln Y$ vs $X$ (exponential), $\ln Y$ vs $\ln X$ (power), $Y$ vs $\ln X$ (logarithm), $1/Y$ vs $1/X$ (inverse/MM), and $\mathrm{logit}$ vs $\ln X$ (Hill/logistic). The standard model tables list exactly these pairs $(Y',X')$: $(\ln Y,X)$, $(\ln Y,\ln X)$, $(Y,\ln X)$, $(1/Y,X)$.
— FAO/CIRAD, *Manual for building tree volume and biomass allometric equations* (2013), [PDF](https://foris.fao.org/static/allometric/Manual_EN_WEB.pdf) (linearization table); [RGR concepts, rseco.org](https://rseco.org/book/export/html/100.html); [UTSA logistic wiki](https://mathresearch.utsa.edu/wiki/index.php?title=Logistic_Growth_Model).

**F41. Phase–amplitude decomposition is the principled way to compare shapes of different lengths.** Fisher–Rao/SRVF gives proper amplitude and phase metrics (F19–F21).
— ["Dimensionality Reduction using Elastic Measures", arXiv:2209.04933](https://arxiv.org/html/2209.04933v3); Srivastava et al. (2011), *IEEE TPAMI*, [IEEE](http://ieeexplore.ieee.org/document/5601739).

**F42. Gaussian derivatives at multiple scales give deterministic, differentiable, cheap features.** The scale-space representation is $L(\cdot;\sigma)=g_\sigma* u$; any feature detector is a combination of normalized derivatives, computable in $O(n\cdot\text{scales})$ for 1-D data.
— Lindeberg (1994), [Springer](https://link.springer.com/book/10.1007/978-1-4757-6465-9); Lindeberg (1997), [CERN PDF](https://cds.cern.ch/record/400314/files/p27.pdf).

### Inferences

- **I12. Proposed descriptor set (all deterministic, differentiable, cheap):**
  1. **Chart residuals** $R_c$ for $c\in\{\text{id},\log,\log\!-\!\log,\log\mathrm{it},\text{reciprocal}\}$: residual of the best affine fit in chart $c$, normalized by the curve's amplitude. This generalizes the single "ruler residual" to the four canonical rulers of F40.
  2. **Chart parameters**: slope and intercept in the winning chart (these are the physically meaningful parameters: rate, exponent, Hill coefficient, half-saturation).
  3. **Phase-portrait coordinates**: sampled or moment-reduced $(h,\varepsilon,\tau/t,\kappa)$ profiles (I4). These are scale-free and family-discriminating: power → constant $\varepsilon$; MM → line slope $-1$; Hill → line slope $-n$; exponential → log curve; logistic → logit curve.
  4. **Scale-space landmark summary**: number of extrema surviving at each scale, the scale at which each is selected, normalized strengths (F35). This replaces spline-derived landmarks and has a causality guarantee (F34).
  5. **SRVF amplitude distance** to each family's canonical representative after optimal reparameterization (F41), with phase distance kept separately as a warping nuisance descriptor.
  6. **Low-depth signature** of the time-augmented path (depth 2–3; 7–15 numbers in $d=2$) as a universal, reparameterization-invariant residual that captures order and area (F28–F29).
  All six are cheap and deterministic; nothing is family-specific except the templates in (5), which are the family definitions themselves.
- **I13. Complexity budget.** With 6–25 dots the information content is at most $\sim2\times$ (number of dots) numbers. A descriptor vector of ~12–20 interpretable numbers is defensible; the current 12 channels + 14 context scalars = 26 already sits at the edge. Prefer low-dimensional sufficient statistics over raw channel banks.
- **I14. The classification should output a parameter, not only a label.** Every family in I1 is a one-parameter curve in the phase portrait; the natural output is (equivalence class, chart, parameter, saturation level, uncertainty), with a likelihood-ratio or profile-likelihood gate for the nested pairs (exponential ⊂ MM ⊂ Hill ≡ logistic; mono ⊂ bi-exponential).

### Gaps

- No published descriptor set of this exact form; I12 is a synthesis. It needs empirical validation on the project's synthetic generator.

---

## What this changes for the project

Ranked by expected value:

1. **Replace per-family heuristics with chart residuals + the phase portrait.** The current "ruler residual" is one of five canonical rulers (F40). Compute residuals in all charts and the $(h,\varepsilon,\tau/t,\kappa)$ profiles (I4, I12). This makes "exponential = constant halving time" and "sqrt = 4× time for 2× height" special cases of one statement ($\varepsilon$ constant for power; $r$ constant for exponential) rather than separate heuristics. Test: on synthetic family data, does the chart-residual vector alone separate the families, and does the winning chart recover the true generator?
2. **Make exponential-vs-MM-vs-Hill an identifiability question, not a shape question.** They share a tangent at low amplitude (F10, I10). Add a saturation/dynamic-range descriptor and a profile-likelihood or bootstrap uncertainty output; reject the MM/Hill labels when the observed range does not reach a substantial fraction of the asymptote. Test: classification accuracy as a function of true $h_{\max}$ and SNR, against a null of exponential.
3. **Replace interpolating-spline landmarks with scale-space landmarks (or PCHIP if display only).** Cubic splines invent extrema between dots (F31, F33) and the max count is $n-1$ (F31); scale-space causality forbids new extrema with scale and selects feature scale automatically (F34–F35); monotone splines put extrema at knots (F32). Test: on noisy dots from curves with known extrema, count false landmarks per method.
4. **Use SRVF phase–amplitude decomposition as the length-normalization layer.** Compare segments of different lengths only after unit-length normalization and optimal reparameterization; keep phase distance as a separate nuisance channel (F19–F22, I7). Test: family classification accuracy with vs without elastic registration when segments are randomly time-warped.
5. **Regularize the biexponential family at the monoexponential boundary.** Reparameterize from (amplitude, $k_1$, $k_2$) to (mean rate, rate gap, fraction) or to moments of the log-rate distribution, and add an explicit monoexponential nested test with AIC/Bayes penalties (F11, F38–F39). Test: parameter bias and variance as $k_2\to k_1$ and as SNR decreases.
6. **Damped wave: use analytic-signal descriptors; add signature depth 2–3 only if it earns its place.** For $A e^{-\lambda t}\cos(\omega t+\phi)$ the log-envelope is affine in $t$ and the phase is affine in $t$ (I3); the natural channels are instantaneous log-amplitude, instantaneous frequency, and their slopes. Depth-2 signatures of the time-augmented path add area/curvature information cheaply (F28–F29); test whether they improve over the phase portrait before adding them.

---

## Questions the owner should ask

1. **What is the noise model, and in which space is it additive?** Every log-space invariance argument (F1–F4, I4) is natural under multiplicative noise. With additive Gaussian noise, $\log y$ is biased at low SNR, and the bias differs by family. Which noise model generated the 64 samples?
2. **Should the classifier be invariant to time warping?** If yes, only SRVF/Fisher–Rao or signatures are principled (F12–F13); if no, the family definition must specify the time coordinate, and the "Hill" vs "logistic" labels are not distinct (I1).
3. **Are the 10 families meant as generative models or as equivalence classes?** Given I1, several labels overlap or nest (sqrt/linear/log; MM/Hill/logistic; exponential/MM limit; mono/biexponential). Is the target a label, a parameter, or a posterior over nested models?
4. **What dynamic range does the real data cover?** If $h_{\max}$ is small, exponential and MM are not distinguishable in principle (F10, I10), and any claimed separation is prior-driven. Do we know $h_{\max}$ per sample?
5. **How exactly are 64 samples made from 6–25 dots?** The interpolation scheme determines which extrema exist (F31–F33); if a cubic spline is used, some landmarks are artifacts of the interpolant, not the data.
6. **Do the 14 context scalars encode information that identifies the family directly** (e.g., asymptote or duration), and would that constitute label leakage if the family is supposed to be inferred from shape alone?
7. **What is the evaluation metric for "family similarity"?** Pointwise, phase-invariant, or parameter-wise? The answer selects the descriptor set from I12 and the appropriate null model.
