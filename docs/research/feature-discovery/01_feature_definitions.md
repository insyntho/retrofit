# Feature discovery in curve models: what a "feature" is, formally, in 1-D data

Scope: 1-D curves `y(t)` observed at sparse, irregular times `t_i`, `n` between 6 and 25, noise up to ~4.5% of amplitude, sometimes replicates. A "feature" below always means an object returned by an algorithm: a point, an interval ("time box"), or an overlapping set of intervals, with a shape or mechanism label.

**Short answer.** Across fields the anatomy of a feature definition is always the same: an object (point / interval / connected component), a model class that explains the object, and a null calibration that says the object is not explainable by noise or by continuation. Fields differ in the model class and in the null, not in this logical structure. The owner's complaint ("each type basically has a heuristic") is therefore not solved by finding one true per-type definition; it is solved by making the model dictionary explicit, fitting all its members with one likelihood, and calibrating one max-statistic over the whole dictionary. The most precise existing definitions are topological (persistence), scale-space (stability across scale), scan-statistical (maximum likelihood ratio with FWER control), and change-point model selection (penalized segmentation). Section 10 turns these into a candidate labeling rule.

Convention: `M_0` is the continuation/null class (constant, line, or noise only), `M_1..M_K` the mechanistic families (sigmoid, exponential, biexponential, Michaelis-Menten, logistic, Hill, sqrt, log, pulse, damped wave), `I` an interval, `k` a family index, `θ` its parameters.

---

## 1. Changepoint analysis, segmented regression and functional change points

### Takeaway
Changepoint analysis has the most precise definition of a "segment": a maximal block on which one parameter value applies, accepted when the fit gain exceeds a penalty. It defines parameter change, not mechanism change; mechanism change has to be added as a change of model class.

### Findings

1.1 **Formal object.** The changepoint model partitions the index set by `0 = τ_0 < τ_1 < … < τ_K < τ_{K+1} = n`, and on block `k` the observations follow `F(θ_k)`. A segment is a block `(τ_{k-1}, τ_k]` with one parameter value; the segmentation is the partition. The "feature" is the pair (block, parameter), and the boundary is where `θ` changes. [Truong, Oudre & Vayatis 2020, Signal Processing](https://doi.org/10.1016/j.sigpro.2019.107299)

1.2 **Estimation is a well-defined global optimization, not a heuristic.** The standard estimator is `argmin Σ_k C(y_{τ_{k-1}+1:τ_k}) + βK`, with `C` the segment cost (negative log-likelihood for a parametric model). PELT computes the exact minimizer in expected linear time under a pruning condition, so "the best segmentation" is a mathematical object once `(C, β)` are fixed. [Killick, Fearnhead & Eckley 2012, JASA](https://doi.org/10.1080/01621459.2012.737745)

1.3 **The penalty is the definition of "real".** `β` decides what counts as a change: BIC adds `p·log n` per segment, the modified BIC for genome segmentation adds an extra `log n`-type term per change, and the slope heuristic estimates `β` from the empirical slope of the fitted cost as a function of `K`. The number of changes is therefore a property of (data, penalty), not of the data alone. [Lebarbier 2005, Signal Processing](https://doi.org/10.1016/j.sigpro.2004.11.012); [Zhang & Siegmund 2007, Biometrics](https://doi.org/10.1111/j.1541-0420.2006.00662.x)

1.4 **Greedy versus optimal versus narrowest.** Binary segmentation is greedy and consistent only under strong conditions. Wild binary segmentation (WBS) draws random intervals and takes the maximum CUSUM over them, restoring consistency for multiple changes without requiring the largest change to dominate. [Fryzlewicz 2014, Annals of Statistics](https://doi.org/10.1214/14-AOS1245)

1.5 **"Change-point-like features" are already an explicit category.** Narrowest-over-threshold (NOT) selects the shortest interval exceeding a threshold of a multiscale statistic. It deliberately does not assume a pure shift in mean, so it targets local excursions, spikes and other transient features, and its threshold can be set from the null to control FWER. This is the closest changepoint analogue to "a feature with a time box". [Baranowski, Chen & Fryzlewicz 2019, JRSS-B](https://doi.org/10.1111/rssb.12322)

1.6 **Multiscale confidence bands give a finite-sample definition of a segment.** SMUCE builds a simultaneous band for the mean from `T_n = max_I` studentized likelihood ratio over intervals, takes its null quantile, then chooses the segmentation with the fewest change points whose segment means stay inside the band. A segment is thus a maximal interval consistent with a constant at level `1-α`, with finite-sample control under sub-Gaussian noise. This is structurally the same object as the project's Monte-Carlo envelope. [Frick, Munk & Sieling 2014, JRSS-B](https://doi.org/10.1111/rssb.12047)

1.7 **Structural-change econometrics separates parameter change from specification change.** Sup-F tests with an unknown break date ([Andrews 1993, Econometrica](https://doi.org/10.2307/2951764)) and Bai-Perron multiple-break estimators with information criteria and sequential tests ([Bai & Perron 1998, Econometrica](https://doi.org/10.2307/2998540)) are the standard machinery. The field is explicit that a coefficient change within a model is a different claim from a change in the model form (misspecification), which is the econometric version of "regime change versus mechanism change".

1.8 **Segmented regression: a hinge is a derivative change.** The broken-stick model `g(t) = β_0 + β_1 t + Σ_k δ_k (t-ψ_k)_+` is continuous but has a jump in its first derivative at each `ψ_k`. The breakpoint is a nuisance parameter present only under the alternative, so testing uses a supremum over `ψ` (Davies-type test), and selection of the number of breakpoints uses BIC/AIC. [Muggeo 2003, Statistics in Medicine](https://doi.org/10.1002/sim.1545); [Davies 1987, Biometrika](https://doi.org/10.1093/biomet/74.1.33)

1.9 **What "smooth continuation" means, formally.** If the mean is smooth and the model class can approximate it, a consistent penalty keeps `K` bounded while estimated jump sizes shrink to zero ([Truong et al. 2020](https://doi.org/10.1016/j.sigpro.2019.107299)). A jump of size `δ` produces a likelihood-ratio signal of order `nδ²`; a kink produces a weaker, window-dependent signal, and shape-constrained/spline estimators have slower rates near kinks ([Mammen & van de Geer 1997](https://doi.org/10.1214/aos/1034276635)), so kinks need more data than jumps to be declared. "Mechanism change" is therefore a statement about model class and effect size relative to noise, not a visual property.

1.10 **Nonparametric change points define a segment by distributional homogeneity.** E-divisive recursively splits at the point maximizing a two-sample energy statistic, with permutation significance; total-variation-penalized M-estimation estimates change locations by a convex penalty; kernel MMD methods compare distribution embeddings. The segment is "an interval where the empirical distribution is the same", with no parametric family. [Matteson & James 2014, JASA](https://doi.org/10.1080/01621459.2013.849605); [Harchaoui & Lévy-Leduc 2010, JASA](https://doi.org/10.1198/jasa.2010.tm09181)

1.11 **Bayesian online changepoint detection (BOCPD).** The posterior is maintained over the run length `r` (time since the last change); the predictive distribution under the current run and a hazard function `H(r)` give the recursion. The hazard is the prior on segment duration (constant hazard = geometric durations). A feature is a run with high posterior mass, and duration priors are explicit. [Adams & MacKay 2007, arXiv](https://doi.org/10.48550/arXiv.0710.3742)

1.12 **HMM and HSMM define segments as hidden states.** HMM segments have geometric durations; hidden semi-Markov models replace this with an explicit duration distribution; sticky HDP-HMMs learn the number of states nonparametrically. Validation is marginal likelihood / BIC or posterior predictive checks. [Rabiner 1989, Proc. IEEE](https://doi.org/10.1109/5.18626); [Yu 2010, Artificial Intelligence](https://doi.org/10.1016/j.artint.2009.11.011); [Fox et al. 2011, Annals of Applied Statistics](https://doi.org/10.1214/10-AOAS395)

1.13 **Post-selection inference turns a segment into a validated claim.** Because change locations are selected from the data, naive confidence intervals and p-values are invalid. Exact post-selection tests now give a p-value for each detected change, conditional on the selection event, testing no-change at that location. [Jewell, Fearnhead & Witten 2022, JRSS-B](https://doi.org/10.1111/rssb.12501)

1.14 **Functional change points are across observations, not within one curve.** The functional CUSUM in Berkes et al. tests whether the mean function changes from one curve to the next in a sample `X_1(t),…,X_N(t)`; the "time" of the change is the observation index, and the segment is a block of curves. It is the right tool for a sample of curves, not for features inside a single curve. [Berkes, Gabrys, Horváth & Kokoszka 2009, JRSS-B](https://doi.org/10.1111/j.1467-9868.2009.00713.x)

1.15 **Small-n model selection: AICc is for labeling, not for discovery.** `AICc = AIC + 2k(k+1)/(n-k-1)` corrects AIC's small-sample bias; it is derived for Gaussian linear models and requires `k` to be the *effective* parameter count. AIC is not consistent for choosing the number of changes, so BIC/mBIC or the slope heuristic should decide whether a box exists, while AICc is appropriate for comparing families inside a fixed box. Parameters on the boundary (rate → 0, amplitude → 0) have smaller effective `k` than the nominal count. [Sugiura 1978, Comm. Stat. A](https://doi.org/10.1080/03610927808827599); [Hurvich & Tsai 1989, Biometrika](https://doi.org/10.1093/biomet/76.2.297); [Zhang & Siegmund 2007, Biometrics](https://doi.org/10.1111/j.1541-0420.2006.00662.x)

### Inferences
- A "segment" and a "feature" coincide only when the mechanism is piecewise-constant in time. For transient features (pulse, damped wave) the right object is an *interval with its own model*, not a change in a globally constant parameter; NOT, scan statistics and persistence handle this better than pure changepoint models.
- The "mechanism change versus smooth continuation" question is decidable only relative to a model class: same family with different `θ` = regime change; different family = mechanism change; one `θ` fitting both sides = continuation.
- `β` should be reported as part of the result. A feature set without the penalty is not reproducible.

### Gaps
- No source establishes a canonical penalty for *nonlinear family* changes; BIC/mBIC theory is worked out mainly for mean-shift and linear-regression changes.
- The functional changepoint literature is about samples of curves; within-curve feature changepoints are much less developed.

---

## 2. Segmented/piecewise regression and shape-constrained models

### Takeaway
Shape-constrained classes provide a type-agnostic vocabulary (monotone, convex, unimodal) whose active constraints define features without naming a parametric family; their weakness is boundary parameters and nonstandard null distributions.

### Findings

2.1 **Total-variation and fused-lasso segmentation.** An `ℓ1` penalty on differences gives piecewise-constant or piecewise-linear fits whose knots are the features; the regularization path over `λ` is a nested hierarchy of features, and `λ` plays the role of the change penalty. [Rudin, Osher & Fatemi 1992, Physica D](https://doi.org/10.1016/0167-2789(92)90242-F); [Tibshirani et al. 2005, JRSS-B](https://doi.org/10.1111/j.1467-9868.2005.00490.x)

2.2 **The taut-string / LSW definition.** "Local extremes, runs, strings and multiresolution" defines features as local extrema that survive a multiresolution analysis; the string construction is equivalent to total-variation denoising, and surviving extrema are those whose amplitude exceeds a scale-dependent threshold. This is an early "feature = extremum stable across scales" definition, and it is conceptually close to the ruler strip pushed in from both ends. [Davies & Kovac 2001, Annals of Statistics](https://doi.org/10.1214/aos/996986501)

2.3 **Polyline simplification.** Douglas-Peucker keeps the vertices whose removal would change the polyline by more than a tolerance `ε`; a feature is a vertex that is *not* removable at tolerance `ε`. It is purely geometric, has a parameter in data units, and assumes nothing about mechanism. [Douglas & Peucker 1973, Cartographica](https://doi.org/10.3138/FM57-6770-U75U-7727)

2.4 **Shape classes are (mostly) convex cones.** Monotone and convex regression classes are convex cones, so the least-squares estimator is a projection and the active constraints define the fitted shape; unimodality is a union of cones, not a cone, which is why it needs separate treatment. Feature boundaries coincide with points where the active constraint changes (e.g., convex → concave at an inflection). *(Inference from convex analysis; the multiresolution version is in [Davies & Kovac 2001](https://doi.org/10.1214/aos/996986501).)*

2.5 **Boundary effects are the small-n hazard.** Shape-constrained and spline estimators have slower rates near jumps and kinks, and likelihood-ratio tests under inequality constraints have mixture null distributions (chi-bar-square type), not chi-square. Consequence: nominal AICc penalties are optimistic for families whose parameters sit on a boundary. [Mammen & van de Geer 1997, Annals of Statistics](https://doi.org/10.1214/aos/1034276635)

### Inferences
- A shape-constraint sequence (increasing convex, then increasing concave, then decreasing) is a *type-agnostic descriptor* of a rise-and-saturate feature; the family label is then a refinement, not the definition.
- Because the null distribution is nonstandard at boundaries, calibration by parametric bootstrap (the project's MC envelope) is more trustworthy than any chi-square/AICc shortcut.

### Gaps
- No source gives a uniform AICc theory for shape-constrained families with unknown break locations at small `n`.

---

## 3. Functional data analysis (FDA)

### Takeaway
FDA defines features either as landmarks (local, warp-equivariant) or as coefficients (global, basis-dependent), and it supplies the only fully worked-out invariance theory for curves: the warping group and the Fisher-Rao metric.

### Findings

3.1 **Representation.** A functional datum is expanded as `y(t) = Σ_j c_j φ_j(t)` with a roughness penalty on the coefficients; features are then either global coefficients (e.g., scores) or local landmarks (peaks, troughs, zero crossings of derivatives). The two readings answer different questions. [Ramsay & Silverman 1997, Springer](https://doi.org/10.1007/978-1-4757-7107-7)

3.2 **Registration and the warping group.** Observed curves often differ by a monotone time warping `h` (phase variation) as well as by amplitude. Warping functions are a group under composition, and registration estimates `h` to align landmarks. A feature that is stable across curves must therefore be invariant under `h` (live in the quotient) or equivariant with it (a landmark moves with time). [Ramsay & Li 1998, JRSS-B](https://doi.org/10.1111/1467-9868.00129); [Kneip & Gasser 1992, Annals of Statistics](https://doi.org/10.1214/aos/1176348769)

3.3 **Elastic FDA.** The Fisher-Rao metric on curves is invariant under reparameterization; with the square-root velocity representation `q = sign(f')√|f'|` it becomes the ordinary L² metric, and the warping group acts by isometries. This yields a principled amplitude/phase decomposition: phase = warping, amplitude = warped curve. [Srivastava, Wu, Kurtek, Klassen & Marron 2011, arXiv](https://doi.org/10.48550/arXiv.1103.3817); [Kurtek, Srivastava & Klassen 2012, JASA](https://doi.org/10.1080/01621459.2012.699770); [Marron, Ramsay, Sangalli & Srivastava 2015, Statistical Science](https://doi.org/10.1214/15-STS524)

3.4 **Sparse, irregular designs.** With sparse and irregular observation times, mean and covariance are estimated by pooling across curves (local smoothers, PACE), and individual curves are represented by conditional scores. Parametric likelihoods handle irregular `t_i` directly, which is a decisive advantage over grid-based motif methods in this project's regime. [Yao, Müller & Wang 2005, JASA](https://doi.org/10.1198/016214504000001745)

3.5 **Interval-wise testing (IWT).** IWT performs a basis-wise test, then aggregates over every interval the tests of components supported in it, producing an adjusted p-value for *every* interval of the domain. The significant intervals are exactly a set of time boxes with FWER control over all intervals, and the procedure is family-agnostic (any basis). This is the most directly reusable "box with a p-value" definition found. [Pini & Vantini 2017, Journal of Nonparametric Statistics](https://doi.org/10.1080/10485252.2017.1306627)

3.6 **FPCA components are global, not local features.** Principal eigenfunctions are determined up to rotation and are typically global; interpreting them as features requires rotation (varimax), local FPCA, or registration. *(Inference from the basis representation in [Ramsay & Silverman 1997](https://doi.org/10.1007/978-1-4757-7107-7).)*

### Inferences
- In this project the relevant FDA operation is within one curve: derivative-based landmarks, warping-normalized boxes, and interval-wise tests. The between-curve changepoint machinery (1.14) is not the right axis.
- If replicates are warped versions of each other, align them first; otherwise replicate variance is inflated by phase variation and the noise model will be wrong.

### Gaps
- No source addresses IWT with `n` as small as 6-25 dots at irregular times; its basis choice and power at that `n` are unstudied.

---

## 4. Motif, discord, shapelet and semantic segmentation

### Takeaway
The time-series data-mining community defines a feature by repetition or discriminability, not by a generative model; validation is empirical. It is the least statistically principled definition and the most useful for "what recurs".

### Findings

4.1 **Matrix-profile definitions.** For window length `m`, `MP[i] = min_{j: |i-j| > exclusion} d(z_i, z_j)`, where `z_i` is the z-normalized window at `i` and `d` is Euclidean distance. Motifs are pairs (or all pairs) at local minima of `MP`; discords are windows at the global maximum; shapelets are windows that maximize class separation in a labeled setting. [Yeh et al. 2016, ICDM](https://doi.org/10.1109/ICDM.2016.0179); [Ye & Keogh 2009, KDD](https://doi.org/10.1145/1557019.1557122); [Lines et al. 2012, KDD](https://doi.org/10.1145/2339530.2339579)

4.2 **Motif = repetition, not mechanism.** The matrix-profile definition has no generative model: it answers "what recurs", not "what produced it". Its parameters are window length and exclusion zone, and the window length strongly determines the result. [Torkamani & Lohweg 2017, WIREs DMKD](https://doi.org/10.1002/widm.1199)

4.3 **Symbolic motifs.** SAX discretizes z-normalized windows into equiprobable symbols after piecewise aggregate approximation; motifs are frequent symbolic patterns. Its justification is a symbolic distance that lower-bounds the Euclidean distance, not a mechanism test. [Lin, Keogh, Lonardi & Chiu 2007, DMKD](https://doi.org/10.1007/s10618-007-0064-z)

4.4 **Semantic segmentation.** FLUSS locates regime boundaries from matrix-profile "arcs"; ClaSP trains a classifier to separate adjacent windows and uses its accuracy as a boundary score. Both are empirically validated on benchmarks, without a distributional null. [Gharghabi et al. 2017, ICDM](https://doi.org/10.1109/ICDM.2017.21); [Ermshaus, Schäfer & Leser 2023, DMKD](https://doi.org/10.1007/s10618-023-00923-x)

4.5 **Variable-length motifs.** VALMOD searches over motif lengths and reports the best length by a quality criterion, handling the fact that the correct window length is unknown. [Linardi, Zhu & Palpanas 2018, SIGMOD](https://doi.org/10.1145/3183713.3183744)

4.6 **Survey.** Recent surveys organize time-series segmentation into change-point, motif-based and deep-learning methods. The taxonomy is the survey's; the observation that deep methods are the least interpretable and motif methods the least statistically validated is an inference from the definitions above. [Wang et al. 2024, Computers, Materials & Continua](https://doi.org/10.32604/cmc.2024.054061)

### Inferences
- Motif definitions answer a different question from this project's. They are useful for "replicates share a shape" and for "the curve contains a repeated oscillatory unit", not for "this interval is a sigmoid".
- Z-normalization is itself an invariance choice (shift and scale). It removes exactly the amplitude information that distinguishes a decay from a rise, so it must be disabled for mechanistic labeling.

### Gaps
- No reliable source was found that assigns calibrated p-values to matrix-profile motifs; the field validates on benchmark archives.

---

## 5. Information-theoretic and Bayesian segmentation

### Takeaway
MDL/BIC and HMM give a generative definition with explicit priors on boundaries and durations; the novelty approach defines an episode by a change in self-similarity rather than in level.

### Findings

5.1 **MDL.** Choose the model minimizing `L(data|model) + L(model)`, where the model code includes boundaries and per-segment parameters. For segmentation this is a two-part code with an explicit price for each boundary, so a boundary is justified exactly when it shortens the total description. This is the cleanest formal statement of "a feature is a compressible regularity". [Rissanen 1978, Automatica](https://doi.org/10.1016/0005-1098(78)90005-5); [Grünwald 2007, MIT Press](https://doi.org/10.7551/mitpress/4643.001.0001)

5.2 **Checkerboard novelty.** Foote's novelty is `ν(i) = Σ_{u,v} K(u,v) S(i+u, i+v)` with `S` the self-similarity matrix and `K` a checkerboard kernel that contrasts within-segment similarity (diagonal blocks) with cross-segment similarity (off-diagonal blocks). A boundary is where the local second-order structure changes, not where the mean changes; this is a kernel change-point statistic on a similarity matrix and can be calibrated by permutation. [Foote 2000, ICME](https://doi.org/10.1109/ICME.2000.869637)

5.3 **Markov switching.** Regimes are latent states with different conditional distributions; the posterior regime probability is the natural membership score, and validation is marginal likelihood/BIC plus posterior predictive checks. [Hamilton 1989, Econometrica](https://doi.org/10.2307/1912559)

### Inferences
- A useful "episode" definition for this project is Foote's: an interval where the curve is more similar to itself than to its neighbors. This captures changes in *shape* (second-order structure) that a mean-shift changepoint would miss, e.g., a transition from monotone to oscillatory.
- MDL gives the natural penalty for a feature that is described by a program (family + parameters) rather than by a mean level.

### Gaps
- MDL segmentation with short `n` and nonlinear families lacks worked-out code lengths; the Gaussian approximation reduces it to BIC.

---

## 6. Scale-space, persistence, scan statistics and cluster inference

### Takeaway
This is where "feature" receives its cleanest mathematical definitions: a persistent critical point/component with a lifetime, or a scan-statistic interval with a calibrated maximum-null. Both are type-agnostic by construction.

### Findings

6.1 **Scale-space.** Embed the signal in `(t, σ)` by Gaussian blurring; features are singularities (critical points) followed across scale; a feature's scale is where a γ-normalized derivative magnitude is extremal. Under linearity, translation invariance, isotropy and causality, the Gaussian family is forced. This defines a feature by differential geometry plus stability, with no per-type heuristic. [Lindeberg 1994, Springer](https://doi.org/10.1007/978-1-4757-6465-9); [Lindeberg 1998, IJCV](https://doi.org/10.1023/A:1008045108935)

6.2 **In 1-D the scale-space is an annihilation hierarchy.** Gaussian smoothing is variation-diminishing, so the number of local extrema never increases with `σ`; extrema disappear in pairs, and the scale at which a pair annihilates measures its stability. The hierarchy is the merge tree of the (super)level sets. *(Inference from [Lindeberg 1998](https://doi.org/10.1023/A:1008045108935) plus the variation-diminishing property.)*

6.3 **Persistent homology.** For a function on an interval, the sublevel-set filtration `{f ≤ a}` yields a 0-dimensional persistence diagram: each pair `(b, d)` records a component born at a local minimum `b` and dying at a saddle `d` where it merges with an older component. The persistence `d-b` is exactly the prominence of the feature. [Edelsbrunner, Letscher & Zomorodian 2002, Discrete & Computational Geometry](https://doi.org/10.1007/s00454-002-2885-x)

6.4 **Stability.** Persistence diagrams are 1-Lipschitz in the bottleneck distance with respect to the sup-norm of the functions: `d_B(Dgm(f), Dgm(g)) ≤ ||f-g||_∞`. A noise level therefore translates directly into a bound on how much the feature set can move. [Cohen-Steiner, Edelsbrunner & Harer 2007, Discrete & Computational Geometry](https://doi.org/10.1007/s00454-006-1276-5)

6.5 **Persistence is invariant to time warping.** Because the pairing depends only on the order of level sets, it is invariant under monotone reparameterization of the time axis (a homeomorphism) and under monotone transformations of the value axis (the pairing is preserved; persistence values transform accordingly). Topological features are therefore the maximally warp-invariant descriptors of a 1-D curve. *(Inference from the filtration definition in [Edelsbrunner et al. 2002](https://doi.org/10.1007/s00454-002-2885-x).)*

6.6 **Persistence landscapes enable inference.** The landscape transform maps diagrams into a sequence of functions in a Banach space, making means, variances and limit theorems available, hence tests for whether a feature is above noise or differs between conditions. [Bubenik 2015, JMLR](https://jmlr.org/papers/v16/bubenik15a.html)

6.7 **Scan statistics define a feature as a max-likelihood interval with a calibrated null.** `Λ = max_I LR(I)` over all intervals `I`; its null distribution is the maximum over the same family, obtained by Monte Carlo or closed form in special cases. The maximizing interval is the ML feature, and the `(1-α)` quantile gives FWER control. Multiscale candidate families achieve near-optimal detection with little loss. [Kulldorff 1997, Communications in Statistics](https://doi.org/10.1080/03610929708831995); [Walther 2010, Annals of Statistics](https://doi.org/10.1214/09-AOS732); [Arias-Castro, Donoho & Huo 2005, IEEE Trans. Inf. Theory](https://doi.org/10.1109/TIT.2005.850056)

6.8 **Cluster mass and TFCE.** In neuroimaging a feature is a connected component of the suprathreshold statistic map; significance is obtained by permuting the maximum cluster mass (sum of statistics over the cluster), giving FWER control. TFCE removes the arbitrary threshold by integrating cluster mass over all thresholds. Parametric cluster-size inference can be badly miscalibrated; permutation is the robust calibration. [Nichols & Holmes 2002, Human Brain Mapping](https://doi.org/10.1002/hbm.1058); [Smith & Nichols 2009, NeuroImage](https://doi.org/10.1016/j.neuroimage.2008.03.061); [Eklund, Nichols & Knutsson 2016, PNAS](https://doi.org/10.1073/pnas.1602413113)

### Inferences
- Persistence and scan statistics are complementary: persistence gives a nested, parameter-free hierarchy of candidate intervals; the scan gives a calibrated significance for any chosen family of intervals. Combining them yields boxes that are both stable and significant.
- In 1-D, a "feature" with a prominence threshold is exactly a persistence pair, so the ruler strip's "push in from both ends" is a primitive merge-tree construction.

### Gaps
- No source gives a finite-sample scan calibration for *parametric family selection* (most scans test a mean shift or a Poisson intensity).
- Persistence for 1-D curves is well understood, but the statistical calibration of persistence at `n = 6-25` irregular points is not worked out in the sources found.

---

## 7. Model-class change, invariance and ODE structure

### Takeaway
There are two non-heuristic routes to "type": (i) a change of model class in a nested comparison, and (ii) invariance/orbit under a transformation group. Both are implementable in this project.

### Findings

7.1 **Parameter change versus specification change.** As in 1.7, econometrics distinguishes a change in coefficients within a model from a change in the model form ([Bai & Perron 1998](https://doi.org/10.2307/2998540); [Andrews 1993](https://doi.org/10.2307/2951764)). Formalizing mechanism change as "the argmin family changes" turns the distinction into a model-comparison outcome rather than a narrative.

7.2 **SINDy: mechanism = support of the coefficient matrix.** Sparse identification of nonlinear dynamics writes `ẋ = Θ(x) Ξ`, with `Θ` a library of candidate terms and `Ξ` sparse. The support of `Ξ` is the mechanism; a regime change is a change in support or in `Ξ`. For a 1-D curve, `x(t)` is observed and derivatives can be estimated, so family identification becomes normal-form identification. [Brunton, Proctor & Kutz 2016, PNAS](https://doi.org/10.1073/pnas.1517384113)

7.3 **Regime shifts in ecology/climate are qualitative dynamical states.** A regime shift is a change in the state or basin of a system, not just a mean shift. Early-warning indicators exploit critical slowing down (rising variance and lag-1 autocorrelation) before a bifurcation; sequential t-tests detect mean regimes in climate series. [Scheffer et al. 2009, Nature](https://doi.org/10.1038/nature08227); [Dakos et al. 2012, PLoS ONE](https://doi.org/10.1371/journal.pone.0041010); [Rodionov 2004, Geophysical Research Letters](https://doi.org/10.1029/2004GL019448)

7.4 **Recurrence plots define regimes by recurrence structure.** `R(i,j) = 1[|x_i - x_j| < ε]`; diagonal structures indicate determinism/periodicity, and changes in recurrence structure indicate regime changes. This is a qualitative, threshold-based definition of regime. [Marwan, Romano, Thiel & Kurths 2007, Physics Reports](https://doi.org/10.1016/j.physrep.2006.11.001)

7.5 **Invariance typology.** A type can be defined as the orbit of a prototype under a transformation group, and a feature as an invariant of that action: in elastic FDA the group is warping ([Srivastava et al. 2011](https://doi.org/10.48550/arXiv.1103.3817)), in scale-space the scale group ([Lindeberg 1998](https://doi.org/10.1023/A:1008045108935)), in motif discovery the time-shift group ([Yeh et al. 2016](https://doi.org/10.1109/ICDM.2016.0179)). The "log-space heuristics" are exactly the coordinate changes that linearize these actions: log for multiplicative decay, logit for logistic, log-log for Hill. *(Inference.)*

7.6 **ODE normal forms of the family dictionary.** Exponential decay is the solution of a first-order linear ODE; biexponential of a second-order linear constant-coefficient ODE; logistic of a first-order quadratic (Riccati) ODE; the damped wave of the damped harmonic oscillator; Michaelis-Menten and Hill of first-order rational ODEs; sqrt and log are algebraic first-order ODEs. Identifying the family is identifying the normal form of the vector field, which is a principled definition of "mechanism type". *(Inference; the library-identification view is [Brunton et al. 2016](https://doi.org/10.1073/pnas.1517384113).)*

### Inferences
- A "mechanism change" can be graded: level shift < slope change < curvature/sign change < family change < ODE-support change. Each grade is a different hypothesis with a different evidence threshold.
- The invariance view explains why the owner's heuristics are in log space: log/logit/log-log are the linearizing coordinates of one-parameter families. The heuristic is the coordinate change; the principled version is to compare likelihoods across coordinate changes, not to fit in one coordinate.

### Gaps
- No source found gives a data-driven test for "the ODE support changed" at `n = 6-25` with noise; SINDy theory assumes longer trajectories and derivative estimates.

---

## 8. Embedded/overlapping features, variable-length episodes and composite curves

### Takeaway
Partition and covering are different modeling assumptions; the data should choose between them. Variable length and superposition are handled by explicit-duration models, persistence pruning, and sparse additive decompositions.

### Findings

8.1 **Partition versus covering.** Changepoint models define a partition (disjoint segments) ([Truong et al. 2020](https://doi.org/10.1016/j.sigpro.2019.107299)); motif, persistence and matching-pursuit models define a covering (overlapping objects) ([Mallat & Zhang 1993](https://doi.org/10.1109/78.258082); [Edelsbrunner et al. 2002](https://doi.org/10.1007/s00454-002-2885-x)). A partition asserts one mechanism at a time; a covering asserts superposition.

8.2 **Matching and basis pursuit.** Matching pursuit greedily selects the atom most correlated with the residual, subtracts it and iterates; atoms have a time support and may overlap. Stopping rules are residual energy, MDL or significance. Basis pursuit replaces the greedy step by `ℓ1` minimization, which recovers sparse superpositions under incoherence conditions. [Mallat & Zhang 1993, IEEE Trans. Signal Processing](https://doi.org/10.1109/78.258082); [Chen, Donoho & Saunders 2001, SIAM Review](https://doi.org/10.1137/S003614450037906X)

8.3 **Explicit versus geometric duration.** HSMMs, scan statistics and persistence treat duration as a parameter to estimate; HMMs impose geometric durations implicitly. For features with a characteristic duration, geometric priors are a poor choice; for scale-free features they are natural. [Yu 2010](https://doi.org/10.1016/j.artint.2009.11.011); [Kulldorff 1997](https://doi.org/10.1080/03610929708831995); [Adams & MacKay 2007](https://doi.org/10.48550/arXiv.0710.3742)

8.4 **Persistence simplification yields a hierarchy of representatives.** Removing pairs below a threshold prunes the merge tree; the associated watershed assigns every time point to a surviving maximum, giving non-overlapping boxes even when the original features are nested. [Edelsbrunner et al. 2002, DCG](https://doi.org/10.1007/s00454-002-2885-x)

8.5 **Composite versus single mechanism is a model-comparison question.** A damped oscillation is one mechanism with several extrema; a decay plus an oscillation is a composite. The distinction is whether the additive two-component model beats the single-family model by AICc/BIC, not the number of extrema. *(Inference from the sparse-superposition formulation in [Mallat & Zhang 1993](https://doi.org/10.1109/78.258082) and [Chen et al. 2001](https://doi.org/10.1137/S003614450037906X).)*

### Inferences
- The project should carry both a partition hypothesis and an additive hypothesis and report which wins per curve. Overlapping features are then a result, not a bug.
- In 1-D, persistence gives the only canonical overlapping-to-non-overlapping reduction I found.

### Gaps
- No source gives a calibrated test for "superposition versus switching" at short `n`.

---

## 9. Recent work (2015-2026) on interpretable, statistically validated segmentation

### Takeaway
Statistically validated segmentation is concentrated in the changepoint and multiscale-testing literature; the ML segmentation literature is empirically validated; topological statistics and post-selection inference are the most promising recent imports.

### Findings

9.1 **The changepoint reference review** organizes methods by cost function, search method and penalty, and supplies the `ruptures` implementation; it is the best single entry point to the formal definitions. [Truong, Oudre & Vayatis 2020, Signal Processing](https://doi.org/10.1016/j.sigpro.2019.107299)

9.2 **NOT (2019)** is the recent method most directly aimed at "features that are not mean shifts", with asymptotic FWER control. [Baranowski, Chen & Fryzlewicz 2019, JRSS-B](https://doi.org/10.1111/rssb.12322)

9.3 **SMUCE (2014)** remains the reference for finite-sample multiscale segmentation with a confidence band; it is the theoretical template for a Monte-Carlo-envelope feature finder. [Frick, Munk & Sieling 2014, JRSS-B](https://doi.org/10.1111/rssb.12047)

9.4 **Interval-wise testing (2017) plus post-selection inference (2022)** are the two most directly usable "validated box" results for this project. [Pini & Vantini 2017](https://doi.org/10.1080/10485252.2017.1306627); [Jewell, Fearnhead & Witten 2022](https://doi.org/10.1111/rssb.12501)

9.5 **Empirical segmentation at scale.** ClaSP (2023) and the 2024 survey represent the current ML practice; they are strong baselines but provide no null calibration. [Ermshaus, Schäfer & Leser 2023, DMKD](https://doi.org/10.1007/s10618-023-00923-x); [Wang et al. 2024, CMC](https://doi.org/10.32604/cmc.2024.054061)

9.6 **Topological statistics and kernel changepoints.** Persistence landscapes (2015) give a statistics-ready representation of topological features; kernel change-point algorithms with model selection give nonparametric segmentation with consistency guarantees. [Bubenik 2015, JMLR](https://jmlr.org/papers/v16/bubenik15a.html); [Garreau & Arlot 2018, EJS](https://doi.org/10.1214/18-EJS1513); [Arlot, Celisse & Harchaoui 2019, arXiv](https://doi.org/10.48550/arXiv.1202.3878)

9.7 **Dynamics-based regime detection.** SINDy (2016) and early-warning indicators (2009/2012) are the recent representatives of "mechanism change" as a change in dynamics rather than in mean. [Brunton et al. 2016](https://doi.org/10.1073/pnas.1517384113); [Scheffer et al. 2009](https://doi.org/10.1038/nature08227); [Dakos et al. 2012](https://doi.org/10.1371/journal.pone.0041010)

### Inferences
- A method that combines a multiscale calibrated scan (SMUCE/scan/cluster-mass) with a parametric family dictionary (AICc) and a persistence-based box hierarchy would be novel in this exact combination; each ingredient is established, the combination is not.

### Gaps
- No 2015-2026 source was found that treats "family selection" and "box discovery" jointly with a finite-sample guarantee at `n` below 30.

---

## 10. Synthesis: a formal definition usable as a labeling rule

### Findings

10.1 **The ruler strip is already an instance of the formal definition.** Straight rulers pushed in from both ends plus a hinge ruler form a shape dictionary `{line, hinge}`; the TLS residual is the fit criterion; the Monte-Carlo envelope is the max-statistic calibration. The method is not unprincipled; it is a scan statistic with a two-element dictionary, of the same logical type as the max-statistic calibration in [Kulldorff 1997](https://doi.org/10.1080/03610929708831995) and the penalized segmentation in [Killick et al. 2012](https://doi.org/10.1080/01621459.2012.737745). What is missing is (i) an explicit dictionary, (ii) one common likelihood for all members instead of mixed criteria (TLS treats time as noisy, which is wrong when `t_i` is exact), and (iii) a rule for the box.

10.2 **Proposed definition.** A feature is a tuple `F = (I, k, θ, s)` with `I = [a, b]` an interval, `k ∈ {0,…,K}` a family index (`0` = continuation), `θ` the fitted parameters, and `s` a calibrated significance, satisfying:
 - **(D1) Coverage:** the data on `I` are not rejected by `M_k` at level `α_fit` (a goodness-of-fit test, e.g., replicate-based or residual-envelope).
 - **(D2) Distinction:** `AICc_k(I) < AICc_0(I)`, where `M_0` is the best continuation model (constant, line, or the ambient family fitted on the union of neighboring windows).
 - **(D3) Significance:** `S(I) = max_k [AICc_0(I) - AICc_k(I)]` exceeds the `(1-α)` quantile of `max_I S(I)` under the null (noise plus `M_0`, same sampling times), estimated by Monte Carlo.
 - **(D4) Maximality/stability:** `I` is maximal among accepted intervals with the same label, or is a scale-space/persistence maximum; `k` is stable under bootstrap (e.g., ≥ 80% of resamples).
 - **(D5) Invariance:** the descriptor is invariant under the declared group (amplitude offset/scale, time shift; optionally time warping), i.e., the label is a property of the orbit, not of the parameterization.
 The "time box" is part of the object; the family label is a second coordinate; the significance is a third.

10.3 **Labeling rule.** For every candidate interval `I` (all intervals if `n ≤ 25`, or the persistence hierarchy of a lightly smoothed curve), fit `M_0..M_K` by maximum likelihood in `y`-space, compute `AICc_k(I)`, and assign weights `w_k ∝ exp(-ΔAICc_k/2)`. Accept `I` if D1-D4 hold; assign the label `argmax_k w_k`. Report ties/equivalence classes when `max_k w_k < 0.6`. Boundaries between accepted boxes with different labels are mechanism changes; boundaries with the same label but different `θ` are regime changes; if one `θ` fits across, it is a smooth continuation.

10.4 **Box from the fitted contrast, not from an arbitrary window.** Once `k` is selected on `I`, redefine the box as the connected component of `{t: |f_k(t) - f_0(t)| > z_{1-α/2} σ(t)}`, or the smallest interval containing 95% of `∫|f_k - f_0| dt`. This makes the box a property of the fitted model (its exceedance set) rather than a free parameter, and it gives a natural boundary confidence interval by parametric bootstrap. *(Inference; the connected-component-plus-mass construction is the one used in [Nichols & Holmes 2002](https://doi.org/10.1002/hbm.1058) and the all-intervals construction in [Pini & Vantini 2017](https://doi.org/10.1080/10485252.2017.1306627).)*

10.5 **Change-strength taxonomy.** Grade a boundary as `T0` no change (one family, one `θ`), `T1` regime change (same family, different `θ`), `T2` shape change within family (monotonicity/curvature sign changes), `T3` family change (different parametric form), `T4` ODE-support change (different active terms in a dynamical library). Evidence thresholds should increase with grade; only `T3`/`T4` deserve the word "mechanism". *(Inference from the parameter/specification distinction in [Bai & Perron 1998](https://doi.org/10.2307/2998540) and the support interpretation in [Brunton et al. 2016](https://doi.org/10.1073/pnas.1517384113).)*

---

## What this changes for the project

Ranked by expected value (impact × probability of success ÷ effort).

1. **Decouple detection from labeling (highest value).** Replace the per-type ruler heuristics with one family-agnostic detector: candidate intervals from the persistence/merge-tree hierarchy (or all intervals when `n ≤ 25`), scored by `S(I) = max_k [AICc_0(I) - AICc_k(I)]`, calibrated by Monte Carlo under the actual irregular sampling times and noise, then labeled by AICc weights. *Acceptance test:* simulate from all 10 families at `n ∈ {6, 10, 25}`, 4.5% noise, irregular times; require detection power at least equal to the current ruler strip at FDR ≤ 10%, and family accuracy clearly above chance. This directly removes the "one heuristic per type" problem from the detection step.

2. **Fit every family with one likelihood in `y`-space; keep transforms only as coordinates.** Use log/logit/log-log/reciprocal transforms to initialize and to report a "linearization spectrum" (which transform makes the window straight, and how well), but compute all AICc values from the likelihood of `y`, not from `R²` in transformed space. If the 4.5% noise is proportional to amplitude, log-space is variance-stabilizing and the heuristic is explained rather than banned; if it is additive, log-space reweights residuals and biases family comparison. *Acceptance test:* on simulated data, measure how often the log-space ranking disagrees with the `y`-space ranking at 4.5% noise; verify profile-likelihood interval coverage.

3. **Define the time box from the fitted contrast, with boundary uncertainty.** After selecting the family on a candidate interval, set the box to the exceedance set `{|f_k - f_0| > z σ(t)}` or the 95% mass interval of `|f_k - f_0|`, and report a parametric-bootstrap confidence interval for each boundary. *Acceptance test:* on curves with known support (pulse, damped wave, sigmoid transition), measure boundary coverage and box-length bias against the true support.

4. **Grade boundaries instead of calling everything a feature.** At each candidate boundary compare `T0` (one family, one `θ`), `T1` (same family, two `θ`), `T2` (same family, different shape region), `T3` (different family) and, when a dynamical library is available, `T4` (different ODE support). *Acceptance test:* on synthetic two-regime and two-mechanism curves at `n = 10, 25`, measure the confusion matrix of the grades and the ΔAICc margins needed for reliable `T3`.

5. **Use replicates to estimate the noise model and validate predictively.** Estimate `σ(t)` (or a variance function) from replicates, use lack-of-fit tests for D1, and accept features by leave-one-replicate-out predictive log-score rather than in-sample AICc. *Acceptance test:* compare family-selection accuracy with and without replicate cross-validation; check the calibration of the noise model on held-out replicates.

6. **Handle composite curves explicitly.** Carry both a switching (partition) model and an additive (superposition) model; choose per curve by AICc/BIC; for multi-peak families (damped wave, biexponential), use persistence simplification with the Monte-Carlo null to select the number of peaks. *Acceptance test:* on synthetic decay + oscillation superpositions, check whether the additive model recovers both components where the partition model merges them, and whether persistence pruning selects the right number of peaks.

---

## Questions the owner should ask

1. **What is the null "no feature"?** A constant, a straight line, or the best continuation family? A straight line is already a feature relative to a constant, and an exponential is a feature relative to a line; the answer changes the feature set.
2. **Is the family label or the time box the primary output?** When they conflict (clear box, ambiguous family), which one is trusted, and what is reported?
3. **Which invariance is required: amplitude offset/scale, time shift, or time warping?** If warping matters, is a feature a landmark (moves with time) or a shape (fixed in rescaled time)? These are different mathematical objects.
4. **Do mechanisms switch or superpose?** A partition and an additive model give different features on the same curve; should both be in the model space?
5. **What is the noise model: additive constant, amplitude-proportional (4.5% of amplitude), or replicate-estimated?** Log-space fitting is only justified when noise is multiplicative; otherwise it reweights residuals.
6. **What is the error criterion and its unit: FWER per curve, FDR across boxes, posterior probability per box, or predictive score on held-out replicates?**
7. **How precise must a box be, and what is worse: a box 30% too wide or a missed feature?** This sets the penalty and therefore the number of features.
8. **Is `n = 6-25` enough to identify a family at all?** Which of the 10 families are distinguishable at `n = 6, 10, 25` with 4.5% noise? This should be answered by a simulation power study before more machinery is built.
9. **Are the sampling times informative?** If times were chosen adaptively in response to the data, the likelihood must condition on the design; otherwise the AICc comparison is biased.
10. **Is the deliverable a mechanism claim or a stable summary?** If mechanism, the method must report identifiability limits and equivalence classes, not just the argmin family.
