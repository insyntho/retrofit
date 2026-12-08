# Multiscale inference for feature discovery in sparse, noisy 1-D curves

**Scope.** What exists beyond taut string/TV, SMUCE, persistence, wild bootstrap, per-segment scans and a global ERL envelope for locating features in 1-D data with 6–25 irregular points and noise up to ~4.5%.

**Evidence tags.**
- **[T] theorem** – a proved result as reported by the source (exact statement paraphrased).
- **[M] method / empirical** – an algorithm with theory or simulation evidence, but not a finite-sample theorem for our exact setting.
- **[D] derivation** – a calculation done in this note from standard facts; not a published theorem.
- **[F] folklore** – widely used heuristic without a clean published statement.

**Verification note.** Sources were located via the arXiv API and publisher pages on 2026-12-07. The web-search backend was unavailable for part of the session, so a few classical primary sources that are not arXiv-indexed (Lindeberg 1994 book; Davies & Kovac 2001; Rice 1984; Gasser et al. 1986; Hall et al. 1990; Donoho & Johnstone 1994; Dümbgen & Spokoiny 2001) are not link-verified here. Where they matter I attribute them through modern papers that cite them, and I say so. Nothing below is invented; unverified claims are marked.

**Where the current finder sits in the taxonomy.** The "ruler" statistic is a multiscale scan with a linear nuisance (straight lines on intervals) plus a second-order local test (hinge), studentized by a plug-in variance and calibrated by a global Monte-Carlo envelope. That places it at the intersection of scan statistics (Sections 1.14–1.15), multiscale tests of a qualitative hypothesis ("f is affine on every interval", 1.1, 1.12), plug-in nuisance calibration (1.12), and a global envelope error criterion (1.4, 1.13). The literature below is most useful where it differs from that combination: exact finite-sample distribution-light tests, local/FDR error criteria, proper nuisance handling, scale weighting, and irregular-design bookkeeping.

---

## 1. State of the art in multiscale testing against a smooth or straight null with simultaneous control; what is new since 2018

**Takeaway.** Since 2018 the frontier has moved away from bandwidth-indexed scale-space (SiZer) and from pure FWER likelihood-ratio scans toward four things: (i) exact finite-sample, distribution-light interval methods (NSP, RNSP); (ii) local error control (MUSCLE, FDRSeg); (iii) correct studentization when nuisance parameters are estimated (AMS); and (iv) optimal scale weighting (multiplicative instead of additive penalties). The scan-versus-average-likelihood-ratio theory says a pure max-scan is only optimal at the smallest scales.

1.1 **[T]** SMUCE (Frick, Munk & Sieling 2014, *JRSS-B* 76(3):495–580) minimizes the number of jumps over the acceptance region of a multiscale likelihood-ratio test with the scale-calibrated penalty $\sqrt{2\log(en/|I|)}$. For Gaussian noise all results are non-asymptotic; it yields honest confidence sets for the signal and for change-point locations, minimax location rate $O(n^{-1})$ up to a log, and the optimal detection rate for vanishing signals. [https://arxiv.org/abs/1301.7212](https://arxiv.org/abs/1301.7212)

1.2 **[T]** The SMUCE calibration is one-sided: $P(\hat K>K)\le P(T_n>q)$, while the underestimation bound is $P(\hat K<K)\le 2K e^{-Cn\lambda\Delta^2}[e^{\frac12(q+\sqrt{2\log(2e/\lambda)})^2}+e^{-3Cn\lambda\Delta^2}]$ with $C=1/32$ in the Gaussian case. Here $\lambda$ is the shortest segment and $\Delta$ the smallest jump. The detection currency is therefore $n\lambda\Delta^2/\sigma^2$: *window fraction × amplitude² / noise²*. This is the closest published finite-sample theorem to a "minimum window length" statement that I found. [https://arxiv.org/abs/1301.7212](https://arxiv.org/abs/1301.7212)

1.3 **[T]** H-SMUCE (Pein, Sieling & Munk 2017, *JRSS-B* 79(4):1207–1227) handles heterogeneous Gaussian noise by combining locally variance-adapted likelihood ratios with scale-dependent critical values. It keeps the global level in finite samples, controls over- and underestimation, gives confidence sets for the whole signal, is non-asymptotic uniformly over heterogeneous change-point models, and achieves the optimal detection rate. This is the relevant SMUCE variant when the 4.5% noise is heteroscedastic. [https://arxiv.org/abs/1505.04898](https://arxiv.org/abs/1505.04898)

1.4 **[T]** FDRSeg (Li, Munk & Sieling 2016, *EJS* 10:918–959) replaces FWER by FDR, bounding false jumps linearly by true jumps. It proves a non-asymptotic FDR bound in the Gaussian setting, optimal minimax $L^p$ rates up to a log, and is computable by an accelerated DP that is linear in $n$ when there are many jumps. The error criterion, not the statistic, is the main difference from SMUCE. [https://arxiv.org/abs/1412.5844](https://arxiv.org/abs/1412.5844)

1.5 **[T]** NSP (Narrowest Significance Pursuit; Fryzlewicz 2020, arXiv v6 2023) uses a multiresolution sup-norm test and returns localised regions that *must each contain* a change point at a prescribed global level. Its coverage statement is exact and independent of the form or number of regressors, and it works under a wide range of error distributions. It is explicitly framed as "post-inference selection" rather than post-selection inference. Because arbitrary regressors are allowed, irregular $x$ enters only through the design matrix. This is the most directly transferable post-2018 idea for the project. [https://arxiv.org/abs/2009.05431](https://arxiv.org/abs/2009.05431)

1.6 **[T]** RNSP (Fryzlewicz 2021, arXiv v4 2024) does the same for a change in the median using a sign-multiresolution sup-norm loss. Its only assumptions are sign symmetry and serial independence of the signs of the true residuals; it explicitly permits heterogeneity and arbitrarily heavy tails, and its intervals are finite-sample and unconditional. This is the most assumption-light exact option found. [https://arxiv.org/abs/2109.02487](https://arxiv.org/abs/2109.02487)

1.7 **[T]** MUSCLE (Liu & Li 2024, arXiv v3 2025) performs multiscale quantile segmentation with *local* error control: the finite-sample FDR is upper-bounded by its single tuning parameter, and the only distributional assumption is serial independence. It matches Gaussian minimax rates up to logs under SNR conditions and uses DP on a wavelet tree. Local error control is exactly what a short series with several features needs. [https://arxiv.org/abs/2403.11356](https://arxiv.org/abs/2403.11356)

1.8 **[T]** Multiscale quantile segmentation (Vanegas, Behr & Munk 2019/2020) controls the finite-sample probability of selecting the correct number of segments, converges exponentially fast, attains minimax-optimal location/size rates up to a log, gives uniform confidence bands for the whole quantile function, and assumes only serial independence. [https://arxiv.org/abs/1902.09321](https://arxiv.org/abs/1902.09321)

1.9 **[M]** SiZer (Chaudhuri & Marron 1999, *JASA* 94:807–823) assesses significant zero crossings of smoothed derivatives across a family of bandwidths, with simultaneous Gaussian critical values and grey zones where the effective sample size is below 5. At $n=6$–25 almost the whole scale-space map is grey, so SiZer is structurally unusable in this regime. [https://doi.org/10.1080/01621459.1999.10474186](https://doi.org/10.1080/01621459.1999.10474186)

1.10 **[T]** Improved SiZer distribution theory (Hannig & Marron 2006, *JASA*) fixes size and gives a better global inference version, but inference remains asymptotic and bandwidth-indexed. The scale-space view itself is laid out in Chaudhuri & Marron (2000, *Ann. Statist.* 28(2):408–428). [https://doi.org/10.1198/016214505000001294](https://doi.org/10.1198/016214505000001294) ; [https://doi.org/10.1214/aos/1016218224](https://doi.org/10.1214/aos/1016218224)

1.11 **[M]** Modern scale-space work is mostly in signal processing: Lindeberg's scale-selection theory selects local scales from extrema over scale of scale-normalized derivative responses, with provable scale-invariance properties (Lindeberg 2017, *JMIV*, arXiv:1701.05088), and the discretization analysis shows scale estimates at very small scales are sensitive to the discretization choice (Lindeberg 2024/2025, *Frontiers in Signal Processing*, arXiv:2405.05095). The practical lesson for 6–25 points is that "scale" below ~5 points is not trustworthy. [https://arxiv.org/abs/1701.05088](https://arxiv.org/abs/1701.05088) ; [https://arxiv.org/abs/2405.05095](https://arxiv.org/abs/2405.05095)

1.12 **[T]** Multiscale scanning with nuisance parameters (König, Munk & Werner 2023/2024) shows that when a baseline or variance is unknown, naively plugging in an estimator breaks asymptotically correct multiscale critical values. They estimate nuisance parameters on the *largest* scale and scan only smaller scales, prove a uniform invariance principle for the adjusted multiscale statistic (AMS), and control FWER. This directly applies to a pooled-RMS-studentized ruler statistic. [https://arxiv.org/abs/2307.13301](https://arxiv.org/abs/2307.13301)

1.13 **[T]** Köhne & Mies (2025) argue that existing multiscale methods are either statistically infeasible or asymptotically sub-optimal because critical values depend on the noise distribution. They replace the additive multiscale penalty by a multiplicative weighting, preserve optimal detection properties, extend to nonstationary nonlinear time series via a tailored bootstrap, and prove a functional CLT in Hölder spaces at the critical modulus of continuity where Donsker's theorem fails. [https://arxiv.org/abs/2506.05112](https://arxiv.org/abs/2506.05112)

1.14 **[T]** The null distribution of the multiscale scan $\max_{i<j}(S_j-S_i)/\sqrt{j-i}$ is Gumbel, but with a distribution-dependent centering and scale: for Gaussian errors the decisive intervals have length $\asymp a\log n$; lighter and heavier tails give different regimes (Kabluchko & Wang 2014, arXiv:1211.3301). A Gaussian ERL envelope is therefore only justified for Gaussian errors; this is a *theory* limitation, not a detail. [https://arxiv.org/abs/1211.3301](https://arxiv.org/abs/1211.3301)

1.15 **[T]** Chan & Walther (2013, *Statistica Sinica* 23:409–428) compare the scan (maximum likelihood ratio) with the average likelihood ratio for a deterministic signal of unknown extent in white Gaussian noise. The scan is optimal only for signals with the smallest spatial extent; for larger extents it is suboptimal and the power loss can be considerable; the average likelihood ratio is optimal at all scales except the smallest; and optimal detection with the scan seems to require scale-dependent critical values. This is the sharpest published critique of a pure max-scan, which the ruler statistic is. [https://arxiv.org/abs/1107.4344](https://arxiv.org/abs/1107.4344)

1.16 **[T]** Chan & Walther (2015, *Ann. Statist.* 43(5):1865–1895) derive the detection boundary for multi-sample aligned sparse signals and show the difficulty is not noticeably affected unless the sequence-length/signal-length ratio grows exponentially with the number of sequences. Pooling a handful of curves therefore buys little. [https://arxiv.org/abs/1510.03659](https://arxiv.org/abs/1510.03659)

1.17 **[M]** Post-2018 wavelet work has shifted to error-criterion and shrinkage questions rather than simultaneous bands: split knockoffs give directional FDR control under linear transforms including wavelet transforms (Cao, Sun & Yao 2023, *JASA*), and Bayesian wavelet denoising with spike-and-slab priors continues to be developed and benchmarked against universal, FDR, SURE and CV thresholding (Sanyal 2026). The classical universal-threshold simultaneous band is not the current frontier. [https://arxiv.org/abs/2310.07605](https://arxiv.org/abs/2310.07605) ; [https://arxiv.org/abs/2608.03946](https://arxiv.org/abs/2608.03946)

1.18 **[M]** Conformal methods give distribution-free *marginal* guarantees. Available pieces: conformal martingales for online change-point detection, requiring only i.i.d. observations (Volkhonskiy et al. 2017, arXiv:1706.03415); non-exchangeable conformal risk control with relevance weights, which explicitly covers change points and drift (Farinhas et al. 2024, ICLR, arXiv:2310.01262); and a caution that "conformal blindness" can make p-values uniform even under a massive shift if the conformity score is misaligned (Hallberg Szabadváry 2026, arXiv:2601.01147). I found **no** exact retrospective conformal method for locating multiple features in a short series; conformal is a validity tool here, not yet a localization tool. [https://arxiv.org/abs/1706.03415](https://arxiv.org/abs/1706.03415) ; [https://arxiv.org/abs/2310.01262](https://arxiv.org/abs/2310.01262) ; [https://arxiv.org/abs/2601.01147](https://arxiv.org/abs/2601.01147)

1.19 **[T]** The "at the edge of Donsker" theory also underlies more recent multiscale procedures for functional time series: weighted scan statistics in Banach spaces give confidence intervals with globally controlled error (Kutta, Dette & Wang 2025, arXiv:2511.06870), and Hölder–Gauss approximations extend this to high-dimensional nonstationary series (Bastian, Tieplova, Dörnemann & Kutta 2026, arXiv:2608.14344). The relevant idea for the project is the efficiency-versus-robustness trade-off controlled by the weight, not the high-dimensional machinery. [https://arxiv.org/abs/2511.06870](https://arxiv.org/abs/2511.06870) ; [https://arxiv.org/abs/2608.14344](https://arxiv.org/abs/2608.14344)

**Inference.** The project's combination (max-scan + plug-in variance + global envelope) is exactly the combination the post-2018 literature identifies as problematic in three independent ways: max-scan is suboptimal for extended features (1.15), plug-in nuisance calibration fails without scale separation (1.12), and additive penalties can be suboptimal (1.13). The error criterion (FWER vs FDR) is also a free parameter the project has not exploited (1.4, 1.7).

**Gap.** No verified source treats the exact finite-sample calibration of a *linear-nuisance* multiscale test under irregular design and non-Gaussian errors. NSP is the closest, and it targets piecewise-constant/linear-model changes rather than smooth curvature.

---

## 2. Methods that return interval estimates or confidence sets for features, rather than pointwise p-values

**Takeaway.** Three different objects are conflated in "where is the feature": (a) a confidence set for the whole signal, (b) a guaranteed-containment interval for a location, and (c) an FDR-selected set of locations. For 6–25 irregular points with exact validity, only (b) is well developed (NSP/RNSP, LBD); (a) is available in Gaussian or Bayesian models (SMUCE, H-SMUCE, multiscale BvM); (c) is available asymptotically or under local error control (peak FDR, FDRSeg, MUSCLE).

2.1 **[T]** SMUCE's acceptance region $\mathcal C(q)=\{\vartheta:\#J(\vartheta)=\hat K(q),\,T_n(Y,\vartheta)\le q\}$ is a confidence set for the regression function; the paper derives from it confidence bands for the graph and simultaneous confidence intervals for change-point locations. [https://arxiv.org/abs/1301.7212](https://arxiv.org/abs/1301.7212)

2.2 **[T]** H-SMUCE gives the same confidence sets under heterogeneous noise, non-asymptotically and uniformly over a large class of heterogeneous models. [https://arxiv.org/abs/1505.04898](https://arxiv.org/abs/1505.04898)

2.3 **[T]** NSP returns a collection of narrowest intervals of significance, each guaranteed to contain a change point, at a global level; the guarantee is exact, unconditional, and free of assumptions on the true signal. [https://arxiv.org/abs/2009.05431](https://arxiv.org/abs/2009.05431)

2.4 **[T]** RNSP returns the same type of interval for median changes, with finite-sample validity under sign symmetry and serial independence only, allowing heteroscedastic and heavy-tailed errors. [https://arxiv.org/abs/2109.02487](https://arxiv.org/abs/2109.02487)

2.5 **[T]** LBD (Lean Bonferroni Detection on triplets; Jang & Walther 2024) evaluates local statistics on a sparse collection of time triplets and combines them with a weighted Bonferroni correction. It gives finite-sample guarantees and *simultaneous confidence intervals for change-point locations*, is tuning-free, and covers homoscedastic normal with known or unknown variance, exponential families, and a nonparametric setting that assumes only exchangeability within segments without a change. It also attains the optimal critical constant in the detection problem. This is the most complete short-series location-CI method found. [https://arxiv.org/abs/2410.14866](https://arxiv.org/abs/2410.14866)

2.6 **[T]** LBD-FDR (Davis & Walther 2026) turns the triplet construction into an FDR procedure returning localized regions, with guarantees for independent nonparametric and heavy-tailed data, an optimal detection constant in some regimes, and regimes where it is more powerful than minimax Type-I-error control. [https://arxiv.org/abs/2608.00219](https://arxiv.org/abs/2608.00219)

2.7 **[T]** Dümbgen (2003, *Bernoulli* 9:423–449) constructs optimal confidence bands for isotonic or convex curves using multiscale tests. Coverage is guaranteed for every $n$, the bands are asymptotically sharp-optimal, and they have (almost) parametric width when the truth is piecewise affine. A convexity band is the natural interval certificate that apparent curvature is not noise. [https://arxiv.org/abs/1312.6466](https://arxiv.org/abs/1312.6466)

2.8 **[T]** Multiscale Bernstein–von Mises (Castillo & Nickl 2014, *Ann. Statist.* 42(5):1941–1969): posterior credible bands built in multiscale spaces are optimal frequentist confidence bands for the regression or density function. This is a principled way to get interval-valued Bayesian output without a bootstrap. [https://arxiv.org/abs/1310.2484](https://arxiv.org/abs/1310.2484)

2.9 **[T]** Chao, Proksch, Dette & Härdle (2014/2015) construct confidence corridors for multivariate generalized quantile regression and warn that asymptotic corridors have meagre coverage at small sample sizes; a bootstrap based on the Bahadur leading term considerably improves finite-sample coverage. With $n\le25$ this warning should be taken literally. [https://arxiv.org/abs/1406.4421](https://arxiv.org/abs/1406.4421)

2.10 **[T]** Wang, Wang, Wang & Ogden (2020, *Biometrics*) give simultaneous confidence corridors for functional data on irregular domains, using bivariate splines over triangulations, with consistent covariance estimation; the irregular domain treatment is conceptually analogous to irregular $x$. [https://arxiv.org/abs/2106.02718](https://arxiv.org/abs/2106.02718)

2.11 **[T/M]** Peak and extrema FDR: Schwartzman, Gavrilov & Adler (2011, *Ann. Statist.* 39(6):3290–3319) test at local maxima of a smoothed signal and apply BH, giving asymptotic strong FDR control and power consistency; Cheng, He & Schwartzman (2015/2019) extend this to change points via extrema of the differentiated sequence; He, Cheng & Zhao (2023/2026) extend it to piecewise-linear models and distinguish continuous kinks (Type I) from jumps (Type II). These are asymptotic large-$n$ results; at $n=25$ the extreme-value p-values are an extrapolation. [https://arxiv.org/abs/1203.3063](https://arxiv.org/abs/1203.3063) ; [https://arxiv.org/abs/1504.06384](https://arxiv.org/abs/1504.06384) ; [https://arxiv.org/abs/2308.04368](https://arxiv.org/abs/2308.04368)

2.12 **[M]** Post-selection inference for trend-filtering change points (Mehrizi & Chenouri 2021) gives valid p-values and confidence intervals after selection, but explicitly reports that the intervals are undesirably long and proposes global/local post-detection variants to shorten them. [https://arxiv.org/abs/2104.12022](https://arxiv.org/abs/2104.12022)

2.13 **[T]** FDRSeg and MUSCLE return FDR-controlled sets of segments, i.e. point estimates with an error rate, not confidence sets. [https://arxiv.org/abs/1412.5844](https://arxiv.org/abs/1412.5844) ; [https://arxiv.org/abs/2403.11356](https://arxiv.org/abs/2403.11356)

**Inference.** If the deliverable is "here is an interval that contains the feature with 95% confidence under minimal assumptions", NSP/RNSP and LBD are the only exact finite-sample options in the verified set. If it is "here is a band for the whole curve", SMUCE/H-SMUCE (Gaussian) or multiscale BvM (Bayesian) are the options. If it is "here are the features, with a controlled fraction of false ones", MUSCLE/FDRSeg/LBD-FDR are the options. These are different products and should be chosen explicitly.

**Gap.** I found no method that returns exact finite-sample confidence intervals for features under a *smooth* (non-piecewise) alternative with irregular sampling. That is a genuine opening for the project.

---

## 3. Estimating the noise level from 6–25 irregular points

**Takeaway.** Difference-based estimators are the only family with clean theory for short, irregular designs, and the dominant issue is bias from the unknown mean, not variance. At $n=6$–25 the estimate $\hat\sigma$ itself carries 15–35% relative uncertainty, which must be propagated into the multiscale calibration. No method can estimate $\sigma$ and fit a rich local feature model from the same six points.

3.1 **[T]** Difference-based variance estimation works by applying a difference sequence that annihilates the mean. Higher-order sequences remove polynomial signal but inflate variance; the "optimal-$k$" sequence interpolates between ordinary and optimal sequences and gives the best practical bias-variance balance (Dai, Tong & Tong 2022). [https://arxiv.org/abs/2211.15087](https://arxiv.org/abs/2211.15087)

3.2 **[T]** Brown & Levine (2007, *Ann. Statist.* 35(5):2219–2232) construct difference-based kernel estimators of the variance function, characterize optimal uniform convergence rates over broad classes and bandwidths, prove asymptotic normality, and attain the minimax rate.

3.3 **[T]** Wang, Brown, Cai & Levine (2008, *Ann. Statist.* 36(2):646–664) show the unknown mean fundamentally changes the minimax rate of variance-function estimation: residual-based estimators built from an "optimal" mean estimator can be *worse* than first-order-difference estimators when the mean is nonsmooth, and they correct the optimal rate claimed by Hall & Carroll. The practical rule is to prefer minimal-bias mean removal for variance estimation.

3.4 **[T]** Chan (2021/2022, *Ann. Statist.*; arXiv:2112.15003) gives a general difference-based framework for long-run variance with non-constant mean, necessary and sufficient consistency conditions, and the first asymptotically optimal estimator that is invariant to arbitrary mean structures (trends, many discontinuities). This is the strongest "mean does not matter" result in the family.

3.5 **[T]** Khismatullina & Vogt (2019) combine multiscale shape tests under fixed design and time-series errors with a new difference-based estimator of the long-run error variance for AR($p$) errors. [https://arxiv.org/abs/1903.01253](https://arxiv.org/abs/1903.01253)

3.6 **[T]** Lee & Chan (2026) show that with repeated measurements, conventional difference-based noise-variance estimators cannot achieve the desired bias correction in nonparametric regression; they propose a high-order scheme that interlaces inter-group and intra-group differencing, with the largest gains in finite samples and at high SNR. [https://arxiv.org/abs/2609.34748](https://arxiv.org/abs/2609.34748)

3.7 **[T]** Dobriban, Mukherjee, Robins & Wang (2026) give a two-scale variance estimator for random design under a Hölder regression function and a Hölder design density bounded above and away from zero. The design-density condition is the formal version of "no arbitrarily small gaps" and is exactly what fails to be checkable with six points. [https://arxiv.org/abs/2609.08783](https://arxiv.org/abs/2609.08783)

3.8 **[D]** Exact Gaussian accounting: with $m$ residual degrees of freedom, $\hat\sigma^2/\sigma^2\sim\chi^2_m/m$, so the relative standard deviation of $\hat\sigma$ is $\approx 1/\sqrt{2m}$. For a global straight-line fit $m=n-2$: $n=6\Rightarrow35\%$, $n=10\Rightarrow25\%$, $n=25\Rightarrow15\%$. Studentizing a maximum by $\hat\sigma$ instead of $\sigma$ fattens the tail; an ERL envelope simulated with known $\sigma$ is anti-conservative. If the pooled RMS accumulates more (dependent) residuals, the effective $m$ is not the naive count.

3.9 **[D]** In irregular design a divided difference has variance $2\sigma^2/\Delta x_i^2$; tiny gaps dominate. More generally the local design condition number depends on the spread of $x$ inside the window. With 6–25 points a window can easily be all-clustered, in which case the slope is weakly identified and the TLS residual is essentially interpolation error. This is standard linear algebra, but it is the mechanism by which irregular sampling hurts.

3.10 **[D/F]** Degrees-of-freedom budget: a straight ruler consumes 2 df, a hinge 3 df. With $n=6$, a hinge on the full curve leaves 3 df, and a hinge on a window of $L/6\approx1$ point is not identifiable at all (it needs at least 4 points). Any variance estimate and any feature model compete for the same $\le n-1$ df. This is the real content of the "information budget" claim.

**Inference.** Treat $\hat\sigma$ as an estimated nuisance with known uncertainty, not as a known constant. Either propagate it exactly ($t/F$ or simulated max-$t$ with re-estimated $\sigma$ per Monte-Carlo draw), or estimate it once on the largest scale and exclude feature-bearing windows from it (AMS principle, 1.12). For the estimator itself, first differences normalized by spacings (or a local-linear residual on a window with a well-conditioned design) are preferable to high-order differences when $n<15$; higher-order sequences need $n$ comfortably larger than the polynomial degree they annihilate.

**Gap.** No paper treats variance estimation for $n<10$ with irregular spacing and a possible local feature; the literature is asymptotic in $n$ or assumes a design density. The exact small-$n$ bias of each difference scheme has to be computed or simulated for the project's actual designs.

---

## 4. Information-theoretic limits: minimum detectable curvature and minimum window length

**Takeaway.** The operative quantity is a matched-filter amplitude times $\sqrt{\text{points}}/\sigma$ compared with a scale-calibrated threshold. Curvature has a much steeper scale dependence ($m^{5/2}$) than a jump ($m^{1/2}$), so curvature detection wants the largest window that still isolates one feature. The scan is only optimal at the smallest scales; for extended features the average likelihood ratio is better. There is no published theorem with the exact constant for the ruler/TLS curvature statistic; the closest rigorous statements are the SMUCE underestimation bound and scan null asymptotics.

4.1 **[T]** SMUCE's underestimation bound (1.2) implies detection requires $n\lambda\Delta^2/\sigma^2$ to be large, i.e. $m\Delta^2/\sigma^2\gtrsim\log(\cdot)$ when the feature occupies $m$ points. This is a proved statement (Gaussian case) about the joint role of window length, amplitude and noise. [https://arxiv.org/abs/1301.7212](https://arxiv.org/abs/1301.7212)

4.2 **[T]** Under the null, the multiscale scan of a random walk converges to a Gumbel law with distribution-dependent normalization (Kabluchko & Wang 2014). At scale $m$ this gives the familiar standardized threshold $\approx\sqrt{2\log(en/m)}$. [https://arxiv.org/abs/1211.3301](https://arxiv.org/abs/1211.3301)

4.3 **[D]** Consequence: a feature with matched-filter amplitude $a$ on $m$ points needs $a\sqrt m/\sigma\gtrsim\sqrt{2\log(en/m)}$. For $n=20$:

| $m$ (points) | $\tau(m)=\sqrt{2\log(20e/m)}$ | $a_{\min}/\sigma=\tau/\sqrt m$ |
|---|---|---|
| 3 | 2.41 | 1.39 |
| 4 | 2.28 | 1.14 |
| 6 | 2.10 | 0.86 |
| 8 | 1.96 | 0.69 |
| 10 | 1.84 | 0.58 |
| 15 | 1.60 | 0.41 |

This is an order-of-magnitude budget: it ignores the restriction to endpoint-anchored rulers, the one-sidedness of the envelope, and the correlation among intervals, all of which lower the threshold somewhat.

4.4 **[D]** For a smooth bump the sagitta is $a\approx c\,w^2/8$ with physical width $w\approx m h$. Hence the curvature SNR is $\propto c\,m^{5/2}h^2/\sigma$, versus $m^{1/2}$ for a jump. Example: with $\sigma=4.5\%$ of the curve scale, a 5%-of-scale sagitta ($a/\sigma=1.11$) clears the crude threshold already at $m\ge5$, while a 2% sagitta needs $m\ge14$. This is the quantitative version of "the error is the information budget": at $n=6$–10, a curvature feature can only be seen if it spans most of the curve.

4.5 **[T]** Chan & Walther (2013) prove the scan is optimal only at the smallest spatial extent and that the average likelihood ratio is better for larger extents. A max over straight-ruler TLS residuals is a scan; for broad bumps it is the wrong aggregation. [https://arxiv.org/abs/1107.4344](https://arxiv.org/abs/1107.4344)

4.6 **[T]** Köhne & Mies (2025) show additive multiscale penalties can be asymptotically sub-optimal and that multiplicative weighting preserves optimal detection. [https://arxiv.org/abs/2506.05112](https://arxiv.org/abs/2506.05112)

4.7 **[T]** Dümbgen (2003): for convex or isotonic $f$, multiscale confidence bands adapt to local Hölder smoothness and have parametric width for piecewise-affine $f$. A convexity-based test therefore detects small curvature against a straight null without a global bandwidth penalty. [https://arxiv.org/abs/1312.6466](https://arxiv.org/abs/1312.6466)

4.8 **[T]** Detection boundaries depend on tail regime: higher criticism attains the boundary in general nonparametric $p$-value models (Ditzhaus & Janssen 2018), but for power-law base distributions higher criticism does *not* attain the boundary while the scan does (Arias-Castro & Ying 2018). No single statistic dominates across tail regimes. [https://arxiv.org/abs/1709.07264](https://arxiv.org/abs/1709.07264) ; [https://arxiv.org/abs/1802.08715](https://arxiv.org/abs/1802.08715)

4.9 **[T]** For multi-sample sparse signals the detection boundary is essentially unchanged unless the sequence/signal length ratio grows exponentially with the number of samples (Chan & Walther 2015); pooling a few curves is weak. [https://arxiv.org/abs/1510.03659](https://arxiv.org/abs/1510.03659)

4.10 **[T]** In the sparse-mixture / submatrix setting the multiscale scan can achieve the minimax signal strength without knowing the object size (Liu & Arias-Castro 2019, arXiv:1906.08884), and exact scan asymptotics with $\varepsilon$-net approximations are available (Sharpnack & Arias-Castro 2014, arXiv:1409.7127). These are the cleanest "adaptive to unknown scale without paying a price" results, but they are for box-shaped objects, not curvature.

4.11 **[F/D]** There is no published minimax constant for "minimum detectable curvature" in the exact ruler/TLS setup. The literature supplies scale-calibrated upper bounds (4.1), null asymptotics (4.2), and optimal tests for jumps/intervals (4.5, 4.9, 4.10); the curvature-specific lower bound is open. A Le Cam/Ingster two-point argument with Hellinger distance $\approx m a^2/(8\sigma^2)$ would give the matching lower bound up to constants; that is a derivation, not a cited result.

**Inference.** The scale dependence is the design principle: for curvature, use the largest window that does not average over two features; for jumps, use moderate windows. A fixed Chebyshev fraction $L/6$ cannot be optimal for both, and at small $n$ it is likely below the identifiability floor for the hinge.

**Gap.** No exact finite-sample power bound exists for the project's statistic. The honest statement is: the empirical error may be the information budget, but that has not been proved; it can be tested against the lower bound in 4.11.

---

## 5. Irregular (non-grid) sampling and heteroscedastic noise

**Takeaway.** Irregular $x$ is not cosmetic: it changes leverage, effective sample size and identifiability constants. The correct scale index is the number of points (or effective sample size), not the Chebyshev width. Nuisance variance must be estimated on the largest scale. Heteroscedasticity has dedicated multiscale solutions, but at $n=6$–25 they reduce to a handful of degrees of freedom and should be treated as sensitivity analyses, not as free parameters.

5.1 **[T]** H-SMUCE is the dedicated multiscale solution for heterogeneous Gaussian noise: local variance adaptation, scale-dependent critical values, finite-sample global level, and confidence sets (Pein, Sieling & Munk 2017). [https://arxiv.org/abs/1505.04898](https://arxiv.org/abs/1505.04898)

5.2 **[T]** For unknown baseline/variance, estimating the nuisance on the largest scale and scanning only smaller scales restores asymptotically correct multiscale critical values; naive plug-in does not (König, Munk & Werner 2023/2024). [https://arxiv.org/abs/2307.13301](https://arxiv.org/abs/2307.13301)

5.3 **[T]** Fixed irregular design points with time-series errors are handled by multiscale shape tests plus a difference-based long-run variance estimator (Khismatullina & Vogt 2019). [https://arxiv.org/abs/1903.01253](https://arxiv.org/abs/1903.01253)

5.4 **[T]** Weighted scan/Hölder statistics for functional time series give simultaneous confidence intervals at globally controlled error and make the efficiency-versus-robustness trade-off explicit (Kutta, Dette & Wang 2025). [https://arxiv.org/abs/2511.06870](https://arxiv.org/abs/2511.06870)

5.5 **[T]** Cross-validation segmentation is robust to heteroscedasticity without knowing the noise variation (Arlot & Celisse 2009). [https://arxiv.org/abs/0902.3977](https://arxiv.org/abs/0902.3977)

5.6 **[T]** CUSUM functionals for change points in linear models remain valid under heteroscedastic errors and covariates, including abrupt or smooth variance changes, with a finite-sample adjustment (Horvath, Rice & Zhao 2025). [https://arxiv.org/abs/2505.01296](https://arxiv.org/abs/2505.01296)

5.7 **[T]** Higher criticism for sparse multi-stream change-point detection is analyzed under a sparse heteroscedastic normal model, with an information-theoretic detection-delay lower bound that the HC procedure matches in distribution (Gong, Kipnis & Xie 2024). [https://arxiv.org/abs/2409.15597](https://arxiv.org/abs/2409.15597)

5.8 **[T]** A wild-bootstrap test for a mean shift with unconditional time-varying heteroscedasticity has bootstrap consistency and tuning-free critical values (Wu, Volgushev & Shao 2023, *EJS*). The project has tried wild bootstrap in 1-D, but the heteroscedastic justification is still the relevant part. [https://arxiv.org/abs/2311.09419](https://arxiv.org/abs/2311.09419)

5.9 **[T]** In spatial infill asymptotics with irregular designs, local differencing identifiability is governed by the relative smoothness of the components, with necessary and sufficient spectral conditions (Datta & Stein 2025). The transferable message is that irregular design changes identifiability constants, not just efficiency. [https://arxiv.org/abs/2506.09267](https://arxiv.org/abs/2506.09267)

5.10 **[T]** NSP's coverage statement is independent of the form and number of regressors, so irregular $x$ is handled natively by the linear model (Fryzlewicz 2020/2023). [https://arxiv.org/abs/2009.05431](https://arxiv.org/abs/2009.05431)

5.11 **[T]** In random-design variance estimation, the formal condition for irregular designs is a design density bounded above and away from zero (Dobriban et al. 2026). With 6–25 points this is an assumption to check, not an asymptotic fact. [https://arxiv.org/abs/2609.08783](https://arxiv.org/abs/2609.08783)

5.12 **[D]** Practical bookkeeping for the project: index every ruler by the number of points $k$ in its window; use $k\ge3$ for a line, $k\ge4$ for a hinge, and $k\ge5$–6 before trusting a variance estimate. A Chebyshev width $L/6$ contains roughly $n/6$ points (1 at $n=6$, 4 at $n=25$), so at the low end the hinge scale is not identifiable. Also, the null fluctuation of a $k$-point ruler is governed by $k$ and the spacings' leverage, not by its $x$-length.

**Inference.** For this project, heteroscedasticity and irregularity are best handled by (a) point-count/leverage-based scales, (b) estimating the noise on the largest scale, and (c) preferring procedures that condition on $x$ (NSP, LBD, sign-based RNSP) over procedures that rely on a design-density asymptotic.

**Gap.** No exact finite-sample multiscale method is published for irregular fixed designs with heterogeneous non-Gaussian errors. The available theory either assumes a design density or Gaussianity.

---

## What this changes for the project

Ranked by expected value. Each proposal is stated as a change plus a falsifiable test.

**P1. Audit and fix the propagation of $\hat\sigma$ into the envelope (validity first).**
- *Change:* regenerate the ERL envelope with $\sigma$ re-estimated in every Monte-Carlo draw (or use a max-$t$/$F$ calibration), and/or estimate $\sigma$ once on the largest scale and scan only smaller scales (AMS principle).
- *Why:* with $n-2$ df, $\hat\sigma/\sigma$ has 15–35% relative uncertainty (3.8); a known-$\sigma$ envelope is anti-conservative. Naive plug-in calibration is known to fail (1.12).
- *Test:* null simulation with the project's actual irregular designs, full pipeline including variance estimation; compare empirical size to nominal for $n=6,10,25$. Then compare power of max-$t$ vs known-$\sigma$ at matched size.
- *Expected outcome:* current size is above nominal at small $n$; the fix costs some power but makes the "information budget" claim meaningful.
- *Sources:* [1.12](https://arxiv.org/abs/2307.13301), [3.3](https://arxiv.org/abs/0804.0709), [3.8 derived here].

**P2. Replace Chebyshev-fraction scales by point-count scales, and use a feature-specific scale rule.**
- *Change:* index windows by $k$ points (and leverage), not by $L/6$; require $k\ge4$ for the hinge; for curvature prefer the largest $k$ that isolates one feature, for jumps prefer moderate $k$.
- *Why:* curvature SNR scales as $m^{5/2}$ while jump SNR scales as $m^{1/2}$ (4.4); the scan is only optimal at the smallest scales (4.5); $L/6$ has 1–4 points for $n=6$–25 (5.12).
- *Test:* power curves at fixed size for jump, kink and bump as a function of $k$, over $n=6$–25 and several irregular designs. Predict an interior optimum for jumps and a monotone increase for curvature.
- *Expected outcome:* a measurable power gain at $n\le12$, where $L/6$ is below the hinge's identifiability floor.
- *Sources:* [1.15](https://arxiv.org/abs/1107.4344), [4.1](https://arxiv.org/abs/1301.7212), [4.4 derived here].

**P3. Add NSP/RNSP as an exact finite-sample, interval-valued readout.**
- *Change:* run NSP (and the sign-based RNSP as a robustness check) on the same curves with a linear baseline; report intervals of significance alongside the ruler detections.
- *Why:* exact coverage for arbitrary regressors and broad error distributions; returns intervals, which the current finder does not (1.5, 1.6, 2.3, 2.4).
- *Test:* coverage and interval width under Gaussian, $t_3$ and heteroscedastic noise on the project's designs; compare with inversion of the ERL envelope. Check whether the NSP interval contains the planted feature and how often it is the narrowest.
- *Expected outcome:* wider but valid intervals under non-Gaussian noise; possibly competitive width at $n=10$–25 because NSP is multiresolution.
- *Sources:* [https://arxiv.org/abs/2009.05431](https://arxiv.org/abs/2009.05431), [https://arxiv.org/abs/2109.02487](https://arxiv.org/abs/2109.02487).

**P4. Make the error criterion a deliberate choice: FWER vs local FDR.**
- *Change:* if more than one feature per curve is expected, replace the global envelope by a local-FDR procedure (MUSCLE has a finite-sample FDR bound under serial independence; FDRSeg for the Gaussian change-point version).
- *Why:* FWER over all rulers pays for the maximum, not for the number of real features; FDR adapts power to the number of features (1.4, 1.7).
- *Test:* simulate 2–4 features per curve; compare feature-level F1 and missed-feature rate at matched nominal error. Also compare with the peak-FDR approach (2.11) as a baseline.
- *Expected outcome:* FDR wins when features are multiple and spread out; FWER wins when there is at most one.
- *Sources:* [https://arxiv.org/abs/2403.11356](https://arxiv.org/abs/2403.11356), [https://arxiv.org/abs/1412.5844](https://arxiv.org/abs/1412.5844).

**P5. Improve the variance estimator in a spacing-aware way, and report its uncertainty.**
- *Change:* compare (i) first differences divided by spacings, (ii) optimal-$k$ difference sequences, (iii) residual variance from a well-conditioned local-linear fit, (iv) global-line residual variance. Report $\hat\sigma$ with a $1/\sqrt{2m}$ band and use a robust (median-of-squares) version to limit feature inflation.
- *Why:* mean bias dominates difference-based variance estimation at high SNR (3.2–3.4); small gaps dominate divided differences (3.9); high-order sequences can hurt at small $n$ (3.1, 3.6).
- *Test:* on straight null curves with irregular gaps, compare bias and variance across $k$ and $n=6$–25; on curved signals, measure the inflation caused by the feature.
- *Expected outcome:* first differences or $k=2$ win for $n<15$; global residual wins only when the null is plausible.
- *Sources:* [https://arxiv.org/abs/2211.15087](https://arxiv.org/abs/2211.15087), [https://arxiv.org/abs/2112.15003](https://arxiv.org/abs/2112.15003), [https://arxiv.org/abs/0712.0898](https://arxiv.org/abs/0712.0898), [https://arxiv.org/abs/0804.0709](https://arxiv.org/abs/0804.0709).

**P6. Use LBD triplets to produce simultaneous confidence intervals for feature locations.**
- *Change:* implement the triplet-based weighted Bonferroni procedure for the irregular design (triplets of points, local statistic from a 2-parameter fit), returning simultaneous CIs for the locations.
- *Why:* finite-sample, tuning-free, works with unknown variance and nonparametric exchangeability; directly targets "where" (2.5).
- *Test:* coverage and interval length versus inverted ERL envelope, over $n=6$–25 and several gap patterns.
- *Expected outcome:* competitive at small $n$ because it avoids asymptotic extreme-value calibration; may lose to the envelope when $\sigma$ is known and errors are Gaussian.
- *Sources:* [https://arxiv.org/abs/2410.14866](https://arxiv.org/abs/2410.14866); FDR version [https://arxiv.org/abs/2608.00219](https://arxiv.org/abs/2608.00219).

**Deliberately not recommended as a first move:** SiZer (grey-zone collapse at these $n$, 1.9), peak FDR (asymptotic extreme-value calibration at $n=25$, 2.11), and conformal localization (no retrospective method exists, 1.18). They are reasonable later comparisons, not primary fixes.

---

## Questions the owner should ask

1. **What exactly does "noise up to ~4.5%" mean** — $\sigma$ as a fraction of the curve scale, of the feature amplitude, or a pointwise relative error? Is it homoscedastic, and is it Gaussian, heavy-tailed, or rounded?
2. **Does the ERL envelope account for $\hat\sigma$?** Are the Monte-Carlo draws studentized by a *known* $\sigma$, or by the same pooled RMS estimator? Is the envelope conditioned on the actual irregular $x$ values? These determine whether the nominal level is real.
3. **Is the null exactly a straight line, or any smooth curve?** If smooth, the ruler residual has a bias term and the null is composite; the hinge helps, but the null distribution is no longer the Gaussian scan.
4. **What is the target quantity**: one feature per curve, a variable number, or a segment decomposition? This decides FWER vs FDR vs interval coverage.
5. **What is the feature class** — jump, kink, bump, or curvature change? Their scale scalings differ ($m^{1/2}$ vs $m^{5/2}$), so one scale rule cannot be optimal for all.
6. **Are the $x$ values exact?** What is the minimum gap, and what is the worst local design condition number over the windows actually used? With irregular $x$, this is the real sample size at a given scale.
7. **Why was SMUCE rejected, and was H-SMUCE / FDRSeg / MUSCLE distinguished from it?** They differ in error criterion (FWER vs FDR), noise model (homoscedastic vs heterogeneous), and output (estimate vs confidence set). A rejection of one is not a rejection of the family.
8. **Is there replication across curves?** If many curves are analyzed, multi-sample boundaries (Chan & Walther 2015) and hierarchical borrowing could change the information budget more than any single-curve test.
9. **How is success scored** — feature-level F1, interval coverage, or global detection? The "remaining error" claim means different things under each.
10. **Is exact finite-sample validity required under non-Gaussian errors**, or is Gaussian calibration acceptable? That choice separates NSP/RNSP/LBD from the ERL envelope family.
11. **How is "the information budget is the limit" being tested?** It should be compared against a computed lower bound (Section 4.11), not inferred from the failure of more methods.
12. **Is the one-sided envelope matched to a two-sided feature?** A bump produces residuals of both signs; if the envelope is one-sided, the sign convention and the "pushed in from both ends" construction need to be checked for coherence.
