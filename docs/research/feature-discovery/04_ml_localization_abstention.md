# Feature localization in 1-D signals, abstention, and mixture-of-experts

Scope: ML methods for (a) localizing variable-length feature windows in 1-D curve data, including weak labels, and (b) deciding when not to decide. Project lens: small 1-D CNN mixture-of-experts over 12 channels × 64 arc-length samples + 14 context scalars, 10 shape types, an identifiability head with abstention and a contender shortlist, soft-AIC targets, downstream Radau + AICc verification. Citations give authors, year, venue where verified, and link. Findings are numbered continuously.

---

## Q1. 1-D architectures for localization with variable-length events

### Takeaway
For 64-sample curves and a small data budget, the best-supported default is a dilated 1-D CNN (TCN) encoder with dense per-sample heads, optionally with U-Net skips for boundary precision. Anchor-free regression heads are a cheap add-on once dense recall is good. Transformer gains are documented mostly on large benchmarks and should not be assumed to transfer to n≈10²–10³ curves.

### Cited Findings
1. Temporal convolutional networks (dilated causal convolutions + residual blocks) were found to outperform recurrent baselines across a systematic suite of sequence-modeling tasks; the receptive field grows exponentially with depth, so long context is cheap. — [Bai, Kolter & Koltun, 2018, arXiv:1803.01271](https://arxiv.org/abs/1803.01271)
2. The U-Net encoder–decoder with skip connections was designed for dense segmentation and is specifically motivated by recovering fine spatial detail at the output; the same topology transfers directly to 1-D. — [Ronneberger, Fischer & Brox, 2015, MICCAI, arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
3. Wave-U-Net applies a 1-D U-Net at multiple time resolutions to raw audio, demonstrating sample-level 1-D segmentation with skip connections in practice. — [Stoller, Ewert & Dixon, 2018, ISMIR, arXiv:1806.03185](https://arxiv.org/abs/1806.03185)
4. SELD-TCN uses temporal convolutional blocks for joint sound-event detection and localization and reports improved performance over the SELDnet baseline. — [SELD-TCN, 2020, arXiv:2003.01609](https://arxiv.org/abs/2003.01609)
5. ActionFormer is a single-stage, anchor-free temporal action localizer built from multiscale features plus local self-attention; it performs strongly on THUMOS14 and ActivityNet without proposal or anchor generation. — [Zhang et al., 2022, ECCV, arXiv:2202.07925](https://arxiv.org/abs/2202.07925)
6. Two-stage proposal pipelines are an alternative: BSN generates boundary-sensitive proposals, and BMN adds a boundary-matching map for dense proposal scoring. — [Lin et al., 2019, arXiv:1806.02964](https://arxiv.org/abs/1806.02964); [Lin et al., 2019, arXiv:1907.09702](https://arxiv.org/abs/1907.09702)
7. Structured Segment Networks classify proposals with a structured temporal pyramid, i.e., boundary localization and classification can be separate stages. — [Zhao et al., 2017, ICCV, arXiv:1704.06228](https://arxiv.org/abs/1704.06228)
8. In the DCASE 2020 challenge, a top system used an ensemble of four CRNNs, a context of 20 frames, and a median filter of 41 frames to compute pseudo strong labels for weakly labeled and unlabeled audio. — [Ebbers et al., DCASE 2020 technical report](https://dcase.community/documents/challenge2020/technical_reports/DCASE2020_Ebbers_150.pdf)

### Inferences
- With 64 samples, kernel size 3 and dilations 1,2,4,8,16,32 give receptive field 1 + 2·(1+2+4+8+16+32) = 127 > 64. Six dilated layers already see the whole curve; there is no need for recurrence or global attention just to cover the input.
- A 3-level 1-D U-Net over 64 samples (64→32→16, then back) has enough resolution hierarchy for windows of roughly 2–32 samples. Use dilated convolutions in the bottleneck rather than a deeper encoder.
- At this scale the strongest justification for convolution over attention is sample efficiency and locality (F1, F2), not compute. Local self-attention (F5) is the transformer variant worth testing if at all, because it preserves locality inductive bias.
- Proposal-generation stages (F6, F7) add hyperparameters and a second training stage; at 64 points a dense tagging head plus start/end offsets is simpler and more data-efficient. Keep the two-stage idea only as an ablation.

### Gaps
- No source found that directly compares TCN vs U-Net vs transformer at n≈10²–10³ 1-D curves with 10 classes; evidence at this scale is domain-specific (audio, ECG) and not systematically benchmarked.
- The SELD-TCN claim could only be verified at the level of "outperforms the baseline"; exact margins were not extracted from the paper in this pass.

---

## Q2. Learning to output windows from curve-level or window-level labels (MIL, CAM, TAL, SED)

### Takeaway
The mature recipe is: dense per-frame scores + a MIL pooling head trained from bag labels, with strong synthetic window labels used for pretraining whenever they are available. Attention pooling is preferable to max pooling when a bag may contain several features.

### Cited Findings
9. MIL is learning from bags of instances with a label only on the bag; the survey organizes methods by instance representation, bag-level pooling/embedding, and label ambiguity, and covers audio, image and video applications. — [Carbonneau et al., 2018, Pattern Recognition, arXiv:1612.03365](https://arxiv.org/abs/1612.03365)
10. Attention-based deep MIL learns a weight per instance and forms the bag score as their weighted average, yielding instance-level interpretability and handling multiple salient instances better than max pooling; the bag label is modeled as Bernoulli. — [Ilse, Tomczak & Welling, 2018, ICML, arXiv:1802.04712](https://arxiv.org/abs/1802.04712)
11. Class activation maps (CAM) localize a class by projecting classifier weights back onto convolutional feature maps, giving coarse localization from only image-level labels. — [Zhou et al., 2016, CVPR, arXiv:1512.04150](https://arxiv.org/abs/1512.04150)
12. Weakly supervised temporal action localization learns action intervals from video-level labels only; the survey covers MIL-, CAM/attention-, and proposal/contrast-based families, with background modeling as a central difficulty. — [Weakly-supervised temporal action localization: a survey, 2022, Neural Computing and Applications](https://link.springer.com/article/10.1007/s00521-022-07102-x)
13. Modeling background frames explicitly as "uncertainty" improves weakly supervised temporal action localization. — [Lee et al., 2021, AAAI](https://github.com/Pilhyeon/WTAL-Uncertainty-Modeling)
14. DCASE sound-event-detection tasks train on real weakly labeled recordings plus synthetic strongly labeled soundscapes, i.e., exactly the "weak real + strong synthetic" combination relevant here. — [DCASE 2023 Task 4](https://dcase.community/challenge2023/task-sound-event-detection-with-weak-labels-and-synthetic-soundscapes)
15. DCASE 2019 evaluated large-scale detection of domestic sound events from weakly labeled data without timestamps. — [DCASE 2019 Task 4 results](https://dcase.community/challenge2019/task-sound-event-detection-in-domestic-environments-results)
16. Frame-wise SED output is conventionally post-processed with median filtering, and class-wise filter lengths are tuned per event because event durations differ. — [DCASE 2023 technical report, Zhang et al.](https://dcase.community/documents/challenge2023/technical_reports/DCASE2023_Zhang_63_t4a.pdf); [Duration-robust weakly supervised SED, 2019, arXiv:1904.03841](https://arxiv.org/abs/1904.03841)
17. Polyphonic SED evaluation uses PSDS (reported as PSDS1/PSDS2 in challenge reports), a threshold-independent metric designed for polyphonic events. — [DCASE 2022 technical report, Xiao et al.](https://dcase.community/documents/challenge2022/technical_reports/DCASE2022_Xiao_109_t4.pdf)

### Inferences
- With several features per curve, a curve is a bag with multiple positive instances. Max pooling explains only the single most salient window; attention or top-k pooling (F10) is the right default, with a sparsity penalty so attention does not spread uniformly.
- CAM (F11) is a useful, nearly free baseline: train a curve-level classifier, threshold its per-sample class activations, and take connected components as windows. Expect it to smear adjacent features at 64 samples, so use it as an ablation, not the final system.
- The standard strong-to-weak curriculum applies directly: pretrain the dense head on exact generator windows, then finetune with MIL on curves that only have curve-level or soft-AIC labels. This mirrors DCASE's use of synthetic strong labels alongside weak real labels (F14).
- Median filtering (F16) is not a detail: it will remove short real features if the filter is longer than the shortest window. At 64 samples, use a 3–5 sample filter or a duration-aware one, and tune on validation event-F1 rather than accuracy.

### Gaps
- No source found on MIL specifically for "feature inside a composite curve" with a parametric-model-comparison teacher; the closest is weakly labeled SED.
- The exact DCASE event-based F1 collar and PSDS formulation were not extracted from primary metric papers in this pass; challenge reports only confirm that these metrics are used.

---

## Q3. Soft-target distillation from a model-comparison teacher, ranking losses, calibration

### Takeaway
Akaike weights are already a normalized soft target, so distill them with a KL term at a tuned temperature, keep a hard-target term from generator labels, and avoid label smoothing on the teacher's targets. Calibrate the final head post hoc and report reliability, not just accuracy.

### Cited Findings
18. Distillation with soft targets transfers "dark knowledge" about relative class similarities; a temperature softens the teacher distribution, and students trained on soft targets can beat students trained on hard targets. — [Hinton, Vinyals & Dean, 2015, arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
19. Label smoothing is equivalent to distilling from a uniform teacher; when the teacher itself is label-smoothed, distillation propagates its errors, and label smoothing can hurt both distillation and the calibration of the distilled student. — [Müller, Kornblith & Hinton, 2019, NeurIPS, arXiv:1906.02629](https://arxiv.org/abs/1906.02629)
20. Modern deep networks are miscalibrated (overconfident), and temperature scaling is a simple post-hoc fix that leaves accuracy unchanged. — [Guo et al., 2017, ICML, arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
21. Akaike weights are w_i = exp(−Δ_i/2) / Σ_j exp(−Δ_j/2), i.e., normalized relative likelihoods; they are only comparable within the same candidate set and the same data. — [Burnham & Anderson, 2002, *Model Selection and Multimodel Inference*, Springer](https://sep.csumb.edu/class/ENVS550/s3/lit/AIC/_etc/Burnham+Anderson_ModelSelectionMultimodelInference.pdf); [Cavanaugh & Neath, 2019](https://iowabiostat.github.io/research-highlights/joe/Cavanaugh_Neath_2019.pdf)
22. Conventional ΔAIC support bands are 0–2 substantial, 4–7 considerably less, >10 essentially none, and a 95% confidence set can be formed by accumulating Akaike weights until the cutpoint is reached. — [Burnham & Anderson, 2002](https://sep.csumb.edu/class/ENVS550/s3/lit/AIC/_etc/Burnham+Anderson_ModelSelectionMultimodelInference.pdf); [AICcmodavg documentation](https://search.r-project.org/CRAN/refmans/AICcmodavg/help/confset.html)
23. Deep ensembles are a strong, simple uncertainty baseline; MC dropout is a cheaper Bayesian approximation. Both give per-input predictive uncertainty that a single softmax does not. — [Lakshminarayanan, Pritzel & Blundell, 2017, NeurIPS, arXiv:1612.01474](https://arxiv.org/abs/1612.01474); [Gal & Ghahramani, 2016, ICML, arXiv:1506.02142](https://arxiv.org/abs/1506.02142)

### Inferences
- The AICc labeler's output is already a teacher distribution over the 10 shape types plus possibly "none". Use L_KD = T²·KL(w_AIC^T || p_student^T) with T tuned on a validation split, plus λ·CE(y_generator, p_student). Do not add label smoothing to the AIC targets; if smoothing is used at all, apply it only to the generator CE term (F19).
- Because ΔAICc is relative (F21), never compare weights across different curves or different candidate sets. Normalize per curve/window. For a contender shortlist, sort by AICc and cut at cumulative weight ≥ 0.95, or at ΔAICc ≤ 2 (F22); both are defensible, so calibrate the cut on validation coverage.
- "Abstain when the top weight is low" is the natural baseline for the identifiability head: abstain if ΔAICc(top1, top2) < 2, or if w_top1 < 0.7. These are heuristics; conformal methods (Q4) give the rigorous version.
- Listwise ranking against Akaike weights is just the KL distillation above. If a pure ranking loss is wanted for the shortlist, use a pairwise logistic loss on (better, worse) AICc pairs; it is equivalent in spirit but discards the magnitude information that the weights carry.
- Temperature-scale the final head on held-out data (F20) and report ECE, NLL, Brier, and the risk–coverage curve. With small n, use cross-fitting so calibration data is never training data.

### Gaps
- No source found on distilling from an AIC/AICc-based teacher specifically; the mapping from Akaike weights to soft targets is an inference, not an established method.
- Ranking-loss options were not surveyed in depth in this pass; the proposal above is grounded in the distillation findings rather than in a dedicated ranking paper.

---

## Q4. Selective prediction, set-valued classification, conformal risk control

### Takeaway
Use selective classification for the framing (risk–coverage), conformal risk control for the rigorous accept/abstain threshold, and conformal prediction sets for the contender shortlist. All three need a held-out calibration split and an exchangeability assumption.

### Cited Findings
24. Selective classification lets a classifier abstain; Geifman & El-Yaniv give a method to construct a selective classifier from a trained network at a user-specified risk level, trading coverage for accuracy, with a risk bound. — [Geifman & El-Yaniv, 2017, NeurIPS, arXiv:1705.08500](https://arxiv.org/abs/1705.08500)
25. SelectiveNet trains the reject option jointly with the prediction head via a dedicated selection head and a coverage constraint, outperforming post-hoc thresholding. — [Geifman & El-Yaniv, 2019, ICML, arXiv:1901.09192](https://arxiv.org/abs/1901.09192)
26. The reject-option literature spans confidence thresholds, margins, ensemble disagreement and learned rejectors; evaluation is standardly done with risk–coverage curves. — [Hendrickx et al., 2021, arXiv:2107.11277](https://arxiv.org/abs/2107.11277)
27. Conformal prediction gives distribution-free, finite-sample coverage for prediction sets using a calibration set and a nonconformity score, under exchangeability. — [Angelopoulos & Bates, 2021, arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
28. Conformal risk control extends conformal prediction to bound the expected value of any monotone loss (e.g., miss rate, false-discovery count) by selecting λ on a calibration set with a finite-sample correction; for segmentation it can control the expected number of missed segments. — [Angelopoulos, Bates, Fisch, Lei & Schuster, 2022, arXiv:2208.02814](https://arxiv.org/abs/2208.02814)
29. Learn-then-Test calibrates several hyperparameters simultaneously using multiple-hypothesis testing with family-wise error control, which fits tuning (score threshold, minimum duration, abstain margin) together. — [Angelopoulos, Bates, Candès, Jordan & Lei, 2021, arXiv:2110.01052](https://arxiv.org/abs/2110.01052)
30. Least-ambiguous set-valued classifiers (LAC) construct conformal sets from the score 1 − p̂_y, giving the smallest average set size among a family of set predictors at a given coverage. — [Sadinle, Lei & Wasserman, 2019, JASA, arXiv:1609.00451](https://arxiv.org/abs/1609.00451)

### Inferences
- For window localization, define the risk as the fraction of accepted windows that are wrong (IoU < 0.5 or wrong shape) or as the miss rate among true features. CRC (F28) returns a threshold with E[risk] ≤ α; this is exactly "when not to decide" with a knob the owner can set from downstream cost.
- For the contender shortlist, use LAC sets (F30) over the 10 shape types (plus "none") with a target coverage of 90% or 95%. Report mean set size and coverage on held-out curves; a shortlist of size 1 is an accept, >1 is an abstain-with-contenders.
- Abstention should be per window, not only per curve: a composite curve can contain an easy feature and an ambiguous one. Produce (window, shape, set) triples.
- Because CRC and conformal sets assume exchangeability, curves drawn from a different generator or with covariate shift can break the guarantee. If synthetic and real curves differ, reweight or calibrate per domain, and report both.
- The AIC-based abstention rule (Q3) and the conformal rule answer different questions: AIC says "these models are indistinguishable given the likelihood"; conformal says "the shortlist contains the truth with 1−α probability". Use AIC to order, conformal to set the cut.

### Gaps
- No source found that applies conformal risk control to temporal window localization specifically; the closest are segmentation applications mentioned in F28.
- Finite-sample behavior of conformal sets at n≈10² calibration curves is not characterized in the sources found; expect wide sets and validate with repeated splits.

---

## Q5. Mixture-of-experts vs a single shared head in small-data regimes

### Takeaway
The positive MoE evidence is overwhelmingly from large-scale settings; routing collapse is a real, documented failure mode. In this project a shared convolutional trunk with per-shape lightweight heads is the safer default, and any hard routing should be replaced or heavily monitored.

### Cited Findings
31. Mixture of experts combines local expert models through a gating network, a design introduced in the 1990s. — [Jacobs, Jordan, Nowlan & Hinton, 1991, Neural Computation](https://doi.org/10.1162/neco.1991.3.1.79)
32. Sparsely-gated MoE uses noisy top-k gating and load balancing to keep experts utilized while adding capacity without proportional compute. — [Shazeer et al., 2017, ICLR, arXiv:1701.06538](https://arxiv.org/abs/1701.06538)
33. Switch Transformer routes each token to one expert and relies on an auxiliary load-balancing loss and capacity factor; it demonstrates large parameter counts at constant per-token compute. — [Fedus, Zoph & Shazeer, 2022, JMLR, arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
34. Without load balancing, the router learns to send nearly all tokens to one or two popular experts, i.e., routing collapse. — [Raghunathan, CMU 15-780 lecture notes](https://cs.cmu.edu/~aditirag/teaching/15780S26_files/Lecture19.pdf)
35. Expert-choice routing lets experts select their top-k tokens, making load balance hold by construction rather than by an auxiliary loss. — [Zhou et al., 2022, arXiv:2202.09368](https://arxiv.org/abs/2202.09368)
36. Soft MoE performs fully differentiable routing through weighted averages of tokens into expert slots, avoiding discrete assignment and token dropping. — [Puigcerver et al., 2023, arXiv:2308.00951](https://arxiv.org/abs/2308.00951)

### Inferences
- With 10 shape types and a small curve budget, a hard top-1 router divides the data by 10; each expert then sees ~10% of an already small dataset. The variance cost is likely to exceed any specialization benefit. A shared trunk + 10 small heads gives the same output structure with 10× the data per shared feature extractor.
- If an MoE is kept, prefer soft routing (F36) or expert-choice (F35), add a load-balancing term (F33), and log per-expert assignment entropy and gradient norms. Collapse shows up as entropy near zero and dead experts.
- "Decoupled experts" can be implemented safely as shared trunk + expert-specific adapters (low-rank or small MLP), then measure whether the adapters diverge. Full decoupling should require evidence that experts specialize.

### Gaps
- I found no reliable head-to-head study of MoE vs a dense shared model at n≲10³ samples in any domain; the "MoE helps" evidence is from large-scale language/vision (F32, F33) and does not establish a small-data advantage.
- Routing-collapse literature is mostly for LLMs; expert collapse in tiny tabular/1-D settings is plausible but undocumented in the sources found.

---

## Q6. Benchmarks and tasks closest to "feature inside a composite curve"

### Takeaway
Weakly labeled sound event detection (DCASE Task 4) is the closest public task; THUMOS14/ActivityNet are closest for multiple variable-length instances per input; 1-D change-point detection and physiological segmentation cover the boundary-tagging view. No existing benchmark matches composite parametric curves, so a synthetic benchmark is warranted.

### Cited Findings
37. DCASE Task 4 is large-scale weakly labeled SED in domestic environments, with real recordings and synthetic strongly labeled soundscapes, and has run for many years. — [DCASE 2023 Task 4](https://dcase.community/challenge2023/task-sound-event-detection-with-weak-labels-and-synthetic-soundscapes); [DCASE 2019 results](https://dcase.community/challenge2019/task-sound-event-detection-in-domestic-environments-results)
38. THUMOS14 and ActivityNet are the standard temporal action localization benchmarks: untrimmed videos with multiple variable-duration actions, scored by mAP at IoU thresholds. — [Zhang et al., 2022, ECCV, arXiv:2202.07925](https://arxiv.org/abs/2202.07925)
39. Polyphonic SED evaluation is threshold-independent via PSDS, and challenge systems report PSDS1/PSDS2. — [DCASE 2022 technical report, Xiao et al.](https://dcase.community/documents/challenge2022/technical_reports/DCASE2022_Xiao_109_t4.pdf)
40. Offline change-point detection methods (kernel, likelihood, graph-based) formalize the "where does the regime change" problem in 1-D signals, including physiological and other nonstationary series. — [Truong, Oudre & Vayatis, 2020, Signal Processing, arXiv:1801.00729](https://arxiv.org/abs/1801.00729)

### Inferences
- The project's "feature inside a composite curve" is structurally a polyphonic SED problem with parametric objects: multiple overlapping events, variable duration, weak or soft labels. DCASE conventions (event-based F1 with collar, PSDS) transfer almost directly.
- For a synthetic benchmark, control the factors that matter: number of features per curve (1–5), overlap fraction, window-length distribution, amplitude/noise, and label noise. Report window recall @ IoU 0.5, boundary MAE, shortlist coverage, set size, risk–coverage AUC, and expert-utilization entropy.
- Physiological waveform segmentation (ECG delineation, sleep staging) is the best analogue for per-sample tagging, but no specific benchmark paper was verified in this pass; change-point detection (F40) provides the formal vocabulary.

### Gaps
- No public benchmark of parametric-model-comparison-labeled composite curves was found; closest analogues are audio/video.
- A verified citation for physiological waveform segmentation benchmarks was not found; the claim that 1-D U-Net/TCN are standard there is from general knowledge, not a cited source.

---

## What this changes for the project

Ranked by expected value. Each proposal names a concrete test.

**P1 (highest) — Make dense window tagging the primary localization output, pretrained on free synthetic windows.**
Train a dilated TCN (kernel 3, dilations 1–32, ~4 residual blocks) or a 3-level 1-D U-Net over the 64 samples, with per-sample 10-class + background logits. Extract windows by thresholding + minimum duration + connected components, which handles several features per curve naturally. Pretrain with exact generator windows (BCE/focal loss), then finetune with attention-MIL on curve-level labels. Test: window recall @ IoU 0.5 on held-out composite curves with 1, 2 and 3 features, versus a CAM-thresholding baseline. Evidence: F1–F3, F9–F11, F14, F16.

**P2 (high) — Risk-controlled accept/abstain and contender sets.**
On a held-out calibration split, use conformal risk control to pick the accept threshold for E[wrong-window rate] ≤ α (e.g., 0.05), and LAC conformal sets for the contender shortlist at 90/95% coverage. Report risk–coverage curves, coverage, and mean set size. Test: does the CRC threshold hold its risk on a fresh split, and what is the set size at 95% coverage? Evidence: F24–F30.

**P3 (medium–high) — Distill the AICc labeler into the identifiability head and calibrate it.**
Use L = T²·KL(Akaike weights^T || student^T) + λ·CE(generator label), tune T and λ on validation, temperature-scale the final head, and report ECE/NLL/Brier. Keep the simple abstain rules (ΔAICc < 2 or top weight < 0.7) as baselines against P2. Test: NLL and ECE versus a CE-only head; shortlist recall at fixed set size. Evidence: F18–F23.

**P4 (medium) — Replace hard top-1 MoE with a shared trunk plus per-shape heads.**
At a fixed parameter budget, compare (a) top-1 hard routing with load balancing, (b) soft routing, (c) shared trunk + 10 small heads. Log expert assignment entropy and per-expert accuracy. Test: per-class accuracy and utilization entropy at three data fractions; the shared-trunk variant should win at low data if the variance argument is right. Evidence: F31–F36.

**P5 (medium) — Add a boundary-regression and quality head only after dense recall is high.**
Per candidate window, regress start/end offsets and an IoU-quality score (GIoU or L1 + BCE), then NMS. Train on matched windows only. Test: boundary MAE and mAP@IoU 0.5:0.95 with and without the head at fixed recall. Evidence: F5–F7.

**P6 (medium, foundational) — Build a controlled synthetic composite-curve benchmark before more modeling.**
A generator with knobs (features per curve, overlap, duration distribution, noise, label noise, weak vs strong labels) and the metric suite in Q6. Test: rank P1–P5 on it, with paired seeds and confidence intervals. Evidence: F37–F40.

---

## Questions the owner should ask

1. Are exact window labels free from the generator? If yes, weak-label machinery is only for real or parametric-labeled curves, and P1's pretraining stage is nearly free.
2. What is the downstream cost asymmetry between a false accept and a miss (one Radau fit vs a wrong ODE conclusion)? That asymmetry sets α in P2.
3. Is a "feature" a contiguous segment, a superposition, or both? Overlap determines whether MIL bags have multiple positive instances and whether NMS is valid.
4. What is the shortest feature in samples at 64-point resolution, and does the median-filter/min-duration post-processing ever delete it?
5. How many curves per shape type are available? Fewer than ~100 per expert makes hard MoE hard to justify.
6. Can the AICc labeler's candidate set ever exclude the true shape? If yes, no shortlist method can achieve coverage, and the candidate set must be fixed first.
7. Is abstention per curve, per window, or per contender? The answer changes the risk definition in P2.
8. What is the cost of a larger contender shortlist downstream (one Radau+AICc fit per contender)? That sets the target set size.
9. Are the 14 context scalars available at inference for localization, or only for whole-curve classification? If available, they are duration/count priors.
10. Will localization be judged by IoU against generator windows or by downstream ODE fit success? Optimize the metric you will actually report.
11. Is there distribution shift between synthetic and real curves? Conformal guarantees need exchangeability; per-domain calibration may be required.
12. Do you need to find several features per curve simultaneously, or can the milestone start with one? A one-feature assumption halves the MIL complexity and should be the first ablation.
