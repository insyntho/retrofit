# Feature discovery in curve models 05: Synthetic curricula and teacher-generated supervision

**Scope and method.** This note surveys curriculum ordering vs rehearsal, clean-first vs noisy-from-day-one, hard-negative mining, composite-positive sampling and target representations, distillation from noisy/comparison-based teachers, and shortcut detection. It is built from web searches over primary papers and surveys; where the retrieved page did not expose author names I cite title/venue/year rather than guess. No source studies 1-D parametric curve windows with soft Akaike targets directly, so most transfers below are analogies from image, audio or NLP work. I mark which claims are direct evidence and which are my inferences.

**The distinction that drives most of the recommendations.** “Noisy curves” here are *input* noise: dots are sampled from a noisy curve and the labeler then labels that noisy curve. This is not *label* noise (a correct input with a corrupted target). Most curriculum-with-noise literature concerns label noise. The closest literature for input noise is domain randomization / data augmentation, and it argues for training on the full variability from day one.

---

## 1. Curriculum vs rehearsal vs training on the full distribution

**F1.** Bengio et al. formalized curriculum learning and tested it on shape classification: a two-stage curriculum (BasicShapes, then GeomShapes) gave better GeomShapes test error than training only on GeomShapes, and also better than training on the union of both sets. Training only on BasicShapes was poor. So an easy warm-up changed which minimum was found, but easy data alone was not sufficient. [Bengio et al. 2009, ICML](https://dl.acm.org/doi/10.1145/1553374.1553380)

**F2.** Hacohen & Weinshall trained more than 22,000 models across CIFAR-10/100 and FOOD-101 and found curricula gave only marginal benefit on standard benchmarks; randomly ordered samples performed as well or better, suggesting any gain was mostly from the dynamic training-set size (pacing), not the ordering. [Hacohen & Weinshall 2021, ICLR](https://arxiv.org/abs/2012.03107)

**F3.** The same study found curriculum (but not anti-curriculum) did help with a limited training-time budget and with noisy labels. Under label noise, the best pacing functions were step/exponential schedules that effectively ignored noisy data during training. That is a warning: part of the “curriculum helps with noise” result is really noise *filtering*. [Hacohen & Weinshall 2021, ICLR](https://arxiv.org/abs/2012.03107)

**F4.** A curriculum survey summarizes the empirical evidence as: predefined curricula help more with smaller models and limited training sets; they are highly sensitive to the difficulty measure and to hyperparameters such as learning rate; transfer-teacher curricula were the most robust; and the advantage is larger on difficult tasks. For predefined schedules, continuous root-*p* pacing outperformed discrete baby-step and one-pass schedules in the surveyed comparisons. [Wang, Chen & Zhu 2022, IEEE TPAMI](https://arxiv.org/abs/2010.13166)

**F5.** The other major survey concludes that most curriculum conclusions are not universal and that there is still no systematic comparison across curriculum families; choosing one depends on how much prior knowledge of the task is available. [Soviany et al. 2022, IJCV](https://doi.org/10.1007/s11263-022-01611-x)

**F6.** Data-based curricula for BERT and T5 (text classification, masked LM, translation) showed no benefit: complexity-ordered sampling was inferior to the baseline and random sampling matched or beat it. The authors call data-based curriculum learning “a gamble with very low odds” until its information-theoretic basis is better understood. [“Do Data-based Curricula Work?”, ACL Insights 2022](https://doi.org/10.18653/v1/2022.insights-1.16)

**F7.** Networks already follow an implicit curriculum: they fit simple, generalizable patterns first and memorize noisy examples only later, and this ordering is consistent across architectures. An explicit easy-first curriculum partly duplicates dynamics that happen anyway. [Arpit et al. 2017, ICML](https://arxiv.org/abs/1706.05394)

**F8.** CurriculumNet trained on web images in three stages, clean → noisy → highly noisy, with loss weights 1 / 0.5 / 0.5. The final highly-noisy stage improved generalization and acted as regularization rather than hurting, which is evidence for *ending* on the noisy distribution, not on clean data. [Guo et al. 2018, ECCV](https://openaccess.thecvf.com/content_ECCV_2018/papers/Sheng_Guo_CurriculumNet_Learning_from_ECCV_2018_paper.pdf)

**Reading of the evidence (inference).** A three-stage ideal → clean-reconstruction → noisy curriculum is only weakly justified. The literature supports (a) a *short* easy warm-up, (b) continuous pacing rather than discrete stages, and (c) a long final phase on the target distribution. Nothing supports a distinct “clean reconstruction” stage, and ending on clean data contradicts F8. Rehearsal (keeping noisy examples in every phase) is the safer default. Because this project has a small model and small data, F4 predicts curricula are most likely to help here, but F2/F6 predict the effect will be small and seed-sensitive, so the schedule must be an ablation, not an assumption.

**Gap.** I found no study of curriculum vs rehearsal for 1-D curve regression or for soft comparison-based labels; the transfer is by analogy.

---

## 2. Clean first vs noisy from day one

**F9.** Domain randomization trained a detector only on simulated images with randomized textures, lighting and camera, and it localized real objects to 1.5 cm. Texture diversity was critical (large error increase below ~1,000 textures), and with ~50,000 samples random initialization matched pretrained weights. When the “noise” is the deployment distribution, training on it from day one is the winning strategy. [Tobin et al. 2017, IROS](https://arxiv.org/abs/1703.06907)

**F10.** CurriculumNet’s clean-first staging was designed for *wrong* labels, and its noisy subsets are treated as possibly mislabeled and down-weighted. It is therefore not evidence that clean-first helps when “noise” is correct-but-harder input. [Guo et al. 2018, ECCV](https://openaccess.thecvf.com/content_ECCV_2018/papers/Sheng_Guo_CurriculumNet_Learning_from_ECCV_2018_paper.pdf)

**F11.** The mechanism behind curriculum gains under label noise is the memorization effect: networks fit clean samples early, which lets a method separate clean from corrupted data before the corrupted ones are memorized. [Arpit et al. 2017, ICML](https://arxiv.org/abs/1706.05394); [Hacohen & Weinshall 2021, ICLR](https://arxiv.org/abs/2012.03107)

**F12.** Knowledge distillation under corrupted labels still improved generalization, and the improvement grew with the corruption rate, so noisy supervision can act as a regularizer rather than only as harm. [“Noise as a Resource for Learning in Knowledge Distillation”, WACV 2021](https://doi.org/10.1109/wacv48630.2021.00317)

**Reading of the evidence (inference).** The documented 83% (clean-only) vs 87% (noisy from day one) result is exactly what domain randomization predicts, and it is the more trustworthy comparison because the noisy set is closer to the test distribution. Clean-first should be tested as a *brief warm-up* (e.g. 5–10% of steps), never as a long phase, and always with noisy rehearsal. I would also treat the 4-point gap cautiously until it is repeated over several seeds with matched step budgets.

**Gap.** No source directly compares clean-first vs noisy-first for noisy *inputs* with correct labels in a small 1-D model; the domain-randomization analogy is strong but indirect.

---

## 3. Hard negatives from confusable families

**F13.** In contrastive instance discrimination, the hardest 5% of negatives were both necessary and sufficient for downstream accuracy, the easiest 95% were unnecessary and insufficient, and the very hardest 0.1% were unnecessary and sometimes detrimental. Hardness matters, but only within a band. [Robinson et al. 2020, arXiv](https://arxiv.org/abs/2010.06682)

**F14.** A review of negative sampling reports that hard negatives give larger gradients and faster convergence, but hardness is itself a hyperparameter, hard samples are more likely to be false negatives, and blindly seeking harder negatives can degrade performance. [“Negative Sampling for Contrastive Representation Learning: A Review”, 2022, arXiv](https://arxiv.org/abs/2206.00212)

**F15.** FALCON finds the optimal hardness range is anchor-specific and evolves during training; aggressive high-similarity mining substantially raises the false-negative rate, especially for complex anchors and early in training, which argues for adaptive rather than fixed hardness thresholds. [FALCON, 2025, arXiv](https://arxiv.org/abs/2505.11192)

**F16.** A controlled study of multimodal embedding training found that upweighting high-similarity negatives *degrades* performance because similarity measures difficulty, not label reliability. The best result came from jointly filtering false negatives, mining informative hard negatives, and constructing hard batches; no single intervention was consistently sufficient. [“What Really Works for Universal Multimodal Embeddings?”, 2026, arXiv](https://arxiv.org/abs/2610.15035)

**F17.** In retrieval, naïvely generated hard negatives created source-dependent shortcuts: the model learned to tell negatives apart by their *origin* rather than by relevance, producing gradient drift even after the negatives stopped contributing to the loss. [“When Hard Negatives Hurt”, 2026, ACM](https://dl.acm.org/doi/pdf/10.1145/3770855.3818118)

**F18.** Online hard example mining (selecting high-loss examples within each batch) improved object detection, showing that online difficulty selection can be effective when the candidate pool is clean. [Shrivastava et al. 2016, CVPR](https://arxiv.org/abs/1604.03540)

**Reading of the evidence (inference).** Mining hard negatives from confusable parametric families should help the student separate families, but only with three safeguards: (i) a hardness cap excluding the extreme tail, (ii) a false-negative check, and (iii) continued easy negatives. In this project the labeler’s “underdetermined” verdict is a natural false-negative filter: if the labeler cannot decide between two families for a window, do not use that pair as a hard negative. Monitor whether the mixture-of-experts router starts specializing by family; that would be the F17 shortcut in this setting.

**Gap.** Hard-negative evidence is overwhelmingly from contrastive representation learning, not from supervised mixture classification with soft targets; the optimal hardness band for this task is unknown and must be calibrated empirically.

---

## 4. Composite curves and target representation

**F19.** Keysers et al. define *atoms* (primitive elements) and *compounds* (combinations of atoms), and argue that an ideal compositionality experiment holds atom distributions similar between train and test while making compound distributions as different as possible. On CFQ, models scored above 95% on random splits but below 20% on maximum-compound-divergence splits, with a strong negative correlation between compound divergence and accuracy. [Keysers et al. 2020, ICLR](https://arxiv.org/abs/1912.09713)

**F20.** Sampling a structurally diverse synthetic training set by maximizing entropy over atoms and compounds (CMaxEnt/UAT) from a large pool reached compositional accuracy with 5K examples where uniform sampling needed about 1M, a 200× data-efficiency gain, while keeping comparable i.i.d. accuracy. [“Finding needles in a haystack”, EMNLP 2021](https://arxiv.org/abs/2109.02575)

**F21.** For polyphonic sound event detection with strong labels, the standard formulation is per-frame multi-label classification over a context window: each frame gets a binary vector over event classes, and overlapping events are represented by multiple non-zero entries. [Cakır et al. 2017, IEEE/ACM TASLP](https://arxiv.org/abs/1702.06286)

**F22.** With only weak clip-level labels, SED is trained as multiple-instance learning with temporal pooling (max, mean, linear-softmax or attention); adaptive pooling operators nearly matched models trained with strong frame-level annotations for tagging. [McFee et al. 2018, IEEE/ACM TASLP](https://par.nsf.gov/servlets/purl/10074710)

**F23.** Time–frequency segmentation trained on weak labels with global weighted rank pooling produced frame-level masks and outperformed a fully connected baseline on tagging, frame-wise SED and event-wise SED. [Kong et al. 2019, IEEE TASLP](https://doi.org/10.1109/taslp.2019.2895254)

**Reading of the evidence (inference).** For composite curves, define atoms as the embedded feature types (and the parametric family), and compounds as the co-occurring feature sets. Sample training composites by maximizing compound entropy rather than uniformly, and build an evaluation split with *low atom divergence and high compound divergence*; that split is the cleanest available test of whether the model learned features rather than generator quirks (see §6). For targets: a per-window multi-label vector (feature presence × soft type/AIC weight) is the strong-label analogue of F21; a per-position heatmap is the localization analogue and is shift-equivariant, which matters for framing; a window list is compact but loses position. My recommendation is a hybrid: heatmap of feature presence as an auxiliary head, plus per-window multi-label soft targets as the main head. If only composite-level labels exist, use MIL pooling as in F22–F23 and read out heatmaps at inference.

**Gap.** No source compares multi-label, heatmap and window-list targets for a 1-D curve model; the evidence is from audio SED and synthetic language compositionality.

---

## 5. Distillation from a noisy or comparison-based teacher

**F24.** Hinton et al. introduced soft-target distillation: the teacher’s probability vector carries “dark knowledge” about relative class similarities and acts as a regularizer, with temperature controlling softness. [Hinton et al. 2015, arXiv](https://arxiv.org/abs/1503.02531)

**F25.** Modern neural networks are poorly calibrated and systematically overconfident; temperature scaling is a simple post-hoc fix that often outperforms more complex calibration methods. [Guo et al. 2017, ICML](https://arxiv.org/abs/1706.04599)

**F26.** Under a noisy teacher, KL with small temperature (label matching) beat logit matching (high temperature or MSE), and a small temperature such as τ=0.5 mitigated label noise; extreme logit matching transferred the teacher’s overconfidence on wrong predictions. [Oh et al. 2021, IJCAI](https://ijcai.org/proceedings/2021/0362.pdf)

**F27.** Teacher quality strongly affects distillation; with bad speech-recognition teachers, sequence-level full-sum distillation was more robust than soft distillation. [“Robust Knowledge Distillation from RNN-T Models With Noisy Training Labels Using Full-Sum Loss”, 2023, arXiv](https://arxiv.org/abs/2303.05958)

**F28.** Students can inherently denoise teacher labels: mid-training, student predictions can be more accurate than the teacher labels they are trained on because the student converges to cleaner labels first; selective distillation on converged labels improved over full-data KD. [“Student as an Inherent Denoiser of Noisy Teacher”, 2023, arXiv](https://arxiv.org/abs/2312.10185)

**F29.** Rectifying teacher predictions with ground truth (label revision) and selecting which samples to distill reduced the harm of erroneous teacher supervision. [“Improve Knowledge Distillation via Label Revision and Data Selection”, 2024, arXiv](https://arxiv.org/abs/2404.03693)

**F30.** Robust distillation can replace KL with a power-divergence loss that adaptively downweights unreliable teacher output while preserving informative logit relationships. [REDistill, 2026, arXiv](https://arxiv.org/abs/2602.04677)

**F31.** A study of response-based KD found higher-confidence teachers distill better, but also that teacher-misclassified training samples should be kept: some teacher decision boundaries help the student generalize, so filtering every teacher error is wrong. [“Exploring the Knowledge Transferred by Response-Based Teacher-Student Distillation”, 2023](https://cse.buffalo.edu/~jsyuan/papers/2023/mmfp2061-song.pdf)

**F32.** Akaike weights normalize exp(−ΔAIC/2) across the candidate set, so they are relative evidence weights *within that set*, not calibrated probabilities that a model is correct, and they depend on which models were compared. [Burnham & Anderson 2002, Springer](https://doi.org/10.1007/b97636)

**Reading of the evidence (inference).** The labeler is a comparison-based teacher that emits soft Akaike targets plus a 3-way verdict. Treat the AIC weights as preference strengths within the candidate set, not as calibrated class probabilities (F32), and calibrate them before distillation (F25). A defensible recipe: temperature-scale the teacher on held-out windows; distill with small-temperature KL to a target built from verdict + AIC weights while keeping a hard-label anchor (F26); select samples where the labeler is stable across dot resamples and across candidate model sets (F28–F29); keep some teacher errors near decision boundaries rather than filtering all of them (F31); and gate “underdetermined” windows (abstain or high-entropy target) instead of distilling them as uniform. Avoid self-training loops where the student relabels its own data, because F28’s denoising effect can also become confirmation bias if the teacher is updated from the student.

**Gap.** I found no study of distillation from an AIC-weight comparison teacher; the mapping from AIC weights to a soft classification target is an open design choice.

---

## 6. Shortcut learning and tests that the concept, not the generator, was learned

**F33.** Geirhos et al. define shortcuts as decision rules that solve i.i.d. test data but fail out-of-distribution, arising from dataset biases and from discriminative learning picking any sufficient feature. Detecting them requires OOD tests with a well-defined intended solution, not just higher i.i.d. accuracy. [Geirhos et al. 2020, Nature Machine Intelligence](https://arxiv.org/abs/2004.07780)

**F34.** In their toy star/moon example, a network learned object *location* rather than shape because location was correlated with class in training; randomizing location at test time reduced accuracy to chance. This is the template for a cue-conflict test. [Geirhos et al. 2020, Nature Machine Intelligence](https://arxiv.org/abs/2004.07780)

**F35.** Neural networks exhibit simplicity bias: they prefer simpler features even when a more complex feature is more predictive, which can cause systematic failure on the feature that actually defines the concept. [Shah et al. 2020, NeurIPS](https://arxiv.org/abs/2006.07710)

**F36.** CheckList proposes behavioral tests in three families — minimum functionality, invariance, and directional expectation — instead of a single i.i.d. accuracy number, with task-specific test cases written by the practitioner. [Ribeiro et al. 2020, ACL](https://arxiv.org/abs/2005.04118)

**F37.** Compound-divergence splits (F19) are a controlled OOD test for compositional structure: same atoms, different compounds. A large gap between random-split and compound-split accuracy is direct evidence that the model depends on co-occurrence rather than on the atom/feature. [Keysers et al. 2020, ICLR](https://arxiv.org/abs/1912.09713)

**F38.** Sparse mixture-of-experts routers can collapse onto a few experts without auxiliary load balancing, so expert utilization must be monitored rather than assumed. [Shazeer et al. 2017, ICLR](https://arxiv.org/abs/1701.06538)

**F39.** Hard-negative construction can teach a model to identify the *provenance* of examples rather than the intended property (F17); the same risk applies to synthetic composites if every composite containing feature X is generated by one template or one family. [“When Hard Negatives Hurt”, 2026, ACM](https://dl.acm.org/doi/pdf/10.1145/3770855.3818118)

**Reading of the evidence (inference).** A practical test battery for this project, each test requiring only existing pipeline changes:

1. **Family holdout.** Train without parametric family *F*, test on *F*. A large drop means the model uses family-specific quirks rather than the embedded feature.
2. **Cue conflict.** Render the same embedded feature with two different families, amplitudes or noise levels. The prediction should follow the feature, not the family. Report “concept accuracy” alongside standard accuracy.
3. **Counterfactual dot resampling.** Same underlying curve, different dot sets. Measure prediction variance; high variance means the model is sensitive to dot placement rather than curve shape.
4. **Window-shift equivariance.** Shift the window by *k*; a heatmap head should shift by *k*, a window list should move correspondingly. Non-equivariant behavior indicates position/framing shortcuts.
5. **Label randomization within family.** Shuffle targets within a family. Above-chance accuracy means family identity leaks.
6. **Expert-usage analysis.** Mutual information between router assignment and family vs feature. A family-specialized MoE is the F17/F39 shortcut.
7. **Probe-vs-decision gap.** Train a linear probe for the embedded feature on frozen embeddings; if the probe succeeds while the model’s decisions ignore the feature, the model has the information but uses a different rule.
8. **Feature ablation.** Remove the engineered features; if accuracy is unchanged, they were not used. Adding them without gain suggests the bottleneck is labels or framing, not representation.

**Gap.** No source provides a validated shortcut battery for 1-D curve models; the tests above are adaptations of F33–F37 and need to be calibrated on this pipeline.

---

## What this changes for the project

Ranked by expected value. All are designed to run with the existing generator, labeler and CNN-MoE, and all assume data generation is cheap.

**P1. Replace the discrete three-stage curriculum with a continuous rehearsal ramp.**
Test four schedules at equal step budget and five seeds: (a) noisy from day one; (b) the current ideal → clean-reconstruction → noisy stages; (c) clean warm-up for 10% of steps, then noisy; (d) ramp: noisy probability rises continuously from 25% to 100% over the first 30% of steps, with 5–10% clean replay kept forever. Read out accuracy on held-out noisy curves, calibration (ECE), and accuracy split by dot count (6–9 vs 20–25).
*Success:* (d) beats (a) by more than 1 point with non-overlapping confidence intervals and beats (b); (c) reveals whether any warm-up helps at all.
*Why:* F1–F4, F8–F9; the literature supports a short warm-up and a long target phase, not a clean phase.

**P2. Build a compound-divergence evaluation split and an entropy-maximizing composite sampler.**
Define atoms = embedded feature types + parametric family; compounds = co-occurring feature sets. Generate a large composite pool, greedily select training composites to maximize atom+compound entropy subject to atom balance (CMaxEnt-style), and hold out a test set with low atom divergence and maximum compound divergence. Plot accuracy against compound divergence.
*Success:* held-out-compound accuracy tracks real-composite performance better than random-split accuracy, and models that ace the random split but fail the compound split are flagged before deployment.
*Why:* F19–F20, F37.

**P3. Run the shortcut battery (family holdout, cue conflict, dot-resample variance, expert-family MI).**
Add the four cheapest tests from §6 to the evaluation harness and report a “concept score” next to standard accuracy.
*Success:* concept-score gap under 5 points and expert–family mutual information near zero; any test that fails localizes the shortcut before more data is spent.
*Why:* F33–F38.

**P4. Ablate target representations: window multi-label vs heatmap vs MIL pooling.**
For composites, compare (i) per-window multi-label soft targets, (ii) per-position heatmap plus pooled window head, (iii) MIL pooling if only composite-level labels are available. Use identical data and compute.
*Success:* heatmap wins on window framing (IoU), multi-label wins on feature identity (F1), and the hybrid is best or tied on both; if MIL is within 2 points of strong labels, weak labeling is sufficient.
*Why:* F21–F23.

**P5. Calibrated, selective distillation from the labeler.**
Temperature-scale the Akaike targets on held-out windows; distill with small-τ KL plus a hard-verdict anchor; select windows where the labeler is stable across dot resamples and candidate model sets; gate “underdetermined” windows out of the loss (or give them a high-entropy target). Compare against hard-verdict cross-entropy and vanilla soft KD.
*Success:* student ECE improves by a clear margin with no accuracy drop; gated distillation beats un-gated; the gain is largest on 6–9-dot windows if those are label-limited.
*Why:* F24–F32.

**P6. Capped hard-negative mining from confusable families.**
For each anchor family, mine negatives from families the labeler most often confuses; exclude the top 0.1–1% hardest pairs and any pair whose verdict is “underdetermined”; keep a majority of easy negatives. Compare uniform, hard-only, hard+easy, and hard+easy with the cap.
*Success:* improves top-2 family confusion without hurting overall accuracy; the capped variant beats hard-only; router–family MI does not rise.
*Why:* F13–F18.

---

## Questions the owner should ask

1. Are “noisy curves” input noise or label noise? The answer changes which literature applies: domain randomization for input noise, curriculum/robust loss for label noise.
2. Does the labeler see the whole curve or only the window when producing Akaike weights and the verdict? Window-only labeling avoids context leakage but may be more underdetermined.
3. How stable are the Akaike weights across dot resamples and across candidate model sets? If they swing, the soft target is not yet a reliable teacher signal.
4. What fraction of 6–9-dot windows are labeled “underdetermined”? If it is large, accuracy in that regime is capped by label ambiguity, not model capacity.
5. Do the 83% vs 87% numbers come from multiple seeds with the same step budget and the same evaluation set? A 4-point difference from one run is not yet a finding.
6. Is the 3-way verdict used as a third class, as a gate on the loss, or only for evaluation? These imply different target designs.
7. Are windows labeled independently, and is the window stride/scale fixed? Independent labels with overlapping windows can contradict each other.
8. Do MoE experts specialize by parametric family? What load-balancing loss is used, and what is the expert-usage entropy?
9. Is the model invariant to dot order? Dot order is arbitrary in a curve, so any order sensitivity is a generator quirk.
10. Are inputs normalized for position and scale? Absolute position is the classic shortcut from F34.
11. Is evaluation on held-out seeds or held-out families? Only the latter tests whether the concept transfers.
12. What is the compute budget for a 4-schedule × 5-seed ablation? If it is small, P1 and P3 are the cheapest high-information experiments.
13. How are parametric families sampled? If complex families are under-represented, “hard” windows may really be rare-family windows.
14. Is there any test where a feature is embedded in a curve from a *different* family than the one it was trained with? That is the decisive cue-conflict test.
15. What does “invalid” mean — labeler failure or genuinely no valid curve? If it is labeler failure, those windows should be filtered rather than trained as a class.
