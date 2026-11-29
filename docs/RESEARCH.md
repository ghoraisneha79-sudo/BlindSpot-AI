# Research protocol

## Question

Can uncertainty indicators help identify predictions that warrant abstention under distribution shift? Test rather than assume that calibration or stochastic inference improves selective accuracy.

## Data and design

- CIFAR-10: fixed, seeded 40,000 training / 5,000 calibration / 5,000 threshold split of the 50,000 training images. Official test set stays held out. Training augmentation only: crop and horizontal flip. All images resized to 32×32, normalized with fixed CIFAR channel statistics.
- CIFAR-10-C: 15 standard corruption families, severity 1–5. Evaluate each independently against the official labels. The archive is 2.9 GB; checksum is verified before extraction. Interactive OpenCV transformations are separate from the official benchmark and not numerically equivalent.
- OOD: SVHN test (digits) and CIFAR-100 test (nearer semantic shift). Neither is used to tune the default energy threshold. OOD datasets are operational proxies, not an exhaustive definition of unknown inputs.
- Models: CIFAR-adapted ResNet-18, EfficientNet-B0 with first-layer stride 1, and a small custom ViT (6 layers, 192 hidden dimension, 3 heads, 4×4 patches). Random initialization, AdamW, cosine LR schedule, no external pretrained weights. For ensembles use independent seeds and same architecture. Data split stays fixed across seeds.

## Uncertainty and abstention

Temperature scaling minimizes cross-entropy on the calibration set: p = softmax(z/T). For MC dropout, enable dropout modules (and attention dropout in the ViT) while keeping normalization layers in evaluation mode. For ensembles, average independently trained member probabilities, each with its own temperature. The aggregate is not additionally calibrated. Predictive entropy H(p) = −Σ p log p, normalized by log(10); mutual information = H(mean p) − mean H(p), normalized likewise. Single-model MI is zero apart from numerical effects.

Energy = −T log Σ exp(z/T), with higher values treated as more OOD-like. Default cutoff is the 95th percentile of energy on the independent ID threshold split; it is not a 95% OOD detection guarantee. Energy is always calculated on the primary model's deterministic calibrated logits, even in MC/ensemble mode. Reject if chosen minimum confidence, maximum entropy, or energy cutoff is violated. Default confidence/entropy values (.65/.65) are illustrative policy choices, not optimized operating points.

## Metrics

Accuracy and macro-F1 on 10 classes; ECE with 15 equal-width bins; multiclass Brier score as mean sum of squared probability errors (range 0–2); confusion matrix; observed confidence versus bin accuracy; confidence-ranked risk/coverage and mean area under that empirical risk curve. This risk/coverage curve measures confidence ranking, not the three-threshold policy. AUROC and FPR95 with OOD as positive and high energy as positive. Latency is elapsed synchronized model inference per image averaged over batches, excluding data loading and attribution, with no explicit warm-up. Not a service latency benchmark.

## Experimental plan

1. Run single models, then MC dropout with 10 passes, then three independently trained members. Evaluate with identical test scope and hardware. Record seed, device, epoch count, and dependency versions.
2. Compare raw and temperature-scaled ECE (raw primary model vs selected method). Plot accuracy versus severity, reliability and risk/coverage. Inspect false acceptance and false rejection on labeled samples.
3. Repeat at least three seeds and report means and dispersion; aggregate across corruption families only after confirming full evaluation scope. Quantify threshold trade-offs on an independent validation set if deploying a policy. Do not tune using final test labels.
4. Report negative results and calibration failures. Do not claim that confidence equals accuracy or that an attribution identifies the true cause of a model error.

## References

- Krizhevsky, Learning Multiple Layers of Features from Tiny Images (2009), https://www.cs.toronto.edu/~kriz/cifar.html
- Hendrycks & Dietterich, Benchmarking Neural Network Robustness to Common Corruptions and Perturbations (ICLR 2019), https://doi.org/10.5281/zenodo.2535967
- Gal & Ghahramani, Dropout as a Bayesian Approximation (ICML 2016), https://arxiv.org/abs/1506.02142
- Lakshminarayanan et al., Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles (NeurIPS 2017), https://arxiv.org/abs/1612.01474
- Guo et al., On Calibration of Modern Neural Networks (ICML 2017), https://arxiv.org/abs/1706.04599
- Liu et al., Energy-based Out-of-distribution Detection (NeurIPS 2020), https://arxiv.org/abs/2010.03759
- Selvaraju et al., Grad-CAM (ICCV 2017), https://arxiv.org/abs/1610.02391

No measured benchmark results are available in this release.
