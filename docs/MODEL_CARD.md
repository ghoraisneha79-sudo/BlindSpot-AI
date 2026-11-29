# Model card: BlindSpot AI

**Status:** training framework only. No released trained checkpoints or measured metrics. Populate this card after training.

| Field | Specification |
|---|---|
| Task | 10-class image classification and unreliable-prediction screening |
| Input | RGB image resized to 32×32 |
| Output | Class probabilities, confidence, entropy, MI, energy, accept/abstain |
| Architectures | CIFAR ResNet-18, EfficientNet-B0, custom small ViT |
| Training data | CIFAR-10 training split; separate calibration/threshold subsets |
| Evaluation | CIFAR-10 test, CIFAR-10-C, SVHN, CIFAR-100 |
| Intended use | Educational research and controlled local ML experiments |
| Prohibited intended use | Safety-critical decisions, real-world error guarantees, clinical or identity inference |
| Accuracy / ECE / OOD AUROC | Not measured |

Limitations: CIFAR-10 only contains ten object categories; resizing can discard meaningful content. Novel inputs may be assigned high confidence. Temperature scaling does not guarantee calibration under shift. MC dropout and ensembles are approximations, energy scores depend on checkpoint/temperature, and high entropy can occur on correct inputs. Grad-CAM and gradient-times-input patch saliency are model-dependent and non-causal. Dataset representativeness is limited. Record checkpoint hash, training configuration, dependency versions, hardware, exact data split and actual metrics before publishing a model.
