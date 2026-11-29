#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../backend"
for model in resnet18 efficientnet_b0 vit_tiny; do
  python -m blindspot.train --model "$model" --seed 42 --epochs "${EPOCHS:-30}" "$@"
  python -m blindspot.evaluate --checkpoint "checkpoints/$model-42.pt" --ood svhn cifar100
 done
