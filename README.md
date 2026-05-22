# Vision Transformers for Image Classification on CIFAR-10

## Overview

This project explores **Vision Transformers (ViT)** for image classification, implemented from scratch using PyTorch and PyTorch Lightning. Starting from the core idea introduced in [*An Image is Worth 16×16 Words*](https://arxiv.org/abs/2010.11929), the project builds a full ViT pipeline — from patch embedding and multi-head self-attention to a classification head — and benchmarks it on CIFAR-10. Beyond the standard ViT, two additional investigations are carried out: an ablation study on positional embeddings to measure their practical impact, and an exploration of MetaFormer variants (IdentityFormer and RandFormer) that replace the attention mechanism with simpler token mixers.

## Dataset

**CIFAR-10** — 60,000 color images at 32×32 resolution across 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. The dataset is split into 45,000 training, 5,000 validation, and 10,000 test images. Standard normalization is applied (per-channel mean subtraction and std division), and training images are augmented with random horizontal flips and random cropping.

## Methodology

### Part 1 — Vision Transformer (ViT)

Images are divided into non-overlapping patches (8×8), flattened, and linearly projected into a 128-dimensional embedding space. A learnable `[CLS]` token is prepended and learnable positional embeddings are added. The resulting sequence is passed through 6 Transformer encoder layers (8 attention heads, hidden dim 256) followed by a classification MLP head. The model is trained for 100 epochs using AdamW with a learning rate of 3e-4 and a multi-step LR scheduler.

### Part 2 — Positional Embedding Ablation

A modified ViT is trained with the positional embedding removed entirely to quantify how much spatial information the model relies on. Experiments are run with patch size 4 (producing 64-token sequences) to examine whether longer sequences amplify the effect of missing position information.

### Part 3 — MetaFormer Variants

Two alternative token-mixing strategies from the [MetaFormer](https://arxiv.org/abs/2210.13452) framework are implemented by replacing the self-attention block:

- **IdentityFormer** — replaces attention with an identity mapping, relying solely on the feed-forward network for learning.
- **RandFormer** — replaces attention with a random, non-learnable mixing matrix.

Both variants are trained under the same hyperparameter settings and compared against the original ViT.

## Results

| Model | Test Accuracy |
|---|---|
| Simple CNN (Project 01 baseline) | ~44% |
| Improved CNN (Project 01 baseline) | ~54% |
| **Vision Transformer (ViT)** | **~68%** |
| ViT without Positional Embeddings | Lower (accuracy drop observed) |
| IdentityFormer | Lower than ViT |
| RandFormer | Lower than ViT, higher than IdentityFormer |

The ViT significantly outperforms both CNN baselines from a prior project, achieving roughly 68% test accuracy on CIFAR-10 trained from scratch without any pretraining or heavy augmentation. Removing positional embeddings causes a measurable accuracy drop, confirming that the model does learn and depend on spatial structure rather than treating the image as a bag of patches. Among the MetaFormer variants, RandFormer outperforms IdentityFormer, but both fall short of the full attention-based ViT — validating that while the general MetaFormer architecture is surprisingly capable, self-attention remains the strongest token mixer for this task.

## Key Takeaways

- **ViTs work on small-scale data.** Even on 32×32 CIFAR-10 images with no pretraining, the ViT substantially outperforms simple and improved CNNs, demonstrating that the self-attention mechanism captures meaningful inter-patch relationships.
- **Positional embeddings matter.** Removing them degrades performance, proving the model actively uses spatial ordering and does not merely treat image patches as an unordered set.
- **Architecture > token mixer (to a point).** The MetaFormer experiments show that much of a Transformer's power comes from its overall structure (residual connections, normalization, feed-forward blocks), but attention still provides a clear edge over trivial mixing strategies.
- **Patch size is a key trade-off.** Smaller patches yield longer sequences with richer spatial detail but increase computational cost quadratically due to the attention mechanism.

## Tech Stack

- Python, PyTorch, PyTorch Lightning
- torchvision (CIFAR-10 loading and augmentation)
- TensorBoard (training visualization)
- NumPy, Matplotlib, Seaborn

## References

- Dosovitskiy et al., [*An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929) (ICLR 2021)
- Yu et al., [*MetaFormer Is Actually What You Need for Vision*](https://arxiv.org/abs/2210.13452) (2022)
- Chen et al., [*When Vision Transformers Outperform ResNets without Pretraining or Strong Data Augmentations*](https://arxiv.org/abs/2106.01548) (2021)
