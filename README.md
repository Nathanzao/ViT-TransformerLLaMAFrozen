# Frozen LLaMA Layers in Vision Transformers

Early experiments for my undergraduate thesis (Computer Science, FCT/UNESP).
The goal is to check whether a frozen transformer block from LLaMA-7B can improve
a small Vision Transformer (DeiT-S/16) on CIFAR-100, as suggested by
Pang et al. (ICLR 2024) and Bai et al. (AAAI 2025).

## Setups

| Name         | Training                             | Inference      |
|--------------|--------------------------------------|----------------|
| `baseline`   | Pure ViT                             | Pure ViT       |
| `insert_end` | ViT + frozen LLaMA block             | ViT + LLaMA    |
| `auxiliary`  | (1 − λ) · L_main + λ · L_aux         | Pure ViT       |

All setups start from ImageNet pretrained weights and train for 30 epochs.

## Metrics

- Top-1 and top-5 accuracy
- GSNR (gradient coherence) for each ViT block
- Mutual-KNN similarity before and after the LLaMA block
- Inference parameters, throughput, training time and memory

## Usage

    python V1.py --baixar        # download weights and dataset
    python V1.py --teste_rapido  # quick sanity check
    python V1.py                 # train all setups and analyze

A GPU is required for training. LLaMA weights are not included in this repository
and are subject to their own license.

## References

- **Architecture:** [ziqipang/LM4VisualEncoding](https://github.com/ziqipang/LM4VisualEncoding), the official repository linked in Pang et al.'s paper.
- **Mutual-KNN:** [minyoungg/platonic-rep](https://github.com/minyoungg/platonic-rep)
- **GSNR:** based on Liu et al. (ICLR 2020), "Understanding Why Neural Networks Generalize Well Through GSNR of Parameters", computed per ViT block as in Bai et al. The implementation was written with AI assistance.

## Use of AI

I had stopped implementing `V1.py` shortly before December 2026, and asked an AI to
complete the missing parts based on what I had already written. These are in
`treinamento.py`, `gsnr.py`, `mutual_knn.py` and parts of `V1.py`.
I have reviewed it and already know I will need to change a few things, but it
is good enough for a first run on the cluster.

**Status:** work in progress, no results yet.
