<div align="center">

# [ICCV'25 Oral] Variance-Based Pruning

[Uranik Berisha](https://scholar.google.com/citations?user=MsyKHDEAAAAJ&hl=de&oi=sra) &nbsp;•&nbsp; [Jens Mehnert](https://scholar.google.com/citations?user=HZ1Y4jgAAAAJ&hl=de&oi=sra) &nbsp;•&nbsp; [Alexandru Paul Condurache](https://scholar.google.com/citations?user=UTQb4jIAAAAJ&hl=de&oi=sra)

[![arXiv](https://img.shields.io/badge/arXiv-2507.12988-b31b1b.svg)](https://arxiv.org/abs/2507.12988)
[![ICCV 2025 Oral](https://img.shields.io/badge/ICCV%202025-Oral-blue)](https://openaccess.thecvf.com/content/ICCV2025/html/Berisha_Variance-Based_Pruning_for_Accelerating_and_Compressing_Trained_Networks_ICCV_2025_paper.html)

**This is the official PyTorch implementation of our paper "[Variance-Based Pruning for Accelerating and Compressing Trained Networks](https://arxiv.org/abs/2507.12988)"**

</div>

## Summary

<div align="center"><img src="variance-based-pruning.svg" width=1000px ></img></div>

Variance-Based Pruning is a simple structured one-shot pruning method for already trained vision backbones. The method measures the variance of intermediate MLP activations, removes neurons with low variance, and folds mean activation statistics back into the pruned network to preserve performance immediately after pruning.

In practice, this repository provides a compact pruning and fine-tuning pipeline for transformer-style vision models such as DeiT, ViT, Swin, and ConvNeXt. The workflow is designed to make post-training compression easy to reproduce: collect activation statistics, rank neurons, prune the selected channels, and recover the remaining accuracy with a short fine-tuning through knowledge distillation.

This project is intended as:

- A research baseline that can be directly built upon.
- An easy-to-implement benchmark for comparative pruning and compression work.

The core pruning logic is intentionally compact and centralized in `src/pruner.py`.

## Getting Started

### 1. Installation

Only dependencies used by this codebase are listed below:

- Python 3.8
- torch==2.1.2
- torchvision==0.16.2
- timm==1.0.8
- numpy==1.24.4
- tqdm==4.65.0

Install with:

```bash
pip install -r requirements.txt
```

### 2. Dataset Layout

The code expects an ImageFolder-style dataset:

```text
<data_path>/
  train/
    class_1/
    class_2/
    ...
  val/
    class_1/
    class_2/
    ...
```

### 3. Reproduce Results

The script supports loading timm models directly via `--model_timm` with `--pretrained`, and can also load local checkpoints via `--model_path`.

Base template:

```bash
python src/main.py \
  --model <DeiT|Swin|ConvNeXt|ViT> \
  --pretrained \
  --model_timm <timm_model_name> \
  --data_path <path_to_imagenet_like_dataset> \
  --batch_size 32 \
  --num_workers 4 \
  --seed 0 \
  --device cuda \
  --num_batches 0 \
  --percentage <pruning_ratio> \
  --knowledge_distillation
```

To reproduce the results in the paper use the following commands:

<details>
<summary>DeiT family commands</summary>

```bash
# DeiT-T-045-T
python src/main.py --model DeiT --pretrained --model_timm deit_tiny_patch16_224 --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.45 --knowledge_distillation

# DeiT-S-050-T
python src/main.py --model DeiT --pretrained --model_timm deit_small_patch16_224 --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.50 --knowledge_distillation

# DeiT-B-055-T
python src/main.py --model DeiT --pretrained --model_timm deit_base_patch16_224 --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.55 --knowledge_distillation

# DeiT-B-020-T
python src/main.py --model DeiT --pretrained --model_timm deit_base_patch16_224 --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.20 --knowledge_distillation
```

</details>

<details>
<summary>Swin family commands</summary>

```bash
# Swin-T-045-T
python src/main.py --model Swin --pretrained --model_timm swin_tiny_patch4_window7_224 --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.45 --knowledge_distillation

# Swin-S-050-T
python src/main.py --model Swin --pretrained --model_timm swin_small_patch4_window7_224 --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.50 --knowledge_distillation

# Swin-B-055-T
python src/main.py --model Swin --pretrained --model_timm swin_base_patch4_window7_224 --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.55 --knowledge_distillation

# Swin-B-020-T
python src/main.py --model Swin --pretrained --model_timm swin_base_patch4_window7_224 --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.20 --knowledge_distillation
```

</details>

<details>
<summary>ConvNeXt family commands</summary>

```bash
# ConvNeXt-T-045-T
python src/main.py --model ConvNeXt --pretrained --model_timm convnext_tiny --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.45 --knowledge_distillation

# ConvNeXt-S-050-T
python src/main.py --model ConvNeXt --pretrained --model_timm convnext_small --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.50 --knowledge_distillation

# ConvNeXt-B-055-T
python src/main.py --model ConvNeXt --pretrained --model_timm convnext_base --data_path ../../datasets/ImageNet --batch_size 32 --num_workers 4 --device cuda --seed 0 --num_batches 0 --percentage 0.55 --knowledge_distillation
```

</details>

## Purpose of This Project

This software is a research prototype, developed solely for and published as part of the Variance-Based Pruning publication. It will neither be maintained nor monitored in any way. For questions, please contact us via email.

## License

This project is licensed under the GNU Affero General Public License v3.0.
See [LICENCE](LICENCE) for full terms.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{berisha2025variance,
	title     = {Variance-Based Pruning for Accelerating and Compressing Trained Networks},
	author    = {Berisha, Uranik and Mehnert, Jens and Condurache, Alexandru Paul},
	booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    year      = {2025}
}
```
