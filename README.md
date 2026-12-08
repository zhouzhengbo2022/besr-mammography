# Bilateral Evidence Selection and Reasoning for Mammography Vision–Language Models

**Zhengbo Zhou**, Dooman Arefan, and Shandong Wu  
University of Pittsburgh

[Paper](https://arxiv.org/abs/2611.25418) · [PDF](https://arxiv.org/pdf/2611.25418)

## Overview

**Same token budget, different evidence.** A token selector can keep a suspicious region while discarding the surrounding tissue or the corresponding region in the opposite breast. Those regions may look unimportant on their own but provide useful context for comparing the two breasts.

**Bilateral Evidence Selection and Reasoning (BESR)** pairs a target mammogram with a contralateral mammogram from the same exam and projection. The method selects visual tokens jointly from both images and trains the model to use the retained evidence for lesion characterization and diagnostic assessment.

## Method

1. **Bilateral evidence selection.** Match target tokens to nearby candidate regions in the contralateral image. Allocate a shared budget of **64, 128, or 256 visual tokens per pair** based on target coverage, local relevance, and the usefulness of retaining matched target–reference regions.
2. **Structured prediction.** Fine-tune Qwen2.5-VL-7B to predict lesion type, available lesion attributes, and a final assessment. Lesion annotations supervise token relevance during training and are **not required at inference**.
3. **Bilateral GRPO.** Freeze the visual pathway and update the decoder’s LoRA parameters. A correct, valid response receives a bounded bonus when the intact reference gives stronger support to the correct assessment than spatially shuffled controls. The comparison keeps the selected token positions and predicted attributes fixed. Shuffled controls are used only during training.

## Evaluation

- **Bilateral CBIS-DDSM** — Pathology-confirmed benign vs. malignant classification.
- **VinDr-Mammo** — Low-suspicion (BI-RADS 1–3) vs. high-suspicion (BI-RADS 4–5) classification. This is a BI-RADS assessment task, not a pathology-confirmed malignancy endpoint.

In the paper’s inference benchmark, a budget of **256 tokens per pair** reduced the average decoder visual input from **1,979 to 256 tokens**. Prefill latency fell from **183.16 ms to 40.50 ms (4.52× faster)**, while end-to-end latency fell from **1.780 s to 1.595 s**.

See the paper and supplement for dataset construction, baseline comparisons, training settings, and ablations.

## Citation

```bibtex
@misc{zhou2026besr,
  title         = {Bilateral Evidence Selection and Reasoning for Mammography Vision--Language Models},
  author        = {Zhou, Zhengbo and Arefan, Dooman and Wu, Shandong},
  year          = {2026},
  eprint        = {2611.25418},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.25418}
}
```
