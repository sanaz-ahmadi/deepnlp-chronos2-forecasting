# 📈 Chronos-2 Universal Forecasting: Rossmann Store Sales Evaluation

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)
![Chronos](https://img.shields.io/badge/Model-Chronos--2-orange)
![Course](https://img.shields.io/badge/Course-Deep_NLP-green)

This repository contains a rigorous empirical evaluation of **Chronos-2** (Amazon's pretrained time-series foundation model) applied to the Rossmann Store Sales dataset. It investigates the zero-shot performance of Chronos-2, specifically comparing its **univariate** forecasting capabilities against its **covariate-informed** (multivariate) capabilities in a real-world retail environment.

This project was developed for the **Deep Natural Language Processing** course (2025-2026) at Politecnico di Torino.

## 📖 Project Overview

Pretrained time-series models are shifting the paradigm from task-specific training to zero-shot inference. Based on the paper [*Chronos-2: From Univariate to Universal Forecasting* (Ansari et al., 2024)](https://arxiv.org/abs/2510.15821), this project evaluates whether the model's group-attention mechanism effectively exploits known dynamic covariates (e.g., Promotions, Holidays) to improve retail sales forecasts without fine-tuning.

### Key Features & Contributions
* **Zero-Shot Pipeline:** Implementation of the `chronos-forecasting` library for retail demand forecasting.
* **Rolling-Origin Backtesting:** A robust evaluation framework utilizing 3 distinct rolling origins across a subset of 30 deterministic, full-history stores.
* **Strict Data Integrity:** Bulletproof preprocessing that prevents data leakage, correctly aligns dynamic covariates (Promos, State Holidays, School Holidays), and catches silent mid-series gaps.
* **Rigorous Statistical Testing:** Evaluates performance using Weighted Quantile Loss (WQL) and employs a statistically sound, store-level aggregated **Wilcoxon signed-rank test** to ensure independent paired comparisons.

## 📊 Methodology Highlights

Unlike standard basic tutorials, this notebook emphasizes strict methodological soundness:
1. **Asymmetric Warm-up Prevention:** Hardware and Python object initializations are warmed up prior to benchmarking inference times.
2. **Degenerate Baseline Handling:** Strict checks to prevent baseline WQL calculations from silently falling back to median point forecasts.
3. **Statistical Independence:** Addresses within-store temporal correlations by aggregating rolling-origin errors prior to running significance tests, ensuring valid $p$-values.

## 🚀 Getting Started

### Prerequisites
* Python 3.10+
* A GPU-enabled environment (NVIDIA T4/A100 recommended) for optimal inference speed.

### Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/Chronos2-Rossmann-Evaluation.git](https://github.com/yourusername/Chronos2-Rossmann-Evaluation.git)
   cd Chronos2-Rossmann-Evaluation
