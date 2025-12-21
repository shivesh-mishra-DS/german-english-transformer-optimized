# 🚀 High-Performance German-to-English Transformer (Optimized)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Production%20Ready-success?style=for-the-badge)

> **"Efficiency is not an afterthought; it is an architectural choice."**

This project implements a **Sequence-to-Sequence Transformer** from scratch in PyTorch (without using `nn.Transformer` API) for German-to-English translation. 

The core focus was not just *training* a model, but **engineering it for efficiency**. Through a structured **ablation study** and **structural pruning**, I successfully reduced the model size by **30%** and improved inference latency by **26%** while maintaining translation quality.

---

## 📊 Key Performance Metrics

| Metric | Baseline Model | **Optimized Model (This Repo)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Parameters** | 17.5 Million | **12.2 Million** | 📉 **30.11% Smaller** |
| **Inference Latency** | ~35ms / sent | **~26ms / sent** | ⚡ **26.02% Faster** |
| **Validation Perplexity** | 14.10 | **13.73** | ✅ **Better Quality** |
| **Model Size (Disk)** | 160 MB | **116 MB** | 💾 **Lightweight** |

---

## 🧠 Technical Highlights

### 1. Custom Architecture Implementation
Unlike standard tutorials that use pre-built APIs, this model is built **component-by-component**:
* **Multi-Head Attention:** Manually implemented `Scaled Dot-Product Attention` to allow granular head pruning.
* **Positional Encoding:** Sinusoidal encodings to handle sequence order.
* **Feed-Forward Networks:** Custom dropout and normalization layers for stable training.

### 2. Efficiency Engineering (The Optimization)
I conducted a **Head Ablation Study** to identify "dead" or redundant attention heads.
* **Finding:** Many heads in the deeper layers were contributing <1% to the attention map.
* **Action:** Pruned **25% of attention heads** (8 → 6) and optimized the embedding dimension (`d_model` 256 → 192).
* **Result:** A massive drop in FLOPs (Floating Point Operations) required per inference.

### 3. Advanced Decoding
Implemented **Beam Search (Width=5)** to resolve long-range grammatical dependencies, ensuring the model generates coherent English sentences rather than just translating word-for-word.

---

## 📂 Project Structure

```bash
├── data/                   # IWSLT14 German-English dataset
├── best_transformer_d192_h6.pt  # Optimized Model Weights (116 MB)
├── train_transformer_iwslt.py   # Main training loop with validation
├── translate_beam.py            # Inference script with Beam Search
├── benchmark_speed.py           # Script to measure latency & FLOPs
├── data_preprocessing.py        # Tokenization & Vocabulary building
├── visualization_analysis.py    # Generates heatmaps & loss curves
├── requirements.txt             # Dependencies
└── FINAL_REPORT.md              # Detailed technical report of the experiment
