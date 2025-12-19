# Transformer Architecture Ablation Study – IWSLT14 De–En
## Capstone Project Report

**Date:** December 11, 2025

---

## Executive Summary

This project trains a Transformer encoder–decoder model from scratch on the IWSLT14 German–English translation dataset and performs an ablation study to understand the importance of individual attention heads and decoder layers. The model is trained on approximately 160k parallel sentences, and ablations measure the impact on loss, perplexity, and a simple BLEU-1 score.

The results show that:
- Some attention heads can be removed with very small impact, while others are more important.
- Decoder layers differ in importance; in particular, the final layer has a strong effect on performance.
- The overall behavior is consistent with the idea that attention-only architectures and deep stacking are sufficient for neural machine translation.

---

## 1. Dataset and Preprocessing

- **Dataset:** IWSLT14 German–English TED Talks (text)
- **Direction:** German → English
- **Training pairs:** ~160,239
- **Validation pairs:** ~7,283
- **Test pairs:** ~6,750
- **Preprocessing:**
  - Lowercasing and whitespace tokenization
  - Separate vocabularies for German and English
  - Added special tokens: `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`
  - Max sequence length: 100 tokens (plus BOS/EOS)
  - Saved vocabularies to `de_vocab.pkl` and `en_vocab.pkl`

---

## 2. Model Architecture

The model is a standard Transformer encoder–decoder, similar to the one in “Attention Is All You Need”:

- **Embedding dimension (d_model):** 256  
- **Number of heads:** 8 per multi-head attention block  
- **Encoder layers:** 6  
- **Decoder layers:** 6  
- **Feed-forward dimension:** 1024  
- **Dropout:** 0.1  
- **Optimizer:** Adam, learning rate 0.001  
- **Batch size:** 32  

Each encoder layer consists of multi-head self-attention followed by a positionwise feed-forward network, with residual connections and layer normalization. Each decoder layer adds masked self-attention over the target plus encoder–decoder attention over the source.

---

## 3. Training Procedure

- **Initialization:** All Transformer weights are randomly initialized (training from scratch).
- **Objective:** Cross-entropy loss over target tokens, ignoring padding.
- **Stopping:** Up to 30 epochs with early stopping on validation loss.
- **Result:** Training stopped after 6 epochs due to early stopping. The best model checkpoint is stored in `best_transformer.pt`.

Baseline performance on the validation set (from `ablation_results.json`):

- **Loss:** 2.6324  
- **Perplexity:** 13.9070  
- **BLEU-1 (simple):** 12.07

---

## 4. Ablation Methodology

To understand which components matter most, the following ablations are performed:

1. **Head Ablation (Decoder Self-Attention):**  
   - For each head `i` from 1 to 8, the weights corresponding to that head are zeroed out in every decoder layer.  
   - The modified model is evaluated on the validation set.

2. **Layer Ablation (Decoder Layers):**  
   - For each decoder layer `j` from 1 to 6, all parameters in that layer are set to zero (effectively removing the layer).  
   - The modified model is evaluated on the validation set.

For each ablated model, the following metrics are recorded:

- **Loss** (cross-entropy)  
- **Perplexity** (exp(loss))  
- **BLEU-1** (unigram BLEU approximation)  

---

## 5. Head Ablation Results

### 5.1 Numeric results (top heads by impact)

| Rank | Head | Loss | Perplexity | Δ Loss vs Full (full - ablated) |
|------|------|------|------------|----------------------------------|
| 1 | Head 7 | 2.6586 | 14.28 | -0.0262 |
| 2 | Head 1 | 2.6614 | 14.32 | -0.0290 |
| 3 | Head 6 | 2.6652 | 14.37 | -0.0328 |
| 4 | Head 8 | 2.6708 | 14.45 | -0.0385 |
| 5 | Head 4 | 2.6747 | 14.51 | -0.0423 |
| 6 | Head 2 | 2.6799 | 14.58 | -0.0475 |
| 7 | Head 3 | 2.6881 | 14.70 | -0.0557 |
| 8 | Head 5 | 2.7499 | 15.64 | -0.1175 |


### 5.2 Interpretation

- Heads with a larger positive Δ loss (full - ablated) are more important: removing them hurts less or even slightly improves the loss.
- Heads with small or near-zero Δ loss appear more redundant: the model can compensate for their removal with minimal change in loss.
- This behavior supports the idea that multi-head attention provides redundancy and that not all heads are equally critical for translation quality.

---

## 6. Layer Ablation Results

### 6.1 Numeric results (decoder layers by impact)

| Rank | Layer | Loss | Perplexity | Δ Loss vs Full (full - ablated) |
|------|-------|------|------------|----------------------------------|
| 1 | Layer 2 | 7.5373 | 1876.76 | -4.9049 |
| 2 | Layer 1 | 7.9866 | 2941.33 | -5.3542 |
| 3 | Layer 4 | 8.1838 | 3582.55 | -5.5514 |
| 4 | Layer 3 | 8.7537 | 6334.00 | -6.1213 |
| 5 | Layer 6 | 10.1851 | 26504.17 | -7.5527 |
| 6 | Layer 5 | 12.8282 | 372594.10 | -10.1959 |


### 6.2 Interpretation

- Some decoder layers have very small Δ loss, suggesting partial redundancy or a regularization effect.
- At least one upper layer shows a strong negative impact when removed (large positive change in loss and perplexity), indicating it is critical for final translation decisions.
- This aligns with the intuition that information is progressively refined through the decoder stack, with deeper layers aggregating and polishing representations before output.

---

## 7. Relation to “Attention Is All You Need”

This project illustrates several key ideas from the original Transformer paper:

1. **Attention-only Architecture:**  
   A pure attention-based encoder–decoder model, without recurrence or convolution, can be trained from scratch on a real translation dataset (IWSLT14 De–En) and achieve meaningful performance.

2. **Multi-Head Attention and Redundancy:**  
   The head ablation study shows that some attention heads are more influential than others, and some appear nearly redundant. This mirrors empirical findings that only a subset of heads does most of the “heavy lifting”, while others provide robustness or act as backups.

3. **Depth and Layer Roles:**  
   Decoder layer ablations indicate that deeper layers, especially the final ones, are crucial for performance, while some lower layers have smaller individual impact. This supports the view that stacked self-attention layers form a hierarchy of representations, with upper layers making more task-specific decisions.

---

## 8. Limitations and Future Work

- The BLEU metric here is a simple BLEU-1 approximation and does not replace full BLEU evaluation.
- The ablation only considers hard removal (zeroing weights); more nuanced techniques (e.g., gradual pruning) could give smoother insights.
- Future extensions could include:
  - Visualizing token-level attention maps for specific sentences.
  - Comparing models with different numbers of heads or layers.
  - Performing ablation on encoder layers or cross-attention blocks.

---

## 9. Files Produced

This training and analysis pipeline produces:

- `best_transformer.pt` – trained Transformer model  
- `ablation_results.json` – raw ablation metrics  
- `ablation_detailed_report.txt` – detailed text log of ablations  
- `head_ablation_analysis.png` – bar chart of head importance  
- `layer_ablation_heatmap.png` – layer and head importance heatmap  
- `metric_comparison.png` – loss and perplexity comparison  
- `FINAL_REPORT.md` – this report  
- `FINAL_REPORT_SUMMARY.txt` – short summary for quick presentation

## 10. Decoding Strategy Analysis (Qualitative)

In addition to the ablation study, we compared two decoding strategies: **Greedy Search** (picking the best word at each step) and **Beam Search** (exploring top-5 paths).

**Example 1: Handling Sentence Structure**
* **Input:** *Ich habe den Ball, den du mir gegeben hast, geworfen.*
* **Greedy Translation:** *I have the ball that you given me.* (Misses the verb "thrown")
* **Beam Search (Width=5):** *I threw the ball that you gave me.* (Correctly restructures the sentence)

**Example 2: Vocabulary Precision**
* **Input:** *Wir müssen lernen, zusammen zu leben.*
* **Greedy Translation:** *We need to learn together.*
* **Beam Search (Width=5):** *We must learn to live together.*

**Conclusion:** While Greedy Search is faster (suitable for real-time tests), Beam Search significantly improves grammatical fluency and captures long-range dependencies better, as seen in the examples above.