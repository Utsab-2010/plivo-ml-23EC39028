# Kokoro-82M Voice Cloning: Style Space Optimization

This document outlines the research plan, optimization strategies, and phased approach for the Kokoro-82M TTS voice cloning task.

---

## 🎯 Goal
Produce `voice.pt` (a 256-dimensional style tensor) that makes the frozen Kokoro-82M TTS model sound like the target speaker, optimized for:
1. **Speaker Similarity**: Maximizing cosine similarity with target speaker audio embeddings (via Resemblyzer).
2. **Intelligibility Gate**: Ensuring the Word Error Rate (WER) of synthesized speech remains under **25%** (ASR threshold).

---

## ⚠️ Core Research Challenges & Hypotheses

### 1. The Adversarial Similarity Trap
* **Problem**: Directly optimizing Resemblyzer similarity in raw 256-D space can lead to "adversarial" style vectors. The similarity model evaluates them as highly similar to the target, but human evaluation hears degraded, raspy audio that mangles words, failing the ASR intelligibility gate.
* **Hypothesis**: We must regularize the search to stay within the manifold of natural human voices.

### 2. The Voice Manifold Hypothesis
* **Problem**: The 54 stock voices represent known-good, highly intelligible points in the style space.
* **Hypothesis**: The space of natural human voices lies on a lower-dimensional submanifold of the 256-D style space. We can approximate this manifold by:
  * **Convex combinations** of top stock voices.
  * **Principal Component Analysis (PCA)** of the 54 stock voice tensors to restrict search to the top $D$ principal components.

---

## 🚀 Phased Implementation Plan

### Phase 1: Baseline & Setup (0 - 15 mins)
* Run `blend.py` to establish the baseline similarity using individual stock voices.
* Listen to the top-ranked stock voices alongside the target speaker recordings to qualitatively assess starting points.
* Set up cache directories to store target reference embeddings to avoid redundant computation.

### Phase 2: Convex Combination Search (15 - 45 mins)
* Select the top $K$ (e.g., $K = 5$ to $10$) stock voices that are most similar to the target.
* Search the simplex of weights $w$ (where $\sum w_i = 1$) to find the best linear blend.
* Since any convex combination of stock voices remains on the human voice manifold, this phase yields highly natural voices that are guaranteed to pass the ASR gate.
* **Algorithm**: Nelder-Mead, Bayesian Optimization, or Grid/Random search over the weights simplex.

### Phase 3: PCA-based Latent Space Search (45 - 80 mins)
* Fit PCA on all 54 stock voice tensors to project the 256-D space down to a lower-dimensional latent space (e.g., $D = 10, 16, 20$).
* Perform search (e.g., Covariance Matrix Adaptation Evolution Strategy - CMA-ES, or Genetic Algorithm) directly in the PCA coordinate space.
* Project the candidate vectors back to the full 256-D space for synthesis.
* This allows unconstrained search along the directions of maximum vocal variation while suppressing out-of-distribution noise.

### Phase 4: Local Perturbation & Regularized Fine-Tuning (80 - 100 mins)
* Start from the best candidate from Phase 2 or 3.
* Run local perturbation search (random walks or CMA-ES with small step size) in the full 256-D space.
* Integrate a **naturalness penalty** into the fitness function to prevent drifting into degraded audio:
  $$\text{Fitness} = \text{CosineSimilarity}(\text{candidate}, \text{target}) - \lambda \cdot \text{DistanceToManifold}(\text{candidate})$$
  Where $\text{DistanceToManifold}$ is the distance to the PCA reconstruction or the distance to the nearest stock voice.

### Phase 5: Evaluation & Reporting (100 - 120 mins)
* Synthesize unseen test sentences and qualitatively evaluate for:
  * Pronunciation clarity (WER check).
  * Timbre and prosody similarity.
* Export `voice.pt`.
* Write `RUNLOG.md` (detailing configuration, results, and audio observations) and `NOTES.md` (summary of conclusions and plateaus).

---

## 🧪 Fitness Function Design
To evaluate a candidate style vector:
1. Synthesize $M$ short sentences (to keep evaluation fast, caching intermediate synthesis where possible).
2. Extract speaker embeddings using Resemblyzer.
3. Compute cosine similarity against cached reference embeddings.
4. Apply penalty if the candidate style vector is too far from the stock voices or the PCA subspace.
