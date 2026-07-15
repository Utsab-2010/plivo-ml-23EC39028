# Experiments & Codebase Directory Guide

This directory houses our custom testing scripts and acts as an analysis hub for the Kokoro-82M Voice Cloning project.

---

## 🔍 Part 1: Guide to `tts_handout/starter/` Scripts

These are the default scripts provided in the starter kit. Here is what each script does and how it functions under the hood:

### 1. `setup_env.py`
* **Purpose**: Sets up the Python environment by installing specific CPU-only versions of packages (like `torch>=2.4`, `numba`, `llvmlite`, `kokoro`, `resemblyzer`, `soundfile`, and a G2P spaCy model).
* **Role**: It verifies the installation and runs a quick synthesis smoke test to print a `READY` confirmation.
* **Key Command**:
  ```bash
  python setup_env.py --check
  ```

### 2. `synth.py`
* **Purpose**: Acts as an offline wrapper around the **Kokoro-82M** TTS model.
* **How it works**:
  * It initializes a `KPipeline` representing the American English ('a') language pipeline.
  * It maps a text string to a phoneme sequence, loads a `.pt` voice style tensor (shape `[510, 1, 256]`), and synthesizes the waveform.
  * **Critical Detail**: During forward inference, the model selects **only a single row** of the style tensor using the length of the phoneme sequence: `style_vector = pack[len(phonemes) - 1]`.
* **Key Command**:
  ```bash
  python synth.py --text "Text to speak" --voice af_heart --out test.wav
  ```

### 3. `similarity.py`
* **Purpose**: Handles speaker-similarity computations using **Resemblyzer** (fully offline).
* **How it works**:
  * Loads a pre-trained `VoiceEncoder` model on the CPU.
  * Converts synthesized waveforms or audio files into a 256-dimensional voice embedding.
  * `target_embedding(reference_dir)` extracts the average embedding across all `.wav` reference clips.
  * `similarity_to_target(wav, target_emb)` computes the cosine similarity between the candidate audio's embedding and the target's embedding.

### 4. `blend.py`
* **Purpose**: Establishes the baseline voice similarity to beat.
* **How it works**:
  * Computes the average target speaker embedding from the `reference/` clips.
  * Loops through all 54 stock voices, synthesizes a baseline sentence, and ranks them by cosine similarity.
  * Combines the top 2 stock voices in a naive 50/50 blend (`0.5 * voice1 + 0.5 * voice2`) and saves it as `blend_baseline.pt`.
* **Key Command**:
  ```bash
  python blend.py --reference_dir ../reference
  ```

### 5. `search.py`
* **Purpose**: Provides a skeleton for searching the style tensor space to match the target voice.
* **How it works**:
  * Implements a basic random-walk search: `candidate = best + step * torch.randn_like(best)`.
  * Optimizes a candidate style tensor by evaluating its similarity score against the target.
* **Limitations**:
  * Evaluates on only 1 sentence (leads to severe overfitting).
  * Perturbs the entire `510 x 256` tensor with random noise, destroying rows that are not tested by the single evaluation sentence.

---

## 🧪 Part 2: Guide to `experiments/` Scripts

These are the custom diagnostics and search scripts used to analyze the voice space and perform optimizations targeting the consenting female speaker.

### 1. `plot_pca.py`
* **Purpose**: Performs Principal Component Analysis (PCA) on the 54 stock voice style tensors.
* **Why it's useful**: Projects the voice space to 2D to visualize accents, gender boundaries, and components needed to represent the voice manifold without static distortion. Saves a scatter plot and a scree plot.
* **Usage**:
  ```bash
  python3 experiments/plot_pca.py
  ```
* **Output**:
  * `experiments/voices_pca.png`: 2D scatter plot of voice groupings.
  * `experiments/voices_scree.png`: Scree plot showing variance per component.

### 2. `optimize_blend.py`
* **Purpose**: Uses the SLSQP optimization algorithm to find the optimal blending ratio of the top 5 stock voices.
* **Why it's useful**: Runs a constrained gradient-based optimization on the voice weight simplex. Evaluates on all 3 sentences to prevent row-specific overfitting.
* **Usage**:
  ```bash
  python3 experiments/optimize_blend.py
  ```
* **Output**: Prints step-by-step progress, saves the best weights tensor to `voice.pt`, and generates `listen_optimized.wav`.

### 3. `random_weight_search.py`
* **Purpose**: Performs a naive random weight search (sampling from a Dirichlet distribution on the simplex) to combine demographic/accent-specific stock voices (`hf_beta`, `hf_alpha`, `af_nova`, `if_sara`, `zm_yunxia`) targeting the Indian Female reference.
* **Why it's useful**: Avoids local minima of gradient solvers by uniformly sampling the convex blending simplex and scoring with the 3-sentence average similarity objective.
* **Usage**:
  ```bash
  python3 experiments/random_weight_search.py
  ```
* **Output**: Prints accepted candidates, saves the best weights tensor to `voice.pt`, and generates `listen_random_search.wav`.

### 4. `robust_search.py`
* **Purpose**: A comprehensive, parameterized random walk search script that implements advanced fitness function terms to protect audio quality and prevent reward hacking.
* **Why it's useful**:
  * **Search Space**: Parameterizable to optimize either the stock voice weights simplex (`--space weights`) or raw tensor space with smart row masking (`--space tensor`).
  * **Fitness Options**: Select between simple cosine similarity (`--fitness naive`) or our advanced composite metric (`--fitness robust`).
  * **Advanced Penalties**: Integrates conservative spread penalty between sentences (spread weight `alpha`), signal quality penalty (energy/spectral flatness/clipping), and a manifold norm z-score penalty.
* **Usage**:
  ```bash
  python3 experiments/robust_search.py --reference_dir tts_handout/reference --start blend_baseline.pt --space weights --fitness robust
  ```
* **Output**: Prints accepted candidate iterations, outputs `voice.pt`, and generates listening checkpoint `.wav` files.

### 5. `pca_subspace_search.py`
* **Purpose**: Performs a random walk over the low-dimensional global voice manifold coordinates ($D$-dimensional space, default 15) using a PCA model fit on all 54 stock voices.
* **Why it's useful**: Reduces the optimization variables from $130,560$ to $15$. Since it only perturbs coordinates of valid stock voice axes, the reconstructed tensor is guaranteed to yield clean, natural, and fully intelligible speech (avoiding robotic static) across **all 510 rows** (preventing overfitting).
* **Usage**:
  ```bash
  python3 experiments/pca_subspace_search.py --reference_dir tts_handout/reference --start hf_beta --pcs 15 --iters 100 --step 0.4 --decay linear
  ```
* **Output**: Outputs `voice.pt` and generates `listen_pca_subspace_final.wav`.

### 6. `svd_row_search.py`
* **Purpose**: Performs a random walk over the style vectors of the evaluated rows ($42$, $47$, $48$), constraining the perturbations to the top 10 principal components of how style vectors vary across the stock voices.
* **Why it's useful**: Keeps the local perturbations aligned with natural human voice style variations, protecting speech intelligibility while allowing fine-tuning of the target speaker's similarity.
* **Usage**:
  ```bash
  python3 experiments/svd_row_search.py --reference_dir tts_handout/reference --start voice.pt --row_pcs 10 --iters 100 --step 0.03 --decay linear
  ```
* **Output**: Outputs `voice.pt` and generates `listen_svd_row_final.wav`.

### 7. `grad_descent_search.py`
* **Purpose**: Performs direct PyTorch gradient descent on the target style tensor using an end-to-end differentiable speaker-similarity and manifold-norm loss pipeline.
* **Why it's useful**: Instead of black-box search, it uses backpropagation to calculate analytical gradients of the speaker similarity with respect to the style tensor, converging to high similarity in fewer iterations.
* **Usage**:
  ```bash
  python3 experiments/grad_descent_search.py --reference_dir tts_handout/reference --start voice.pt --iters 30 --lr 0.005
  ```
* **Output**: Outputs `voice.pt` and generates `listen_grad_final.wav`.






