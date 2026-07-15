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

These are the custom diagnostics and testing scripts added to analyze the codebase and prepare for optimization.

### 1. `extract_target_embedding.py`
* **Purpose**: Pre-calculates the target speaker profile directly from your voice recording in the root directory (e.g. `Voice 007.mp3` or `utsab.mp3`).
* **Why it's useful**: Avoids re-processing and re-converting the `.mp3`/`.m4a` files at every search step, saving significant evaluation time.
* **Usage**:
  ```bash
  python3 experiments/extract_target_embedding.py
  ```
* **Output**: Saves a serialized 256-D NumPy vector to `experiments/target_embedding.npy`.

### 2. `plot_pca.py`
* **Purpose**: Performs dimensionality reduction (PCA) on the 54 stock voice tensors to help visualize the distribution of voices.
* **Why it's useful**: 
  * Demonstrates that voices form clusters based on gender and language.
  * Validates the **Voice Manifold Hypothesis**: We can search in a lower-dimensional PCA subspace (e.g., 10 to 20 principal components) to coordinate changes across all 510 rows and keep synthesized audio natural/intelligible.
* **Usage**:
  ```bash
  python3 experiments/plot_pca.py
  ```
* **Output**: Generates a comparative scatter plot `experiments/voices_pca.png`.

### 3. `eval_tensor.py`
* **Purpose**: Synthesizes speech using a candidate style tensor and calculates its speaker similarity score against `utsab.wav`.
* **Why it's useful**: Allows you to instantly test how close any `.pt` voice tensor (or stock voice name) is to your own voice.
* **Usage**:
  ```bash
  python3 experiments/eval_tensor.py --voice af_nova
  # or with a custom saved tensor file:
  python3 experiments/eval_tensor.py --voice tts_handout/starter/blend_baseline.pt
  ```
* **Output**: Prints the resulting speaker similarity score against `utsab.wav` in the terminal.

### 4. `rank_all_voices.py`
* **Purpose**: Evaluates all 54 stock voices in the assets folder against your voice (`utsab.wav`), ranks them by similarity, and outputs the results as a CSV file.
* **Why it's useful**: Finds the best matching starting voices for cloning your own voice.
* **Usage**:
  ```bash
  python3 experiments/rank_all_voices.py
  ```
* **Output**:
  * Saves ranking list to `experiments/voice_rankings.csv`.
  * Prints the Top 10 closest voices to the terminal.


