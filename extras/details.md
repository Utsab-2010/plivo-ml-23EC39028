# Experiments and Testing Directory

This folder contains testing scripts, diagnostic code, and experimental results for the Kokoro-82M Voice Cloning project.

---

## 📂 Files Included

### 1. `extract_target_embedding.py`
* **Purpose**: Finds the target voice recording in the root folder (e.g., `Voice 007.mp3`, `Voice 007.m4a`, or `utsab.mp3`), converts it to a standard mono $24\text{ kHz}$ WAV file via `ffmpeg`, extracts the 256-dimensional Resemblyzer speaker embedding, and saves it.
* **Usage**:
  ```bash
  python3 experiments/extract_target_embedding.py
  ```
* **Output**:
  * `experiments/target_embedding.npy`: A saved NumPy array representing the average speaker profile.

---

### 2. `plot_pca.py`
* **Purpose**: Loads all 54 stock voice tensors (each has shape `[510, 1, 256]`) from `kokoro_assets/voices/`. It runs Principal Component Analysis (PCA) to map these high-dimensional voices into a 2D space and plots them.
* **PCA Methods**:
  * **Mean-Voice PCA**: Computes PCA on the row-averaged style vectors (`54 x 256`).
  * **Full-Manifold PCA**: Computes PCA on the flattened voice tensors (`54 x 130560`).
* **Usage**:
  ```bash
  python3 experiments/plot_pca.py
  ```
* **Output**:
  * `experiments/voices_pca.png`: A 2D scatter plot colored by gender/language to show voice clustering.
