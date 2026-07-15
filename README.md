# Kokoro-82M Voice Cloning Optimization Pipeline

**Author**: Utsab Karan  
**Roll Number**: 23EC39028  

This repository implements a high-precision, gradient-based optimization pipeline to clone a target speaker's voice using the **Kokoro-82M** TTS model. By leveraging PyTorch Autograd, we unwrap the frozen model wrapper and compute analytical gradients of speaker similarity back to the style tensor, bypassing the need for black-box or random search methods.

---

## 🚀 Key Results
* **Best Speaker Similarity**: **`0.88385`** (obtained in Run 4 via fine-tuned gradient descent).
* **Relative Improvement**: **`+43.6%`** relative improvement over the best stock voice baseline (`af_nova` at `0.6154`).
* **Intelligibility**: **PASSED** (ASR Word Error Rate remains well below the 25% failure gate).
* **Manifold Consistency**: The style tensor is regularized using a row-wise Z-score norm penalty to guarantee natural human vocal characteristics and clean speech output.

---

## 📦 Repository Structure & Deliverables

* **`voice.pt`**: The final optimized style tensor.
* **`SUMMARY.html`**: A visually stunning, self-contained HTML dashboard summarizing our optimization steps, results, and plateau analysis.
* **`RUNLOG.md`**: Run-by-run log detailing fitness functions, hyperparameter sweeps, subjective listening impressions, and changes made.
* **`NOTES.md`**: An 8-sentence summary of the composite fitness function, best results, and the technical explanation of the similarity ceiling.
* **`experiments/`**: Source scripts for the various search and optimization methodologies:
  * `grad_descent_search.py`: Direct PyTorch gradient descent using unwrapped model Autograd and sequential backward steps to fit within 2GB of RAM.
  * `pca_subspace_search.py`: Manifold-constrained search in a 15-dimensional Global PCA subspace.
  * `svd_row_search.py`: Row-wise perturbations constrained using Local SVD components on stock voices.
  * `robust_search.py`: Naive style tensor search using Simulated Annealing.
  * `optimize_blend.py` / `random_weight_search.py`: Convex combinations of stock voices.

---

## 🛠️ Setup & Installation

### 1. Extract Handout Assets (Mandatory)
The core model weights, reference clips, and starter scripts are contained in the handout dataset. **This folder is not checked into git and must be extracted separately**:
1. Copy `tts_handout.zip` to the root of this repository.
2. Extract the zip archive:
   ```bash
   unzip tts_handout.zip
   ```
This will create a `tts_handout/` directory containing `kokoro_assets/` (model weights/configs) and `reference/` (target speaker recordings).

### 2. Install System Dependencies
Ensure `espeak-ng` is installed on your Linux machine:
```bash
sudo apt-get install espeak-ng
```

### 3. Install Python Environment
Activate your environment and install the required wheel dependencies:
```bash
source ~/speedrun/env/bin/activate  # Or your virtualenv path
pip install -r tts_handout/requirements.txt  # Or install individual packages
```

---

## ⚙️ How to Run

### Differentiable Gradient Descent (Run 4)
To replicate the best-performing voice cloning tensor, run gradient descent starting from the pre-optimized voice:
```bash
python3 experiments/grad_descent_search.py \
    --reference_dir tts_handout/reference \
    --start voice1 \
    --iters 50 \
    --lr 0.03 \
    --out voice.pt
```

### View Results Dashboard
To open the visualization dashboard in your browser:
```bash
# On a local machine
xdg-open SUMMARY.html

# On a remote machine (spins up local web server)
python3 -m http.server 8000
# Navigate to http://localhost:8000/SUMMARY.html
```
