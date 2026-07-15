import os
import sys
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Add the starter directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/starter")))
import synth

def load_all_voices(kokoro_dir):
    voices = {}
    voice_paths = sorted(glob.glob(os.path.join(kokoro_dir, "voices", "*.pt")))
    for vp in voice_paths:
        name = os.path.splitext(os.path.basename(vp))[0]
        # shape is (510, 1, 256)
        tensor = torch.load(vp, map_location="cpu", weights_only=True)
        voices[name] = tensor.detach().cpu().numpy().squeeze(1) # shape: (510, 256)
    return voices

def determine_group(name):
    # e.g., af_heart -> American Female
    # am_adam -> American Male
    # bf_alice -> British Female
    if name.startswith("af_"):
        return "US Female", "pink"
    elif name.startswith("am_"):
        return "US Male", "blue"
    elif name.startswith("bf_"):
        return "UK Female", "magenta"
    elif name.startswith("bm_"):
        return "UK Male", "cyan"
    elif name.startswith("jf_"):
        return "JP Female", "orange"
    elif name.startswith("jm_"):
        return "JP Male", "yellow"
    elif name.startswith("zf_"):
        return "ZH Female", "red"
    elif name.startswith("zm_"):
        return "ZH Male", "green"
    else:
        return "Other", "gray"

def main():
    kokoro_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/kokoro_assets"))
    if not os.path.exists(kokoro_dir):
        print(f"Error: Kokoro assets directory not found at {kokoro_dir}")
        sys.exit(1)
        
    print("Loading all stock voices...")
    voices = load_all_voices(kokoro_dir)
    names = list(voices.keys())
    
    # 1. Mean-Voice PCA: average over the 510 rows
    mean_vectors = np.array([voices[n].mean(axis=0) for n in names]) # shape: (54, 256)
    
    # 2. Full-Manifold PCA: flatten the entire (510, 256) tensor
    flat_vectors = np.array([voices[n].flatten() for n in names]) # shape: (54, 130560)
    
    print(f"Running PCA on {len(names)} voices...")
    pca_mean = PCA(n_components=2)
    coords_mean = pca_mean.fit_transform(mean_vectors)
    
    pca_flat = PCA(n_components=2)
    coords_flat = pca_flat.fit_transform(flat_vectors)
    
    print("\nExplained variance ratios:")
    print(f"  Mean-Voice PCA: PC1={pca_mean.explained_variance_ratio_[0]:.4f}, PC2={pca_mean.explained_variance_ratio_[1]:.4f}")
    print(f"  Full-Manifold PCA: PC1={pca_flat.explained_variance_ratio_[0]:.4f}, PC2={pca_flat.explained_variance_ratio_[1]:.4f}")
    
    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    groups = {}
    for name, c_m, c_f in zip(names, coords_mean, coords_flat):
        lbl, color = determine_group(name)
        if lbl not in groups:
            groups[lbl] = ([], [], [], [], color)
        groups[lbl][0].append(c_m[0])
        groups[lbl][1].append(c_m[1])
        groups[lbl][2].append(c_f[0])
        groups[lbl][3].append(c_f[1])
        
    # Plot Mean-Voice PCA
    for lbl, (xm, ym, xf, yf, color) in groups.items():
        ax1.scatter(xm, ym, label=lbl, color=color, alpha=0.8, edgecolors="none", s=100)
    for name, c_m in zip(names, coords_mean):
        ax1.annotate(name, (c_m[0], c_m[1]), fontsize=8, alpha=0.7)
    ax1.set_title("Mean-Voice PCA (Average style vector per voice)")
    ax1.set_xlabel("PC 1")
    ax1.set_ylabel("PC 2")
    ax1.grid(True, linestyle="--", alpha=0.5)
    
    # Plot Full-Manifold PCA
    for lbl, (xm, ym, xf, yf, color) in groups.items():
        ax2.scatter(xf, yf, label=lbl, color=color, alpha=0.8, edgecolors="none", s=100)
    for name, c_f in zip(names, coords_flat):
        ax2.annotate(name, (c_f[0], c_f[1]), fontsize=8, alpha=0.7)
    ax2.set_title("Full-Manifold PCA (Flat 510x256 style tensor)")
    ax2.set_xlabel("PC 1")
    ax2.set_ylabel("PC 2")
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    # Legend
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    out_img = os.path.join(os.path.dirname(__file__), "voices_pca.png")
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    print(f"\nPCA plot saved to: {out_img}")

if __name__ == "__main__":
    main()
