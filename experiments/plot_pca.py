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
    
    # 1. Mean-Voice: average over the 510 rows
    mean_vectors = np.array([voices[n].mean(axis=0) for n in names]) # shape: (54, 256)
    
    # 2. Full-Manifold: flatten the entire (510, 256) tensor
    flat_vectors = np.array([voices[n].flatten() for n in names]) # shape: (54, 130560)
    
    n_pcs = 20
    print(f"Running PCA with {n_pcs} components on {len(names)} voices...")
    
    pca_mean = PCA(n_components=n_pcs)
    coords_mean = pca_mean.fit_transform(mean_vectors)
    
    pca_flat = PCA(n_components=n_pcs)
    coords_flat = pca_flat.fit_transform(flat_vectors)
    
    print("\nExplained variance ratios (Top 2):")
    print(f"  Mean-Voice PCA: PC1={pca_mean.explained_variance_ratio_[0]:.4f}, PC2={pca_mean.explained_variance_ratio_[1]:.4f}")
    print(f"  Full-Manifold PCA: PC1={pca_flat.explained_variance_ratio_[0]:.4f}, PC2={pca_flat.explained_variance_ratio_[1]:.4f}")
    
    # ------------------ Plot 1: 2D Scatter Plot of PC1 vs PC2 ------------------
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
    plt.close()
    print(f"PCA scatter plot saved to: {out_img}")
    
    # ------------------ Plot 2: Scree Plot (Explained Variance per Component) ------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    components = np.arange(1, n_pcs + 1)
    
    # Mean-Voice Scree Plot
    cum_var_mean = np.cumsum(pca_mean.explained_variance_ratio_)
    ax1.bar(components, pca_mean.explained_variance_ratio_ * 100, alpha=0.6, color="indigo", label="Individual Variance")
    ax1.plot(components, cum_var_mean * 100, marker="o", color="tomato", label="Cumulative Variance")
    ax1.set_title("Mean-Voice PCA Scree Plot")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Percentage of Variance Explained (%)")
    ax1.set_xticks(components)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="center right")
    
    # Find how many components capture 80% and 90% variance
    n80_mean = np.argmax(cum_var_mean >= 0.80) + 1
    n90_mean = np.argmax(cum_var_mean >= 0.90) + 1
    ax1.axhline(80, color="gray", linestyle=":")
    ax1.axhline(90, color="gray", linestyle=":")
    ax1.text(1, 82, f"80% threshold: {n80_mean} PCs", color="gray", fontsize=9)
    ax1.text(1, 92, f"90% threshold: {n90_mean} PCs", color="gray", fontsize=9)
    
    # Full-Manifold Scree Plot
    cum_var_flat = np.cumsum(pca_flat.explained_variance_ratio_)
    ax2.bar(components, pca_flat.explained_variance_ratio_ * 100, alpha=0.6, color="teal", label="Individual Variance")
    ax2.plot(components, cum_var_flat * 100, marker="o", color="coral", label="Cumulative Variance")
    ax2.set_title("Full-Manifold PCA Scree Plot")
    ax2.set_xlabel("Principal Component")
    ax2.set_ylabel("Percentage of Variance Explained (%)")
    ax2.set_xticks(components)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="center right")
    
    n80_flat = np.argmax(cum_var_flat >= 0.80) + 1
    n90_flat = np.argmax(cum_var_flat >= 0.90) + 1
    ax2.axhline(80, color="gray", linestyle=":")
    ax2.axhline(90, color="gray", linestyle=":")
    ax2.text(1, 82, f"80% threshold: {n80_flat} PCs", color="gray", fontsize=9)
    ax2.text(1, 92, f"90% threshold: {n90_flat} PCs", color="gray", fontsize=9)
    
    plt.suptitle("Kokoro Stock Voices Latent Space Scree Plot", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    out_scree = os.path.join(os.path.dirname(__file__), "voices_scree.png")
    plt.savefig(out_scree, dpi=300)
    plt.close()
    print(f"Scree plot saved to: {out_scree}")

if __name__ == "__main__":
    main()
