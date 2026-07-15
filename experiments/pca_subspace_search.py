import os
import sys
import torch
import argparse
import numpy as np
from sklearn.decomposition import PCA

# Add the starter directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/starter")))
import similarity as sim
import synth

# Configure KOKORO_DIR
KOKORO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/kokoro_assets"))
synth.KOKORO_DIR = KOKORO_DIR
os.environ["KOKORO_DIR"] = KOKORO_DIR

# Define evaluation sentences
SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Please confirm your order number after the beep.",
    "I will call you back tomorrow at three thirty.",
]

USED_ROWS = [42, 47, 48]

def compute_stock_row_stats():
    """Computes the mean and standard deviation of row L2 norms across all 54 stock voices."""
    voices = synth.stock_voices()
    norms = []
    for name, tensor in voices.items():
        row_norms = torch.norm(tensor.squeeze(1), p=2, dim=1).numpy()
        norms.append(row_norms)
    norms = np.array(norms)
    means = np.mean(norms, axis=0)
    stds = np.std(norms, axis=0)
    stds[stds == 0] = 1e-6
    return means, stds

def calculate_quality_penalty(wav):
    """Computes spectral flatness, silence ratio, and clipping ratio to prevent reward-hacking."""
    spec = np.abs(np.fft.rfft(wav))
    power_spec = spec**2 + 1e-12
    flatness = np.exp(np.mean(np.log(power_spec))) / np.mean(power_spec)
    flatness_penalty = max(0.0, flatness - 0.15)
    
    silence_ratio = np.mean(np.abs(wav) < 0.005)
    silence_penalty = max(0.0, silence_ratio - 0.45) + max(0.0, 0.10 - silence_ratio)
    
    clip_ratio = np.mean(np.abs(wav) >= 0.99)
    total_penalty = 1.0 * flatness_penalty + 1.0 * silence_penalty + 5.0 * clip_ratio
    return total_penalty

def calculate_norm_penalty(voice_tensor, stock_means, stock_stds):
    """Measures deviation of used row norms from the stock voice norms distribution."""
    row_norms = torch.norm(voice_tensor.squeeze(1), p=2, dim=1).numpy()
    z_scores = (row_norms[USED_ROWS] - stock_means[USED_ROWS]) / stock_stds[USED_ROWS]
    norm_penalty = np.mean(z_scores**2)
    return norm_penalty

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", required=True, help="starting .pt tensor or stock voice name")
    ap.add_argument("--fitness", choices=["naive", "robust"], default="robust", help="Fitness function design")
    ap.add_argument("--pcs", type=int, default=15, help="Number of principal components to optimize")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--step", type=float, default=0.5, help="Initial perturbation step size (PCA space scale)")
    ap.add_argument("--step_min", type=float, default=0.05, help="Minimum step size at end of search")
    ap.add_argument("--decay", choices=["linear", "exponential", "none"], default="linear", help="Step size decay schedule")
    ap.add_argument("--alpha", type=float, default=0.4, help="Spread penalty weight")
    ap.add_argument("--w_qual", type=float, default=0.5, help="Quality penalty weight")
    ap.add_argument("--w_norm", type=float, default=0.2, help="Manifold norm penalty weight")
    ap.add_argument("--out", default="voice.pt")
    ap.add_argument("--listen_every", type=int, default=5)
    args = ap.parse_args()

    # 1. Load target speaker embedding
    print(f"Loading target speaker embedding from {args.reference_dir}...")
    target_emb = sim.target_embedding(args.reference_dir)
    
    # 2. Compute stock voice row stats for manifold norm penalty
    stock_means, stock_stds = compute_stock_row_stats()
    
    # 3. Load all stock voices and fit global PCA
    print("Loading all stock voices for Global PCA...")
    voices = synth.stock_voices()
    names = list(voices.keys())
    
    # Shape of each flattened voice: 510 * 256 = 130,560
    flat_voices = np.array([voices[n].numpy().flatten() for n in names]) # shape: (54, 130560)
    
    print(f"Fitting PCA with {args.pcs} components on the 54 stock voices...")
    pca = PCA(n_components=args.pcs)
    pca.fit(flat_voices)
    
    # 4. Load and project initial voice
    start_path = args.start
    if not os.path.exists(start_path):
        stock_path = os.path.join(synth.KOKORO_DIR, "voices", f"{args.start}.pt")
        if os.path.exists(stock_path):
            start_path = stock_path
        else:
            print(f"Error: Start tensor not found at {args.start}")
            sys.exit(1)
            
    start_tensor = synth.load_voice(start_path)
    start_flat = start_tensor.numpy().flatten()
    
    # Project start voice to low-dimensional PCA space
    best_z = pca.transform([start_flat])[0]
    print(f"Initial projected PCA coordinates: {np.round(best_z, 2)}")
    
    # Helper to reconstruct a torch tensor from PCA coordinate
    def reconstruct_tensor(z):
        flat_val = pca.inverse_transform([z])[0]
        t = torch.from_numpy(flat_val).view(510, 1, 256).to(torch.float32)
        return t

    # Fitness evaluation wrapper
    def evaluate(z):
        tensor = reconstruct_tensor(z)
        sims, quals = [], []
        for text in SENTENCES:
            wav = synth.synthesize(text, tensor)
            sims.append(sim.similarity_to_target(wav, target_emb))
            quals.append(calculate_quality_penalty(wav))
            
        mean_sim = np.mean(sims)
        
        if args.fitness == "naive":
            return mean_sim
            
        # Robust fitness calculations
        min_sim = np.min(sims)
        spread_penalty = mean_sim - min_sim
        qual_pen = np.mean(quals)
        norm_pen = calculate_norm_penalty(tensor, stock_means, stock_stds)
        
        score = (
            mean_sim
            - args.alpha * spread_penalty
            - args.w_qual * qual_pen
            - args.w_norm * norm_pen
        )
        return score

    best_score = evaluate(best_z)
    print(f"Start Score: {best_score:.5f}")
    
    accepted = 0
    np.random.seed(42)
    
    for i in range(1, args.iters + 1):
        # Calculate current step size based on decay schedule
        if args.decay == "linear":
            current_step = args.step_min + (args.step - args.step_min) * (1.0 - (i - 1) / max(1, args.iters - 1))
        elif args.decay == "exponential":
            decay_rate = np.log(args.step_min / args.step) / max(1, args.iters - 1)
            current_step = args.step * np.exp(decay_rate * (i - 1))
        else:
            current_step = args.step

        # Random walk in low-dimensional PCA space
        noise = np.random.randn(args.pcs) * current_step
        cand_z = best_z + noise
        
        # Evaluate candidate
        score = evaluate(cand_z)
        
        if score > best_score:
            best_score = score
            best_z = cand_z
            accepted += 1
            
            print(f"Iter {i:3d} (step: {current_step:.4f}) | accepted #{accepted} | Score: {best_score:.5f}")
            print(f"  Coordinates: {np.round(best_z, 2)}")
            
            if accepted % args.listen_every == 0:
                best_tensor = reconstruct_tensor(best_z)
                import soundfile as sf
                wav = synth.synthesize(SENTENCES[0], best_tensor)
                sf.write(f"listen_pca_subspace_{accepted}.wav", wav, synth.SR)
                print(f"  -> wrote listen_pca_subspace_{accepted}.wav — GO LISTEN")

    # Save final tensor
    final_tensor = reconstruct_tensor(best_z)
    torch.save(final_tensor, args.out)
    print(f"\nSaved final voice tensor to: {args.out}")
    
    # Save final listening checkpoint
    import soundfile as sf
    wav = synth.synthesize(SENTENCES[0], final_tensor)
    sf.write("listen_pca_subspace_final.wav", wav, synth.SR)
    print("wrote listen_pca_subspace_final.wav — LISTEN BEFORE YOU SUBMIT")

if __name__ == "__main__":
    main()
