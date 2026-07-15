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
    ap.add_argument("--row_pcs", type=int, default=10, help="Number of principal components for row vectors")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--step", type=float, default=0.03, help="Initial perturbation step size (PCA space scale)")
    ap.add_argument("--step_min", type=float, default=0.005, help="Minimum step size at end of search")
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
    
    # 3. Collect row-wise style vectors and fit PCA
    print("Collecting all row style vectors from stock voices...")
    voices = synth.stock_voices()
    row_vectors = []
    for name, tensor in voices.items():
        # tensor shape: (510, 1, 256) -> squeeze to (510, 256)
        row_vectors.append(tensor.squeeze(1).numpy())
    row_vectors = np.concatenate(row_vectors, axis=0) # shape: (54 * 510, 256) = (27540, 256)
    
    print(f"Fitting PCA with {args.row_pcs} components on row vectors...")
    pca = PCA(n_components=args.row_pcs)
    pca.fit(row_vectors)
    
    # 4. Load initial voice
    start_path = args.start
    if not os.path.exists(start_path):
        stock_path = os.path.join(synth.KOKORO_DIR, "voices", f"{args.start}.pt")
        if os.path.exists(stock_path):
            start_path = stock_path
        else:
            print(f"Error: Start tensor not found at {args.start}")
            sys.exit(1)
            
    best_tensor = synth.load_voice(start_path).clone()

    # Fitness evaluation wrapper
    def evaluate(tensor):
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

    best_score = evaluate(best_tensor)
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

        # Clone current best tensor
        cand_tensor = best_tensor.clone()
        
        # Perturb only the used rows along the PCA components of the style space
        for r in USED_ROWS:
            # Generate random coefficients in PCA space
            noise_coeffs = np.random.randn(args.row_pcs) * current_step
            # Map back to 256-D space and subtract PCA mean to get pure delta
            delta_256 = pca.inverse_transform([noise_coeffs])[0] - pca.mean_
            # Apply perturbation to the style row
            cand_tensor[r, 0, :] += torch.from_numpy(delta_256).to(torch.float32)
            
        # Evaluate candidate
        score = evaluate(cand_tensor)
        
        if score > best_score:
            best_score = score
            best_tensor = cand_tensor
            accepted += 1
            
            print(f"Iter {i:3d} (step: {current_step:.4f}) | accepted #{accepted} | Score: {best_score:.5f}")
            
            if accepted % args.listen_every == 0:
                import soundfile as sf
                wav = synth.synthesize(SENTENCES[0], best_tensor)
                sf.write(f"listen_svd_row_{accepted}.wav", wav, synth.SR)
                print(f"  -> wrote listen_svd_row_{accepted}.wav — GO LISTEN")

    # Save final tensor
    torch.save(best_tensor, args.out)
    print(f"\nSaved final voice tensor to: {args.out}")
    
    # Save final listening checkpoint
    import soundfile as sf
    wav = synth.synthesize(SENTENCES[0], best_tensor)
    sf.write("listen_svd_row_final.wav", wav, synth.SR)
    print("wrote listen_svd_row_final.wav — LISTEN BEFORE YOU SUBMIT")

if __name__ == "__main__":
    main()
