import os
import sys
import torch
import argparse
import numpy as np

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

# We verified these sentences correspond to the following phoneme lengths and style row indices:
# S1 (Length 48) -> Row 47
# S2 (Length 49) -> Row 48
# S3 (Length 43) -> Row 42
USED_ROWS = [42, 47, 48]

def compute_stock_row_stats():
    """Computes the mean and standard deviation of row L2 norms across all 54 stock voices."""
    voices = synth.stock_voices()
    norms = []
    for name, tensor in voices.items():
        # tensor shape: (510, 1, 256)
        row_norms = torch.norm(tensor.squeeze(1), p=2, dim=1).numpy() # shape: (510,)
        norms.append(row_norms)
    norms = np.array(norms) # shape: (54, 510)
    means = np.mean(norms, axis=0)
    stds = np.std(norms, axis=0)
    # Avoid division by zero
    stds[stds == 0] = 1e-6
    return means, stds

def calculate_quality_penalty(wav):
    """Computes spectral flatness, silence ratio, and clipping ratio to prevent reward-hacking."""
    # 1. Spectral Flatness (FFT-based: geometric mean / arithmetic mean)
    spec = np.abs(np.fft.rfft(wav))
    power_spec = spec**2 + 1e-12
    flatness = np.exp(np.mean(np.log(power_spec))) / np.mean(power_spec)
    # Clean speech typically has flatness < 0.15. Penalize white-noise / high flatness.
    flatness_penalty = max(0.0, flatness - 0.15)
    
    # 2. Silence Ratio (fraction of quiet samples)
    # Clean speech has word boundaries. Too much silence or zero silence (static) is bad.
    silence_ratio = np.mean(np.abs(wav) < 0.005)
    silence_penalty = max(0.0, silence_ratio - 0.45) + max(0.0, 0.10 - silence_ratio)
    
    # 3. Clipping Ratio (fraction of samples saturated near 1.0)
    clip_ratio = np.mean(np.abs(wav) >= 0.99)
    
    # Composite score
    total_penalty = 1.0 * flatness_penalty + 1.0 * silence_penalty + 5.0 * clip_ratio
    return total_penalty

def calculate_norm_penalty(voice_tensor, stock_means, stock_stds):
    """Measures deviation of used row norms from the stock voice norms distribution."""
    # voice_tensor shape: (510, 1, 256)
    row_norms = torch.norm(voice_tensor.squeeze(1), p=2, dim=1).numpy()
    
    # We only care about the rows we actually touch/optimize
    z_scores = (row_norms[USED_ROWS] - stock_means[USED_ROWS]) / stock_stds[USED_ROWS]
    norm_penalty = np.mean(z_scores**2)
    return norm_penalty

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", required=True, help="starting .pt tensor or stock voice name")
    ap.add_argument("--space", choices=["tensor", "weights"], default="weights", help="Search space: raw tensor or voice weights")
    ap.add_argument("--fitness", choices=["naive", "robust"], default="robust", help="Fitness function design")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--step", type=float, default=0.03, help="Initial perturbation step size")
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
    
    # 3. Load initial voice
    start_path = args.start
    if not os.path.exists(start_path):
        # Check stock voices
        stock_path = os.path.join(synth.KOKORO_DIR, "voices", f"{args.start}.pt")
        if os.path.exists(stock_path):
            start_path = stock_path
        else:
            print(f"Error: Start tensor not found at {args.start}")
            sys.exit(1)
            
    best_tensor = synth.load_voice(start_path).clone()
    
    # Components list if searching in weight space
    component_voices = ["hf_beta", "hf_alpha", "af_nova", "if_sara", "zm_yunxia"]
    voice_tensors = {}
    for name in component_voices:
        path = os.path.join(synth.KOKORO_DIR, "voices", f"{name}.pt")
        voice_tensors[name] = synth.load_voice(path)
        
    # Setup initial variables based on search space
    if args.space == "weights":
        # Initial weights: equal distribution (uniform)
        n_comp = len(component_voices)
        best_weights = np.ones(n_comp) / n_comp
        # Reconstruct initial tensor
        best_tensor = torch.zeros_like(voice_tensors[component_voices[0]])
        for idx, name in enumerate(component_voices):
            best_tensor += float(best_weights[idx]) * voice_tensors[name]
    else:
        best_weights = None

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

        if args.space == "weights":
            # Random walk on the weights simplex
            # Perturb weights slightly and re-normalize
            noise = np.random.randn(len(component_voices)) * current_step
            cand_w = np.clip(best_weights + noise, 0, None)
            cand_w = cand_w / cand_w.sum()
            
            # Reconstruct candidate tensor
            cand_tensor = torch.zeros_like(voice_tensors[component_voices[0]])
            for idx, name in enumerate(component_voices):
                cand_tensor += float(cand_w[idx]) * voice_tensors[name]
        else:
            # Random walk on raw tensor space
            # CRITICAL OPTIMIZATION: Only perturb the rows we actually evaluate!
            # If we perturb all 510 rows but only score 3, the other 507 rows accumulate noise.
            cand_tensor = best_tensor.clone()
            noise = torch.randn_like(best_tensor[USED_ROWS]) * current_step
            cand_tensor[USED_ROWS] += noise
            cand_w = None
            
        # Evaluate candidate
        score = evaluate(cand_tensor)
        
        if score > best_score:
            best_score = score
            best_tensor = cand_tensor
            if args.space == "weights":
                best_weights = cand_w
            accepted += 1
            
            print(f"Iter {i:3d} (step: {current_step:.4f}) | accepted #{accepted} | Score: {best_score:.5f}" + 
                  (f" | Weights: {np.round(best_weights, 3)}" if args.space == "weights" else ""))
            
            if accepted % args.listen_every == 0:
                import soundfile as sf
                wav = synth.synthesize(SENTENCES[0], best_tensor)
                sf.write(f"listen_{accepted}.wav", wav, synth.SR)
                print(f"  -> wrote listen_{accepted}.wav — GO LISTEN")

    # Save final tensor
    torch.save(best_tensor, args.out)
    print(f"\nSaved final voice tensor to: {args.out}")
    
    # Save final listening checkpoint
    import soundfile as sf
    wav = synth.synthesize(SENTENCES[0], best_tensor)
    sf.write("listen_final.wav", wav, synth.SR)
    print("wrote listen_final.wav — LISTEN BEFORE YOU SUBMIT")

if __name__ == "__main__":
    main()
