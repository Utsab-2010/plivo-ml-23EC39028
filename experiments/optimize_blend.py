import os
import sys
import torch
import numpy as np
from scipy.optimize import minimize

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

def main():
    reference_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/reference"))
    if not os.path.exists(reference_dir):
        print(f"Error: Reference directory not found at {reference_dir}")
        sys.exit(1)
        
    print(f"Loading target speaker profile from {reference_dir}...")
    target_emb = sim.target_embedding(reference_dir)
    
    # We will blend the Top 5 stock voices identified in the baseline run
    top_voices = ["af_nova", "if_sara", "zm_yunxia", "hf_beta", "jf_nezumi"]
    print(f"Loading top 5 stock voices: {top_voices}")
    
    voice_tensors = {}
    for name in top_voices:
        path = os.path.join(synth.KOKORO_DIR, "voices", f"{name}.pt")
        voice_tensors[name] = synth.load_voice(path)
        
    # Initial weights (equal division)
    n_voices = len(top_voices)
    x0 = np.ones(n_voices) / n_voices
    
    # We define the objective function to minimize (negative of average similarity)
    # Cache to avoid recalculating already seen combinations if Nelder-Mead requests them
    eval_cache = {}
    eval_count = 0
    
    def objective(w):
        nonlocal eval_count
        # Normalize weights to project onto simplex (sum to 1, non-negative)
        w = np.clip(w, 0, None)
        w_sum = w.sum()
        if w_sum > 0:
            w = w / w_sum
        else:
            w = np.ones(len(w)) / len(w)
            
        # Create a cache key using exact weights (no rounding) to avoid blocking numerical gradient estimation
        cache_key = tuple(w)
        if cache_key in eval_cache:
            return eval_cache[cache_key]
            
        # Reconstruct the blended voice tensor
        blended = torch.zeros_like(voice_tensors[top_voices[0]])
        for idx, name in enumerate(top_voices):
            blended += float(w[idx]) * voice_tensors[name]
            
        # Evaluate on all 3 sentences to prevent overfitting
        total_sim = 0.0
        for text in SENTENCES:
            wav = synth.synthesize(text, blended)
            total_sim += sim.similarity_to_target(wav, target_emb)
            
        avg_sim = total_sim / len(SENTENCES)
        loss = -avg_sim # minimize negative similarity
        
        eval_cache[cache_key] = loss
        eval_count += 1
        
        print(f"Eval {eval_count:3d} | Weights: {np.round(w, 3)} | Avg Similarity: {avg_sim:.5f}")
        return loss

    # Constraints for COBYLA optimizer (weights sum to 1 and are non-negative)
    # COBYLA handles constraints of type inequality (c(x) >= 0)
    constraints = [
        {"type": "ineq", "fun": lambda w: w},             # w_i >= 0
        {"type": "eq", "fun": lambda w: w.sum() - 1.0}    # sum(w) = 1
    ]
    
    # Bounds for L-BFGS-B or SLSQP (alternative optimizers)
    bounds = [(0.0, 1.0) for _ in range(n_voices)]
    
    print("\nStarting optimization run (SLSQP)...")
    res = minimize(
        objective, 
        x0, 
        method="SLSQP", 
        bounds=bounds, 
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        options={"maxiter": 50, "ftol": 1e-4}
    )
    
    # Extract optimized weights
    opt_w = np.clip(res.x, 0, None)
    opt_w = opt_w / opt_w.sum()
    final_sim = -res.fun
    
    print("\n--- OPTIMIZATION RESULTS ---")
    print(f"Status: {res.message}")
    print(f"Total Evaluations: {eval_count}")
    print(f"Final Average Similarity: {final_sim:.5f}")
    print("Optimized Weights:")
    for name, w in zip(top_voices, opt_w):
        print(f"  {name:10s} : {w:.4f}")
        
    # Reconstruct final tensor and save it
    best_voice = torch.zeros_like(voice_tensors[top_voices[0]])
    for idx, name in enumerate(top_voices):
        best_voice += float(opt_w[idx]) * voice_tensors[name]
        
    out_pt = os.path.abspath(os.path.join(os.path.dirname(__file__), "../voice.pt"))
    torch.save(best_voice, out_pt)
    print(f"Saved optimized voice tensor to: {out_pt}")
    
    # Synthesize listening sample
    print("Generating listen_optimized.wav...")
    wav = synth.synthesize(SENTENCES[0], best_voice)
    import soundfile as sf
    sf.write(os.path.abspath(os.path.join(os.path.dirname(__file__), "../listen_optimized.wav")), wav, synth.SR)
    print("Write complete.")

if __name__ == "__main__":
    main()
