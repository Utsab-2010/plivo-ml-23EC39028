import os
import sys
import torch
import numpy as np

# Add the starter directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/starter")))
import similarity as sim
import synth

# Configure KOKORO_DIR
KOKORO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/kokoro_assets"))
synth.KOKORO_DIR = KOKORO_DIR
os.environ["KOKORO_DIR"] = KOKORO_DIR

# Define evaluation sentences (using 3 sentences to prevent overfitting)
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
    
    # We select stock voices relevant to Indian Female:
    # hf_beta, hf_alpha (accent match) + af_nova, if_sara, zm_yunxia (top baseline similarities)
    component_voices = ["hf_beta", "hf_alpha", "af_nova", "if_sara", "zm_yunxia"]
    print(f"Components for Indian Female blending: {component_voices}")
    
    voice_tensors = {}
    for name in component_voices:
        path = os.path.join(synth.KOKORO_DIR, "voices", f"{name}.pt")
        voice_tensors[name] = synth.load_voice(path)
        
    # Baseline: equal blend (uniform weights)
    n_components = len(component_voices)
    best_weights = np.ones(n_components) / n_components
    
    # Reconstruct equal blend to establish starting score
    blended = torch.zeros_like(voice_tensors[component_voices[0]])
    for idx, name in enumerate(component_voices):
        blended += float(best_weights[idx]) * voice_tensors[name]
        
    print("Evaluating initial uniform blend baseline...")
    total_sim = 0.0
    for text in SENTENCES:
        wav = synth.synthesize(text, blended)
        total_sim += sim.similarity_to_target(wav, target_emb)
    best_score = total_sim / len(SENTENCES)
    print(f"Initial Baseline Score: {best_score:.5f}")
    
    # Search parameters
    iters = 100
    print(f"\nStarting Random Weight Search for {iters} iterations...")
    
    # We set a seed for reproducibility
    np.random.seed(42)
    
    for i in range(1, iters + 1):
        # Sample weights uniformly from the simplex using Dirichlet distribution with alpha=[1, 1, 1, 1, 1]
        cand_w = np.random.dirichlet(np.ones(n_components))
        
        # Reconstruct candidate tensor
        cand_tensor = torch.zeros_like(voice_tensors[component_voices[0]])
        for idx, name in enumerate(component_voices):
            cand_tensor += float(cand_w[idx]) * voice_tensors[name]
            
        # Evaluate candidate on all 3 sentences
        total_sim = 0.0
        for text in SENTENCES:
            wav = synth.synthesize(text, cand_tensor)
            total_sim += sim.similarity_to_target(wav, target_emb)
        score = total_sim / len(SENTENCES)
        
        # If candidate is better, accept it
        if score > best_score:
            best_score = score
            best_weights = cand_w
            print(f"Iter {i:3d} | NEW BEST! | Score: {best_score:.5f} | Weights: {np.round(best_weights, 3)}")
        else:
            if i % 10 == 0:
                print(f"Iter {i:3d} | Current Best: {best_score:.5f}")
                
    print("\n--- SEARCH COMPLETE ---")
    print(f"Best Similarity Score: {best_score:.5f}")
    print("Best Blending Weights:")
    for name, w in zip(component_voices, best_weights):
        print(f"  {name:10s} : {w:.4f}")
        
    # Reconstruct final best tensor and save it to root as voice.pt
    best_voice = torch.zeros_like(voice_tensors[component_voices[0]])
    for idx, name in enumerate(component_voices):
        best_voice += float(best_weights[idx]) * voice_tensors[name]
        
    out_pt = os.path.abspath(os.path.join(os.path.dirname(__file__), "../voice.pt"))
    torch.save(best_voice, out_pt)
    print(f"Saved optimized voice tensor to: {out_pt}")
    
    # Generate listening sample
    print("Generating listen_random_search.wav...")
    wav = synth.synthesize(SENTENCES[0], best_voice)
    import soundfile as sf
    sf.write(os.path.abspath(os.path.join(os.path.dirname(__file__), "../listen_random_search.wav")), wav, synth.SR)
    print("Write complete. File saved to listen_random_search.wav")

if __name__ == "__main__":
    main()
