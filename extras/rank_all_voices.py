import os
import sys
import glob
import csv
import argparse
import subprocess
import torch
import numpy as np
import soundfile as sf

# Add the starter directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/starter")))
import similarity as sim
import synth

# Explicitly set KOKORO_DIR before any functions execute
KOKORO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/kokoro_assets"))
synth.KOKORO_DIR = KOKORO_DIR
os.environ["KOKORO_DIR"] = KOKORO_DIR

def get_utsab_wav():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    utsab_wav = os.path.join(root_dir, "utsab.wav")
    
    if os.path.exists(utsab_wav):
        return utsab_wav
        
    candidates = [
        os.path.join(root_dir, "Voice 007.mp3"),
        os.path.join(root_dir, "Voice 007.m4a"),
        os.path.join(root_dir, "utsab.mp3"),
        os.path.join(root_dir, "utsab.m4a"),
    ]
    
    src = None
    for c in candidates:
        if os.path.exists(c):
            src = c
            break
            
    if not src:
        print("Error: Could not find utsab.wav or any source recordings (Voice 007.mp3, Voice 007.m4a, utsab.mp3) in the root directory.")
        sys.exit(1)
        
    print(f"Found source recording: {src}")
    print(f"Converting to {utsab_wav}...")
    cmd = [
        "ffmpeg", "-y",
        "-i", src,
        "-ac", "1",
        "-ar", str(sim.SR),
        utsab_wav
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("Conversion complete.")
    return utsab_wav

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="The quick brown fox jumps over the lazy dog.", help="Text to synthesize for testing")
    ap.add_argument("--out", default="voice_rankings.csv", help="Output CSV file name")
    args = ap.parse_args()
    
    # 1. Ensure utsab.wav exists and load target embedding
    utsab_wav = get_utsab_wav()
    print(f"Extracting embedding from reference: {utsab_wav}...")
    target_emb = sim.embed_file(utsab_wav)
    
    print(f"Scoring all stock voices from {synth.KOKORO_DIR}/voices/ ...")
    voices = synth.stock_voices()
    
    rankings = []
    for name, voice_tensor in voices.items():
        print(f"  Evaluating {name}...")
        wav = synth.synthesize(args.text, voice_tensor)
        score = sim.similarity_to_target(wav, target_emb)
        rankings.append((name, score))
        
    # Sort rankings in descending order
    rankings.sort(key=lambda x: x[1], reverse=True)
    
    # Output to CSV
    csv_path = os.path.join(os.path.dirname(__file__), args.out)
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Voice", "Similarity"])
        for name, score in rankings:
            writer.writerow([name, f"{score:.4f}"])
            
    print(f"\nSuccessfully saved all voice rankings to: {csv_path}")
    
    print("\n--- TOP 10 CLOSEST STOCK VOICES TO YOUR VOICE ---")
    for idx, (name, score) in enumerate(rankings[:10], 1):
        print(f"{idx:2d}. {name:20s} Similarity: {score:.4f}")
    print("-------------------------------------------------")

if __name__ == "__main__":
    main()
