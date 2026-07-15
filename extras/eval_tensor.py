import os
import sys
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
        
    # Check for mp3/m4a inputs to convert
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
    ap.add_argument("--voice", required=True, help="Path to .pt voice tensor or name of a stock voice (e.g. af_nova)")
    ap.add_argument("--text", default="I will call you back tomorrow at three thirty.", help="Text to synthesize for similarity testing")
    args = ap.parse_args()
    
    # 1. Ensure utsab.wav exists and load its embedding
    utsab_wav = get_utsab_wav()
    print(f"Extracting embedding from reference: {utsab_wav}...")
    target_emb = sim.embed_file(utsab_wav)
    
    # 2. Resolve voice tensor path
    voice_input = args.voice
    if not os.path.exists(voice_input):
        # Check if it's a stock voice name
        stock_path = os.path.join(synth.KOKORO_DIR, "voices", voice_input + ".pt")
        if os.path.exists(stock_path):
            voice_input = stock_path
        else:
            print(f"Error: Could not find voice file/stock voice: {args.voice}")
            sys.exit(1)
            
    print(f"Loading voice tensor from: {voice_input}")
    voice_tensor = synth.load_voice(voice_input)
    
    # 3. Synthesize test audio
    print(f"Synthesizing sentence: \"{args.text}\"")
    wav = synth.synthesize(args.text, voice_tensor)
    
    # 4. Calculate similarity
    score = sim.similarity_to_target(wav, target_emb)
    print("\n--- RESULTS ---")
    print(f"Voice:            {args.voice}")
    print(f"Similarity Score: {score:.4f}")
    print("---------------")

if __name__ == "__main__":
    main()
