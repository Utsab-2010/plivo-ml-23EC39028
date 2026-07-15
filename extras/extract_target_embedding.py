import os
import sys
import subprocess
import numpy as np
import soundfile as sf

# Add the starter directory to sys.path so we can import similarity
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../tts_handout/starter")))
import similarity as sim

def convert_to_wav(input_path, output_path):
    print(f"Converting {input_path} to {output_path} via ffmpeg...")
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", str(sim.SR),
        output_path
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("Conversion complete.")

def main():
    # Find any MP3/M4A/WAV voice files in the root or experiments directory
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    
    # Check for specific files in the root
    candidates = [
        os.path.join(root_dir, "Voice 007.mp3"),
        os.path.join(root_dir, "Voice 007.m4a"),
        os.path.join(root_dir, "utsab.mp3"),
        os.path.join(root_dir, "utsab.wav"),
    ]
    
    input_file = None
    for c in candidates:
        if os.path.exists(c):
            input_file = c
            break
            
    if not input_file:
        # Scan for any mp3 or m4a in the root folder
        import glob
        files = glob.glob(os.path.join(root_dir, "*.mp3")) + glob.glob(os.path.join(root_dir, "*.m4a"))
        if files:
            input_file = files[0]
            
    if not input_file:
        print("Error: Could not find any voice recording (e.g., Voice 007.mp3, Voice 007.m4a, utsab.mp3) in the root directory.")
        sys.exit(1)
        
    print(f"Found target voice recording: {input_file}")
    
    # We will output a temporary wav file for Resemblyzer processing
    temp_wav = os.path.join(os.path.dirname(__file__), "target_temp.wav")
    
    try:
        convert_to_wav(input_file, temp_wav)
        
        print("Extracting Resemblyzer speaker embedding...")
        emb = sim.embed_file(temp_wav)
        
        out_npy = os.path.join(os.path.dirname(__file__), "target_embedding.npy")
        np.save(out_npy, emb)
        print(f"Successfully extracted speaker embedding. Shape: {emb.shape}")
        print(f"Saved to: {out_npy}")
        
    finally:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
            print("Cleaned up temporary WAV file.")

if __name__ == "__main__":
    main()
