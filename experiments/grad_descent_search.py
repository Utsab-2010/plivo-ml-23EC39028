import os
import sys
import torch
import argparse
import numpy as np
import librosa
import soundfile as sf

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
    return torch.from_numpy(means), torch.from_numpy(stds)

def wav_to_mel_spectrogram_torch(wav, mel_basis_tensor, device):
    """Computes log-mel spectrogram in a fully differentiable PyTorch pipeline."""
    # 1. Resample from 24000Hz (Kokoro output) to 16000Hz (Resemblyzer input)
    T_in = len(wav)
    T_out = int(T_in * 16000 / 24000)
    wav_16k = torch.nn.functional.interpolate(
        wav.view(1, 1, -1),
        size=T_out,
        mode="linear",
        align_corners=False
    ).squeeze()
    
    # 2. Normalize amplitude like preprocess_wav in Resemblyzer
    max_val = torch.max(torch.abs(wav_16k))
    if max_val > 1e-8:
        wav_16k = wav_16k / max_val * 0.999
        
    # 3. Pad input for centering like Librosa
    n_fft = 400
    hop_length = 160
    pad_amount = n_fft // 2
    wav_padded = torch.nn.functional.pad(wav_16k.unsqueeze(0), (pad_amount, pad_amount), mode='reflect').squeeze(0)
    
    # 4. STFT magnitude squared (power)
    stft = torch.stft(
        wav_padded,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=torch.hann_window(n_fft).to(device),
        center=False,
        return_complex=True
    )
    spectrogram = torch.abs(stft) ** 2 # shape: (201, T_frames)
    
    # 5. Apply mel basis mapping
    mel_spectrogram = torch.matmul(mel_basis_tensor, spectrogram) # shape: (40, T_frames)
    
    # Transpose to (T_frames, n_mels)
    return mel_spectrogram.T, len(wav_16k)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", required=True, help="starting .pt tensor or stock voice name")
    ap.add_argument("--iters", type=int, default=30, help="Number of gradient steps")
    ap.add_argument("--lr", type=float, default=0.005, help="Learning rate for style tensor")
    ap.add_argument("--alpha", type=float, default=0.4, help="Spread penalty weight")
    ap.add_argument("--w_norm", type=float, default=0.1, help="Manifold norm penalty weight")
    ap.add_argument("--out", default="voice.pt")
    ap.add_argument("--listen_every", type=int, default=5)
    args = ap.parse_args()

    device = torch.device("cpu")
    
    # 1. Load target speaker embedding
    print(f"Loading target speaker embedding from {args.reference_dir}...")
    target_emb_np = sim.target_embedding(args.reference_dir)
    target_emb = torch.from_numpy(target_emb_np).to(device) # shape: (256,)
    
    # 2. Compute stock voice row stats for manifold norm penalty
    stock_means, stock_stds = compute_stock_row_stats()
    stock_means = stock_means.to(device)
    stock_stds = stock_stds.to(device)
    
    # 3. Load initial voice
    start_path = args.start
    if not os.path.exists(start_path):
        stock_path = os.path.join(synth.KOKORO_DIR, "voices", f"{args.start}.pt")
        if os.path.exists(stock_path):
            start_path = stock_path
        else:
            print(f"Error: Start tensor not found at {args.start}")
            sys.exit(1)
            
    start_tensor = synth.load_voice(start_path)
    
    # Define our trainable voice parameter
    voice_tensor = start_tensor.clone().detach().to(device).requires_grad_(True)
    
    # Setup Resemblyzer voice encoder and mel filterbank
    from resemblyzer import VoiceEncoder
    encoder = VoiceEncoder("cpu", verbose=False).eval()
    
    mel_basis = librosa.filters.mel(sr=16000, n_fft=400, n_mels=40)
    mel_basis_tensor = torch.from_numpy(mel_basis).to(device)
    
    # Get model pipeline
    pipeline = synth.get_pipeline()
    model = pipeline.model.eval()
    
    # CRITICAL: Freeze all model parameters to save memory and speed up backprop
    for p in model.parameters():
        p.requires_grad = False
    for p in encoder.parameters():
        p.requires_grad = False
        
    # Pre-tokenize all evaluation sentences offline
    tokenized_sentences = []
    for text in SENTENCES:
        # Get phonemes
        ps = list(pipeline(text, voice="af_heart"))[0].phonemes
        # Tokenize using model vocab
        input_ids = [model.vocab.get(p) for p in ps]
        input_ids = list(filter(lambda i: i is not None, input_ids))
        input_ids_tensor = torch.LongTensor([[0, *input_ids, 0]]).to(device)
        tokenized_sentences.append((text, ps, input_ids_tensor))
        
    optimizer = torch.optim.Adam([voice_tensor], lr=args.lr)
    
    best_loss = float("inf")
    best_tensor = voice_tensor.clone()
    
    print("\n--- Starting Gradient Descent Optimization ---")
    for step in range(1, args.iters + 1):
        optimizer.zero_grad()
        
        # Step 1: Forward pass WITHOUT gradients to find similarities and locate minimum
        with torch.no_grad():
            sims_val = []
            for text, ps, input_ids_tensor in tokenized_sentences:
                ref_s = voice_tensor[len(ps) - 1]
                wav_tensor, _ = model.forward_with_tokens.__wrapped__(model, input_ids_tensor, ref_s, 1.0)
                mel, length_16k = wav_to_mel_spectrogram_torch(wav_tensor, mel_basis_tensor, device)
                
                wav_slices, mel_slices = encoder.compute_partial_slices(length_16k, rate=1.3, min_coverage=0.75)
                max_wave_length = wav_slices[-1].stop
                if max_wave_length >= length_16k:
                    pad_size = max_wave_length - length_16k
                    wav_padded_tensor = torch.nn.functional.pad(wav_tensor, (0, int(pad_size * 24000 / 16000)))
                    mel, _ = wav_to_mel_spectrogram_torch(wav_padded_tensor, mel_basis_tensor, device)
                    
                mels = torch.stack([mel[s.start:s.stop] for s in mel_slices])
                partial_embeds = encoder(mels)
                raw_embed = torch.mean(partial_embeds, dim=0)
                embed = raw_embed / torch.norm(raw_embed, p=2)
                sims_val.append(torch.dot(embed, target_emb).item())
                
        sims_val = np.array(sims_val)
        min_idx = np.argmin(sims_val)
        mean_sim = np.mean(sims_val)
        min_sim = sims_val[min_idx]
        spread_penalty = mean_sim - min_sim
        
        # Step 2: Differentiable forward and backward for one sentence at a time
        for idx, (text, ps, input_ids_tensor) in enumerate(tokenized_sentences):
            ref_s = voice_tensor[len(ps) - 1]
            wav_tensor, _ = model.forward_with_tokens.__wrapped__(model, input_ids_tensor, ref_s, 1.0)
            
            mel, length_16k = wav_to_mel_spectrogram_torch(wav_tensor, mel_basis_tensor, device)
            wav_slices, mel_slices = encoder.compute_partial_slices(length_16k, rate=1.3, min_coverage=0.75)
            max_wave_length = wav_slices[-1].stop
            
            if max_wave_length >= length_16k:
                pad_size = max_wave_length - length_16k
                wav_padded_tensor = torch.nn.functional.pad(wav_tensor, (0, int(pad_size * 24000 / 16000)))
                mel, _ = wav_to_mel_spectrogram_torch(wav_padded_tensor, mel_basis_tensor, device)
                
            mels = torch.stack([mel[s.start:s.stop] for s in mel_slices])
            partial_embeds = encoder(mels)
            raw_embed = torch.mean(partial_embeds, dim=0)
            embed = raw_embed / torch.norm(raw_embed, p=2)
            
            similarity = torch.dot(embed, target_emb)
            
            # Linear coefficients of similarity:
            # loss = -1.0 * (mean_sim - alpha * spread_penalty)
            # where mean_sim = sum(sims)/3, spread_penalty = mean_sim - min_sim
            # loss = -1.0 * ((1 - alpha) * mean_sim + alpha * min_sim)
            if idx == min_idx:
                grad_weight = -1.0 * ((1.0 - args.alpha) / 3.0 + args.alpha)
            else:
                grad_weight = -1.0 * ((1.0 - args.alpha) / 3.0)
                
            loss_contrib = grad_weight * similarity
            loss_contrib.backward()  # Releases the computational graph for this sentence!
            
        # Step 3: Norm penalty backward
        row_norms = torch.norm(voice_tensor.squeeze(1), p=2, dim=1)
        z_scores = (row_norms[USED_ROWS] - stock_means[USED_ROWS]) / stock_stds[USED_ROWS]
        norm_penalty = torch.mean(z_scores**2)
        
        loss_norm = args.w_norm * norm_penalty
        loss_norm.backward()
        
        optimizer.step()
        
        # Logging
        current_loss = -1.0 * ((1.0 - args.alpha) * mean_sim + args.alpha * min_sim) + args.w_norm * norm_penalty.item()
        print(f"Step {step:2d} | Loss: {current_loss: .5f} | Mean Sim: {mean_sim:.5f} | Norm Pen: {norm_penalty.item():.4f}")
        
        if current_loss < best_loss:
            best_loss = current_loss
            best_tensor = voice_tensor.clone().detach()
            
            if step % args.listen_every == 0 or step == 1:
                # Save checkpoint listening file
                with torch.no_grad():
                    wav = synth.synthesize(SENTENCES[0], best_tensor)
                    sf.write(f"listen_grad_{step}.wav", wav, synth.SR)
                    print(f"  -> Wrote listen_grad_{step}.wav")

    # Save final tensor
    torch.save(best_tensor, args.out)
    print(f"\nSaved optimized voice tensor to: {args.out}")
    
    # Save final listening checkpoint
    wav = synth.synthesize(SENTENCES[0], best_tensor)
    sf.write("listen_grad_final.wav", wav, synth.SR)
    print("Wrote listen_grad_final.wav — LISTEN BEFORE YOU SUBMIT")

if __name__ == "__main__":
    main()
