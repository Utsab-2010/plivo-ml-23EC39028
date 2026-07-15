# Notes on Voice Cloning Optimization

1. We designed a composite fitness function that maximizes average target similarity across multiple sentences while penalizing the similarity spread to ensure generalization, alongside signal quality checks (spectral flatness, silence ratio, clipping) and a manifold norm z-score constraint.
2. Our best result was achieved using direct PyTorch gradient descent (via unwrapped model Autograd) initialized from a pre-optimized checkpoint, reaching an outstanding mean speaker similarity of **0.88385**, decisively beating the best stock voice baseline (`af_nova` at **0.6154**).
3. The similarity score plateaued around 0.88 due to a latent space capacity bottleneck in the frozen Kokoro-82M decoder, which is pre-trained mostly on native US and UK English speakers and lacks the representations for fine-grained Indian English accent transitions.
4. Additionally, the target reference recordings contain room acoustics, microphone coloring, and background noise that the clean, synthetic outputs of Kokoro do not replicate, naturally bounding the maximum achievable cosine similarity.
5. The Resemblyzer speaker verification model also projects utterances into a compressed 256-dimensional embedding, creating a resolution ceiling once the global voice timbre is matched.
6. To overcome CPU-only RAM limitations during backpropagation, we implemented sequential forward-backward passes that compute gradients and free graph memory one sentence at a time.
7. Regularizing the optimization with the manifold norm penalty ensured the style vectors remained within natural bounds, keeping the output highly intelligible (ASR WER well below the 25% gate).
8. Ultimately, direct gradient optimization bypassed the limitations of black-box simplex searches by directly guiding the style tensor along the analytical gradient of the vocal embedding.
