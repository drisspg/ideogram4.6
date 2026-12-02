# Model Architecture

```
prompt                    reference image(s)        noise tokens
  |                         |                         |
  v                         v                         |
Qwen3-VL-8B-Instruct      VAE encoder                 |
  |                         |                         |
  v                         v                         |
hidden states from        4x4 latent patches          |
layers 0,3,...,33,35,       |                         |
concatenated                |                         |
  |                         |                         |
  v                         v                         v
+------------------------------------------------------------------+
| Ideogram4_6Transformer                                           |
|                                                                  |
| * per-type input projections (llm_cond_proj, ref_latent_proj,    |
|   input_proj), summed into one packed single-stream sequence     |
| * 34 x Ideogram4_6TransformerBlock                               |
|     - Ideogram4_6Attention (QK-RMSNorm, MRoPE)                   |
|     - Ideogram4_6MLP (SwiGLU)                                    |
|     - adaln scale/gate from t-embedding                          |
| * Ideogram4_6FinalLayer                                          |
+------------------------------------------------------------------+
                            |  velocity prediction on output tokens
                            v
                          Euler flow-matching sampler (no CFG)
                            |  denoised image latents
                            v
                          VAE decode -> PIL.Image
```

The transformer (`Ideogram4_6Transformer`, in
[`modeling_ideogram4_6.py`](../src/ideogram4/modeling_ideogram4_6.py)) is a
single-stream DiT: text tokens (Qwen3-VL hidden states from the activation
layers), reference image latent tokens, and output image latent tokens are
packed into one sequence, modulated per-block by an AdaLN computed from the
flow-matching timestep embedding. Attention uses QK-RMSNorm and 3D MRoPE so
that all token types share a unified positional space.

Ideogram 4.6 dev model spec:

| field                    | value         |
|--------------------------|---------------|
| `emb_dim`                | 4608          |
| `num_layers`             | 34            |
| `num_heads`              | 18            |
| `intermediate_size`      | 12288         |
| `adanln_dim`             | 512           |
| `rope_theta`             | 5_000_000     |
| `mrope_section`          | (24, 20, 20)  |
| latent channels          | 32 × 2² = 128 |
| `ref_in_channels`        | 512 (32 latent channels × 4² reference patch) |
| reference patch size     | 4×4 latent pixels (one token per 32×32 image pixels) |
| max text tokens          | 2048          |
| max reference tokens     | 20480 (across all references for one prompt) |
| max reference pixels     | 4096 × 4096 per reference image |
| sampler                  | Euler flow-matching, logit-normal schedule, no CFG |

Reference tokens are tagged with a dedicated sequence indicator
(`INPUT_IMAGE_LATENT_INDICATOR`) and positioned with Qwen-VL-style MRoPE
grids anchored after the text positions, so text, reference, and output image
tokens share one unified positional space. See
[pipeline.md](pipeline.md#reference-image-conditioning) for the end-to-end
flow.
