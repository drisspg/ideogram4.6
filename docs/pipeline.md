# Pipeline: How All the Components Work Together

This document explains the end-to-end Ideogram 4.6 dev inference pipeline
conceptually. For the architecture spec and code pointers, see
[model_architecture.md](model_architecture.md).

## Overview

Ideogram 4.6 dev is a **flow-matching image generation model** built on a
**single-stream DiT** (Diffusion Transformer). It generates from a text prompt
and, optionally, [reference images](#reference-image-conditioning). The
pipeline has three main components:

```
 ┌─────────────┐   ┌──────────────────────┐   ┌──────────────┐   ┌───────────┐
 │  Qwen3-VL   │   │  Ideogram4_6         │   │  KL VAE      │   │           │
 │  Text       ├──►│  Transformer (DiT)   ├──►│  VAE         ├──►│  Image    │
 │  Encoder    │   │  + Euler Sampler     │   │  Decoder     │   │           │
 └─────────────┘   └──────────────────────┘   └──────────────┘   └───────────┘
```

## 1. Text Encoder — Qwen3-VL-8B-Instruct

The text encoder is a [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
vision-language model, used in text-only mode (no vision inputs).

**What it does:**
- Tokenizes the prompt using the Qwen3 chat template.
- Runs a forward pass through the 36-layer transformer.
- **Extracts hidden states** from 13 specific layers: 0, 3, 6, 9, 12, 15, 18, 21,
  24, 27, 30, 33, 35.
- Concatenates these hidden states along the feature dimension, producing a
  multi-scale text representation.

**Why multi-layer extraction?** Different layers capture different levels of
abstraction — early layers encode surface-level token information, while later
layers encode deeper semantic meaning. Concatenating them gives the DiT access
to the full spectrum.

**Output:** A tensor of shape `(batch, num_text_tokens, hidden_dim * 13)`.

## 2. DiT Backbone — Ideogram4_6Transformer

The core generative model is a 34-layer single-stream Diffusion Transformer.

### Sequence layout

Text tokens, reference image latent tokens, and output image latent tokens are
packed into one sequence and processed through the same self-attention layers.

```
Sequence layout (per sample):

  ┌─────────┬──────────────┬──────────────────────────┬────────────────────────┐
  │ padding │ text tokens  │ reference latent tokens  │  output image tokens   │
  │         │ (up to 2048) │ (up to 20480, all refs)  │  (grid_h × grid_w)     │
  └─────────┴──────────────┴──────────────────────────┴────────────────────────┘
                  ▲                    ▲                         ▲
            Qwen3-VL features    VAE latents of the       noisy latents z_t
                                 reference images
```

The conditioning region (text + reference tokens) is left-padded to a common
length so samples with differently sized references can be batched together.
Each token type is tagged with an indicator id, masked to its own positions,
run through its own input projection to `emb_dim`, and summed into the shared
stream — so every transformer layer attends jointly across text, reference,
and output image tokens. Text-to-image is the case with zero reference tokens.

### Key components per block

- **Self-attention** with QK-RMSNorm and 3D Multimodal RoPE (MRoPE). The
  positional encoding is 3-dimensional: for text tokens it uses a 1D position
  broadcast to 3 axes; for image tokens it uses (temporal, height, width)
  coordinates. This lets text and image tokens coexist in a unified positional
  space.
- **SwiGLU MLP** — the feed-forward layer uses a gated linear unit with SiLU
  activation.
- **Adaptive Layer Norm (AdaLN)** — the timestep `t` is embedded as a scalar
  and generates per-block scale and gate parameters. This conditions every layer
  on the current noise level.

### Flow matching

The model is a **flow-matching** model. Instead of predicting
noise (as in DDPM), it predicts a **velocity field** `v(z_t, t)` that
defines the ODE:

```
dz/dt = v(z_t, t)
```

In this code `t` near 0 is pure Gaussian noise and `t` near 1 is the clean
image. At inference time, we start from noise and integrate toward the image
using the Euler method:

```
z_{t+dt} = z_t + v(z_t, t) * dt
```

### Noise schedule

The timestep distribution follows a **logit-normal schedule** parameterized by
`(mu, std)`. The mean `mu` controls how much time the sampler spends at
different noise levels — higher `mu` shifts more steps toward higher noise
(important for high-resolution images). The schedule auto-adjusts for
resolution:

```
mu_adjusted = mu_base + alpha * log(num_pixels / base_pixels)
```

where `base_pixels = 512 * 512`. The `V4_6_TURBO_12` sampler preset uses 12
steps with `mu_base=1.25`, `sigma=2.25`, and `alpha=0.25`.

### No CFG

Sampling does not use classifier-free guidance: there is no unconditional
branch and no guidance weight. Each step is a single transformer pass over the
packed text + reference + image sequence, and its velocity prediction is used
directly.

## 3. VAE — KL Autoencoder

The denoised latent `z_0` is decoded to pixel space using a KL autoencoder.
The same autoencoder's encoder turns reference images into latents (see
[below](#reference-image-conditioning)).

**What it does:**
- **Unpatching:** The DiT works with 2×2 patches of latent pixels. The decoder
  input is reshaped from `(batch, grid_h * grid_w, channels * 4)` to
  `(batch, channels, grid_h * 2, grid_w * 2)`.
- **Denormalization:** Per-channel shift and scale are applied to undo the
  latent normalization.
- **Decoding:** The VAE decoder maps latents to RGB pixels.
- **Clipping:** Output is clamped to [-1, 1] and rescaled to [0, 255] uint8.

**Compression factor:** The autoencoder provides 8× spatial compression on each
axis, and the 2×2 patching in the DiT adds another 2×. So a 1024×1024 image
is represented as a 64×64 grid of latent tokens, each with 128 channels
(32 base channels × 2² patch).

## Putting it all together

```python
# Pseudocode for one generation call:

# 1. Encode text and reference images
text_features = qwen3_vl.encode(prompt)  # (B, L_text, D)
ref_tokens = [vae.encode(ref) for ref in reference_images]  # 4x4-patched latents

# 2. Initialize noise
z = torch.randn(B, grid_h * grid_w, 128)  # pure noise, t near 0

# 3. Euler integration from noise (t near 0) to image (t near 1)
for step in range(num_steps):
    t = schedule(step)      # current time
    s = schedule(step + 1)  # next time, s > t

    # One pass over text + references + image
    v = dit(text_features, ref_tokens, z, t)

    # Euler step
    z = z + v * (s - t)

# 4. Decode to pixels
image = vae.decode(z)
```

## Reference-image conditioning

### How reference images are encoded

1. Each reference image is resized so both sides are multiples of 32 pixels
   and its area is at most 4096×4096 pixels, then encoded with the **same
   VAE encoder** used for output latents (taking the mean of the emitted
   distribution) and normalized with the same latent statistics.
2. The latents are grouped into **4×4 latent patches** (versus 2×2 for output
   image tokens), giving 512-channel reference tokens (32 base channels × 4²).
   One reference token therefore covers a 32×32-pixel tile, and references
   cost 4× fewer tokens per pixel than output tokens.
3. Reference tokens get their own `ref_latent_proj` input projection into the
   transformer's embedding space.

### Positions

Reference tokens use the same 3D MRoPE scheme as Qwen-VL vision inputs: each
reference gets an (h, w) grid of positions, consecutive references are offset
so their blocks don't overlap, and the whole run is anchored to start right
after the sample's text positions. Output image tokens keep their large
constant position offset, so text, reference, and output positions never
collide.

Text-to-image is the case with zero reference tokens (the pipeline accepts
`reference_images=None`).
