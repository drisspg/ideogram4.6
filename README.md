<p align="center"><a href="https://ideogram.ai/" target="_blank" rel="noopener noreferrer"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ideogram_logo_darkmode.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/ideogram_logo.svg">
  <img src="assets/ideogram_logo.svg" alt="Ideogram" width="500">
</picture></a></p>

<p align="center"><em>Ideogram 4.6 dev: Open image model at the frontier of precise editing</em></p>

<p align="center">
  <a href="https://huggingface.co/ideogram-ai/Ideogram-4.6-dev" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Model-HuggingFace-blue?logo=huggingface" alt="Model"></a>
  <a href="https://developer.ideogram.ai" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/API-developer.ideogram.ai-purple" alt="API"></a>
  <a href="https://ideogram.ai/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Official%20Site-ideogram.ai-ff69b4" alt="Official Site"></a>
</p>

<p align="center">
  <img src="assets/demo/mural_build.webp" alt="A blank brick wall becomes a finished heron mural over a series of edits, ending with the lettering IDEOGRAM 4.6" width="100%">
</p>

<p align="center"><em>One image, edited step by step. Each edit changes what you ask for and keeps the rest.</em></p>

<table>
  <tr>
    <td width="33%" valign="top"><img src="assets/demo/citrus_recolors.webp" alt="A woman in a tiled room holding out a citrus fruit, with the suit, pattern, hair, walls, fruit and 4.6 lettering recolored edit by edit"></td>
    <td width="33%" valign="top"><img src="assets/demo/jacket_campaign.webp" alt="A denim jacket goes from a flat product shot onto a model, then into a street scene with a campaign title"></td>
    <td width="33%" valign="top"><img src="assets/demo/album_cover.webp" alt="A man lying in fabric that changes from satin to knit, sequins and feathers, ending with IDEOGRAM 4.6 lettered on a gold sash"></td>
  </tr>
  <tr>
    <td align="center"><b>Small changes, precise control.</b><br>Recolor the suit, add sunglasses, change the hair and expression. Everything else stays put.</td>
    <td align="center"><b>Products, from shot to campaign.</b><br>Add a detail, put it on a model, change the scene, set the title.</td>
    <td align="center"><b>Materials and finishes.</b><br>Swap satin for knit, sequins, feathers, or quilted puffer.</td>
  </tr>
  <tr>
    <td width="33%" valign="top"><img src="assets/demo/horse_colourways.webp" alt="An illustrated horse poster cycling through seven colourways while the layout and lettering stay fixed"></td>
    <td width="33%" valign="top"><img src="assets/demo/tennis_poster.webp" alt="A tennis poster built from a blank sheet of paper: court, players, ball, border, then the lettering CONSISTENCY IS KEY"></td>
    <td width="33%" valign="top"><img src="assets/demo/balcony_puzzle_4x5.webp" alt="A bare city balcony is furnished with plants, string lights and a cafe table, then becomes a jigsaw puzzle next to its box"></td>
  </tr>
  <tr>
    <td align="center"><b>Colorways.</b><br>Try new palettes on a design without moving a single element.</td>
    <td align="center"><b>Keep going.</b><br>Build a scene up from nothing, one edit at a time.</td>
    <td align="center"><b>From scene to product.</b><br>Dress up a space, then make it the product.</td>
  </tr>
  <tr>
    <td width="33%" valign="top"><img src="assets/demo/party_cleanup.webp" alt="A terrier in a party hat at a messy birthday table; the plates, bottles and cables are cleared away while the dog stays the same"></td>
    <td width="33%" valign="top"><img src="assets/demo/long_night.webp" alt="An illustrated laptop on a desk as the night passes: a clock appears, coffee and messages pile up, the tiny figure falls asleep, and the sky turns to dawn"></td>
    <td width="33%" valign="top"><img src="assets/demo/mascot_sheet.webp" alt="An otter ranger mascot sheet restyled with a new hat, palette and expressions, ending with the title MADE WITH IDEOGRAM 4.6"></td>
  </tr>
  <tr>
    <td align="center"><b>Cleanup.</b><br>Tidy up any shot. Only the mess disappears.</td>
    <td align="center"><b>Tell a story.</b><br>Move the scene through the night. The drawing stays the same.</td>
    <td align="center"><b>Characters that stay on model.</b><br>Restyle a mascot and its expressions. It stays the same character.</td>
  </tr>
</table>

Ideogram 4.6 dev is an open-weight image editing and generation model from **[Ideogram](https://ideogram.ai)**, built for precise editing. Start with your image and describe one change: recolor an object, swap a material, restyle a product, revise the lettering, or reimagine the whole scene. The model changes what you ask for and keeps the rest, so you can use each result as the source for the next edit and keep refining the same image. It takes **one or more reference images** alongside the prompt, so an edit can also combine a subject, a product, or a style from several images. Without a reference image, the same model generates images from text. The easiest way to try the model is online at **[ideogram.ai](https://ideogram.ai/)**.

We believe openness drives innovation, and we invite the research community to innovate with us on the forefront of visual intelligence.

## Table of Contents

1. [Benchmark](#benchmark)
2. [Model Zoo](#model-zoo)
3. [Quick Start](#quick-start)
4. [Model Summary](#model-summary)
5. [Prompting Guide](#prompting-guide)
6. [Documentation](#documentation)
7. [License](#license)
8. [Citation](#citation)

## Benchmark

Ideogram 4.6 ranks first on [Rapidata's Multi-step Image Edit
leaderboard](https://www.benchmark.ai/multi-step-image-edit), which compares models on a
sequence of edits to the same image.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark/rapidata_multistep_edit_darkmode.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmark/rapidata_multistep_edit.svg">
  <img src="assets/benchmark/rapidata_multistep_edit.svg" alt="Rapidata Multi-step Image Edit leaderboard, 9 Dec 2026: Ideogram 4.6 1,818 ±29; Ideogram 4.5 1,799 ±27; Seedream 5.5 1,729 ±26; FLUX 3 Image 1,648 ±25; Nano Banana 3 (High Thinking) 1,517 ±49; FLUX 3.1 Image 1,439 ±27; Muse Image 1,367 ±20" width="100%">
</picture></p>

The chart is the top of the overall leaderboard as of 9 December 2026. Ideogram 4.6 was
evaluated in its Precise Edit mode at High Quality, and Ideogram 4.5 at High Quality with
High Precision. See the [Ideogram 4.6 page](https://ideogram.ai/models/4.6) for more results.

## Model Zoo

| Model | Params | Weight Quantization | Download Size | Supported Hardware | Diffusers Support | License |
| :---  | :---:  | :---:        | :---:   | :---:   | :---:   | :---:   |
| **[Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)** | 9.3B | bf16 (full precision) | 38 GB | All | Yes | [Ideogram 4.6 Non-Commercial](model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) |
| **[Ideogram 4.6 dev (fp8)](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8)** | 9.3B | fp8 | 21 GB | All | No | [Ideogram 4.6 Non-Commercial](model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) |
| **[Ideogram 4.6 dev (nf4)](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4)** | 9.3B | nf4 | 14 GB | CUDA, ROCm | No | [Ideogram 4.6 Non-Commercial](model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) |

Download sizes include the text encoder, the VAE and the 2.9 GB magic-prompt
LoRA. The quantized weights trade some image quality for memory: with fp8 or nf4 the
whole model fits on a single 24 GB GPU. See [Quantized weights](#quantized-weights).

The code in this repository is Apache-2.0; the weights are under a separate
license that allows non-commercial use, plus commercial use by companies with
less than US$1M in annual revenue. See [License](#license).

## Quick Start

### Run the browser editor on DGX Spark

**One-time setup:** Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, then accept the [FP8 model license](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8). On the Spark, clone the fork and log in to Hugging Face:

```bash
git clone https://github.com/drisspg/ideogram4.6.git
cd ideogram4.6
uvx --from huggingface-hub hf auth login
```

The first start downloads the pinned checkpoint's serving files into the Hugging Face cache. If the download fails (license not accepted, not logged in, offline), the server log and the editor page show these steps. Pass `--no-download` to start from the cache only.

**Start the server** from the checkout on DGX Spark (Linux AArch64, CUDA 13.2-compatible driver). uv installs the pinned PyTorch nightly and editor dependencies on first use, then reuses that environment:

```bash
uv run start_server.py
```

Open <http://127.0.0.1:7860> on the Spark. From a laptop, first run `ssh -N -L 7860:127.0.0.1:7860 USER@SPARK`, then open the same URL locally.

**No flags needed:** FP8 uses compiled FlexGEMM for eligible large projections on GB10. Short sequences still use `torch._scaled_mm`. The launcher pins the [verified cu132 nightly](docs/spark-nightly.md), not a moving nightly; no separate install or backend flag is needed. Set `IDEOGRAM_FP8_BACKEND=torch` to compare against native PyTorch.

**Other GPUs:** FlexGEMM and the fusion preset are enabled on SM90+ GPUs. They are verified on GB10 and GB200 (SM100); Hopper (SM90) is supported by the pinned kernels but has not been run. `qk-warpdrive` matches packed `qk` bit for bit on SM121; on GB200 about one Q value in a million rounds one or two BF16 steps differently. NVFP4 and MXFP8 need SM100+. The launcher's pinned wheels are Linux AArch64, so it runs as-is on GB200 but not on x86 machines.

Unmasked single-image attention and denoiser optimization are on. Compilation can make the first edit slower; unmasked attention can change pixels slightly compared with the explicit mask.

| To change… | Pass at startup |
| --- | --- |
| Precision | `--precision bf16`, `--precision nvfp4` or `--precision mxfp8` instead of FP8. All three need the cached BF16 checkpoint. |
| Checkpoint | `--weights /path/to/checkpoint` for the startup precision. |
| Listen address | `--host` and `--port` (default: `127.0.0.1:7860`). Keep loopback unless you trust everyone on the network. |
| Attention or denoiser | `--no-unmasked-single-sample` restores the explicit mask; `--no-optimize-denoiser` turns off conditioning reuse and the denoiser compile option. |
| FP8 fusions | Separate from FlexGEMM. The pinned Spark nightly enables `residual`, [guarded `qk-warpdrive`](docs/warpdrive.md#packed-qk-on-spark) (packed `qk` fallback), `text`, `vae`, `swiglu-pack`, and `norm-pack`. Stable keeps `residual-aten` and packed `qk` by default. Use `--no-fp8-fusion` for none, or repeat `--fp8-fusion REGION` to **replace** the preset. |

For example, `uv run start_server.py --precision mxfp8` starts in MXFP8. Hardware support does not guarantee lower latency: in the [four-edit Spark comparison](docs/benchmarks/spark-quantization.md#same-input-runtime-by-editor-profile-before-the-kernel-changes), MXFP8 was slower than FP8 on all four edits but slightly closer to BF16 on average. See the [Spark guide](docs/spark.md#browser-editor) for profile details.

### Install

First install PyTorch and torchvision for your hardware (CUDA, ROCm, Apple
Silicon or CPU) with the command from
[pytorch.org/get-started](https://pytorch.org/get-started/locally/). Then:

```bash
pip install .
```

If you plan to modify the code, install in editable mode instead so changes
under `src/ideogram4/` take effect without reinstalling:

```bash
pip install -e .
```

### Model access

The model weights are **gated** on Hugging Face, so you must accept the gate and
authenticate before the code can download them — otherwise the download fails
with a `404` / `GatedRepoError`.

1. Open the model page for the weights you want
   ([ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev),
   [ideogram-ai/Ideogram-4.6-dev-fp8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) or
   [ideogram-ai/Ideogram-4.6-dev-nf4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4))
   and click **Agree and access repository** to accept the license gate.
2. Create a Hugging Face access token at
   [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and log in so the
   download is authenticated:

   ```bash
   hf auth login
   ```

   Alternatively, export the token directly: `export HF_TOKEN="hf_..."`.

### CLI

To edit an image, pass it with `--reference-image` and describe the change in
`--prompt`. The output comes back at the size of the input image:

```bash
python run_inference.py \
  --prompt "change the coat to deep green, keep everything else the same" \
  --reference-image portrait.png \
  --output edited.png
```

To keep editing, pass the result back in as the next `--reference-image`. To
combine images, repeat `--reference-image` and refer to each one by position
("put the jacket from image 1 on the model from image 2"). See the
[Prompting Guide](docs/prompting.md#prompting-with-reference-images) for how to
write edit prompts.

For text-to-image, leave out `--reference-image` and set the output size:

```bash
python run_inference.py \
  --prompt "a ginger cat wearing a tiny wizard hat reading a spellbook" \
  --width 1024 --height 1024 \
  --output out.png
```

#### Magic prompt

Ideogram 4.6 dev understands plain natural-language prompts, but gives better
results with a structured JSON caption. So by default the plain `--prompt` is
rewritten into a structured caption by a "magic prompt" LLM (pass
`--no-magic-prompt` to send your prompt to the model as written).

The default, and the preferred way to create magic prompts, is
`--magic-prompt-model qwen3-vl-lora`: Qwen3-VL with our magic-prompt LoRA, for
edits and for text-to-image. It needs no API key. There are two ways to run it:

- **On a [vLLM](https://docs.vllm.ai) server (preferred).** Serve Qwen3-VL with
  the LoRA and pass `--magic-prompt-url`; this is much faster. See
  [Magic prompt on a separate server](docs/prompting.md#faster-magic-prompt-on-a-separate-server)
  for the setup.
- **On the pipeline's own text encoder.** Without `--magic-prompt-url` the LoRA
  is attached to the text encoder the pipeline has already loaded. This saves
  GPU memory, because no second copy of the LLM is held, but it is slower. See
  [Local magic prompt](docs/prompting.md#local-magic-prompt-no-api-key).

Magic prompt can also run a hosted LLM (`--magic-prompt-model claude-opus-v1`
for Claude Opus) through [OpenRouter](https://openrouter.ai) with our **open-source** system prompts, one
for edits and one for text-to-image, picked automatically. It reads
`MAGIC_PROMPT_API_KEY` — get a key at https://openrouter.ai. Your prompt and any
reference images are then sent to OpenRouter and the LLM provider; with
`qwen3-vl-lora` or `--no-magic-prompt` no key is needed and nothing leaves your
machine (unless you point `--magic-prompt-url` at a server on another one).

You can also build the caption with your own LLM and system prompt. See the
[Prompting Guide](docs/prompting.md#magic-prompt) for details.

#### Quantized weights

To run the fp8 or nf4 weights, accept the gate on their model page and pass the
repo with `--weights-repo` (e.g. `--weights-repo ideogram-ai/Ideogram-4.6-dev-nf4`);
the loader detects the quantization from the checkpoint.

#### Safety screening with Hive

Prompt, reference image, and output safety screening is performed via [Hive](https://thehive.ai/).
Sign up and create a Text Moderation key and a Visual Content Moderation key,
then export them as `HIVE_TEXT_MODERATION_KEY` and `HIVE_VISUAL_MODERATION_KEY`
(or pass them via `--hive-text-key` / `--hive-visual-key`). Screening sends the
prompt, the reference images and the generated image to Hive; without a key that
check is skipped and `run_inference.py` prints a warning. See
[docs/safety.md](docs/safety.md).

For the sampler preset, parameter reference, and supported resolutions, see
[docs/inference.md](docs/inference.md).

#### Notes

- Ideogram 4.6 dev runs **without classifier-free guidance** (one transformer
  pass per step) in 12 steps. Its
  only sampler preset is `V4_6_TURBO_12`, which has no guidance schedule.
- The maximum output resolution is 4K: at most 4096×4096 pixels in total. The
  output image and every reference image must have each side between 256 and
  8192 pixels and an aspect ratio of at most 6:1; other sizes raise an error.
- Reference images are automatically resized so each side is a multiple of 32
  pixels and each image's area is at most 4096×4096 pixels, with at most 20480
  reference tokens total across all references. See [docs/inference.md](docs/inference.md#reference-image-conditioning)
  for details.
- `--width` and `--height` are required for text-to-image. With reference
  images, omit both and the output comes back at the size of the first reference
  image. See [docs/inference.md](docs/inference.md#output-size-with-reference-images).
- The hosted [Ideogram API](https://developer.ideogram.ai) behaves differently
  from this open-source code, so the same prompt and reference images can give
  different results there.

### Diffusers

Install [🧨 Diffusers](https://github.com/huggingface/diffusers) from `main`:

```bash
pip install git+https://github.com/huggingface/diffusers
pip install -U "transformers>=5.18.0" accelerate opencv-python
```

Text-to-image:

```python
import torch
from diffusers import Ideogram46Pipeline

pipe = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", dtype=torch.bfloat16)
pipe.to("cuda")  # or pipe.enable_model_cpu_offload() on GPUs with less memory

prompt = "a ginger cat wearing a tiny wizard hat reading a spellbook"
image = pipe(prompt, height=1024, width=1024, generator=torch.Generator("cuda").manual_seed(0)).images[0]
image.save("ideogram4_6.png")
```

Image editing: pass `reference_images`, one list of images per prompt. Without `height`/`width`, the output comes
back at the size of the first reference image:

```python
from diffusers.utils import load_image

reference = load_image(
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg"
)
image = pipe(
    "Make the astronaut's suit bright red, keep everything else the same",
    reference_images=[[reference]],
    generator=torch.Generator("cuda").manual_seed(0),
).images[0]
image.save("ideogram4_6_edit.png")
```

The defaults are the recommended 12-step sampler, without classifier-free guidance. For prompt upsampling with the
magic-prompt LoRA, the modular pipeline and LoRA loading, see the
[Diffusers documentation](https://huggingface.co/docs/diffusers/main/en/api/pipelines/ideogram4_6).

## Model Summary

Ideogram 4.6 dev is a flow-matching image editing and generation model built on a
**fully single-stream** Diffusion Transformer (DiT) architecture.

**Architecture:**
- **Fully single-stream DiT.** Text, reference-image, and output image tokens
  are packed into one unified sequence and processed through the same 34-layer
  transformer, with no separate branches per modality. This enables deep cross-modal interaction at
  every layer.
- **Vision-language model as text encoder.** Instead of a text-only encoder
  like CLIP or T5, Ideogram 4.6 dev uses
  [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct),
  a full vision-language model that provides far richer understanding of visual
  concepts. Hidden states are extracted from **13 intermediate layers** and
  concatenated, giving the model multi-scale semantic features ranging from
  surface-level token information to deep compositional understanding.
- **Reference-image conditioning.** Reference images are encoded with the same
  VAE into latent tokens (4×4 latent patches, 512 channels per token),
  projected through a dedicated input projection, and packed into the sequence
  between the text tokens and the output image tokens. Each prompt can take
  several reference images (subject to a total reference-token budget),
  enabling subject, style, and character consistency across generations.
- **No classifier-free guidance.** Sampling takes 12 steps with one transformer
  pass per step.
- **Flexible resolution.** Native support for resolutions up to 4K (at most
  4096×4096 pixels in total, each side a multiple of 16 and at least 256), with
  aspect ratios up to 6:1. A single model handles
  everything from square thumbnails to ultrawide banners, with the noise
  schedule auto-adjusting per resolution.

**Editing Capabilities:**
- **Precise, focused edits.** Describe one change and the model makes that
  change, keeping the rest of the image intact.
- **Multi-turn editing.** Use each result as the source for the next edit, from
  the first change to the finishing touch.
- **People, products and scenes.** Update a person's clothing or accessories,
  restyle or repair a product, or reimagine the setting, while the subject stays
  recognizable.
- **Colors and materials.** Recolor an object, try new colorways, or swap
  materials and finishes without moving a single element.
- **Text and layouts.** Add, extend or revise lettering in an image.
- **Multiple reference images.** Combine a subject, a product and a style from
  several images in one composition.

**Text-to-Image Capabilities:**
- **Structured JSON captions** give control over composition, style, lighting
  and typography from a single prompt, with bounding boxes to place subjects
  and text, and hex colors to set the palette.
- **Text rendering.** In-image text (signage, logos, captions, multi-line
  text) is rendered directly from the prompt.
- **Natural-language prompts** also work, for edits and for text-to-image. A
  structured caption, written by hand or by magic prompt, gives better results.

For full architecture details, see
[docs/model_architecture.md](docs/model_architecture.md). For a walkthrough of
how the pipeline components fit together, see
[docs/pipeline.md](docs/pipeline.md).

## Prompting Guide

Ideogram 4.6 dev understands plain natural-language prompts, and gives its best
results with **structured JSON captions** that follow our caption schema. You
can use an LLM to turn a natural-language prompt into a caption. Edits and
text-to-image use different captions.

**Editing.** The prompt describes the edit, not the whole image:

- **Describe one change at a time**, review the result, and use it as the
  source for the next edit.
- **Say what to keep** as well as what to change.
- **Refer to reference images by position** ("image 1", "image 2", ...), in
  the order you pass them, and say what each one is for.
- **Be concrete.** Give the color and material of what you add, quote text
  exactly, and name both ends of a style change ("from brushed steel to pale
  oak").
- **The structured form is the instruction caption**, which lists the changes
  and what stays the same. Magic prompt writes it for you.

**Text-to-image.** The caption describes the whole image:

- **Use JSON prompts** for maximum controllability — the model understands the
  structure natively.
- **Color palette conditioning** — specify a `color_palette` array of hex
  colors in the style description to steer the image's color scheme.
- **Aspect ratio flexibility** — Ideogram 4.6 dev supports a wide range of aspect
  ratios (any multiple-of-16 resolution up to 4K, at most 4096×4096 pixels in
  total, with each side at least 256). This
  is a key advantage for practical use: portraits, landscapes, banners,
  phone wallpapers, social media formats, etc.
- **Bounding-box layout** — specify `bbox` coordinates in the prompt to
  explicitly place subjects, text elements, and background regions.
- **Compositional control** — use `compositional_deconstruction` with optional bounding
  boxes and per-element descriptions for precise spatial layout.

**Why JSON?** A caption that names every object explicitly is the most
reliable way to get every requested object rendered.

**Don't want to write JSON by hand?** The model also accepts plain
natural-language prompts, and *magic prompt* closes the quality gap: it uses
an LLM to expand a plain-text prompt or edit request into a full structured
caption before generation, so you get JSON-quality results from a casual prompt. It runs by
default in `run_inference.py` (see the [CLI](#cli) section).

See [docs/prompting.md](docs/prompting.md) for a full guide.

## Documentation

| Document | Description |
| :------- | :---------- |
| [docs/prompting.md](docs/prompting.md) | How to prompt edits with reference images, how to write JSON prompts, color palette conditioning, aspect ratios |
| [docs/inference.md](docs/inference.md) | Sampler preset, parameter reference, resolutions, reference-image conditioning |
| [docs/model_architecture.md](docs/model_architecture.md) | Architecture diagram, DiT spec |
| [docs/pipeline.md](docs/pipeline.md) | Conceptual pipeline walkthrough — how all components fit together, including reference conditioning |
| [docs/development.md](docs/development.md) | Dev setup, pre-commit hooks, tests |
| [examples/lora_training](examples/lora_training/README.md) | Recommended settings for training your own LoRA with diffusers, for image-to-image and text-to-image |
| [docs/safety.md](docs/safety.md) | Pre-training, post-training, and inference-time safety mitigations; how to report violations |

## License

- **Code** (this repository, including the magic-prompt system prompts):
  Apache-2.0, see [LICENSE.md](LICENSE.md).
- **Model weights** (all three repos in the [Model Zoo](#model-zoo)):
  [Ideogram 4.6 Non-Commercial](model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL).
  It allows non-commercial use, and commercial use if your total annual revenue
  (including affiliates) is under US$1M. Offering the model to others as an API
  or hosting service is not covered and needs a separate agreement with
  Ideogram. For commercial use beyond these terms or API deals, contact [sales@ideogram.ai](mailto:sales@ideogram.ai). The license also covers what you may do with generated images, so
  read it before you build on the model.

## Citation

If you find the provided code or models useful for your research, consider citing them as:

```bibtex
@misc{ideogram-4-6-2026,
    author={Ideogram AI},
    title={{Ideogram 4.6 dev}},
    year={2026},
    howpublished={\url{https://ideogram.ai/}},
}
```

## We're Hiring!

We're looking for **Research Scientists** and **Research Engineers** to
work on next-generation generative models and the products built on top of
them. Interested candidates please apply https://jobs.ashbyhq.com/ideogram
