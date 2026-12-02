# Inference Reference

Detailed parameters, the sampler preset, and supported resolutions for
Ideogram 4.6 dev inference.

## Sampler Preset

Ideogram 4.6 dev runs **without classifier-free guidance** (one transformer pass
per step) in 12 steps. Its single named preset bundles the step count and the
schedule's `mu`, `std`, and `alpha` (the strength of the resolution shift of
the schedule mean):

| Preset | Steps | `mu` | `std` | `alpha` |
| :----- | :---: | :--: | :---: | :-----: |
| `V4_6_TURBO_12` | 12 | 1.25 | 2.25 | 0.25 |

`V4_6_TURBO_12` is the default, so `--sampler-preset` can be omitted:

```bash
python run_inference.py \
  --prompt "a cat wearing a tiny top hat" \
  --width 1024 --height 1024 \
  --output out.png
```

The registry lives in
[`ideogram4.sampler_configs.PRESETS_4_6`](../src/ideogram4/sampler_configs.py);
add a new entry there to define your own.

## Key Parameters

These are the keyword arguments accepted by `Ideogram4_6Pipeline.__call__`.
The defaults below apply when you call `pipe(...)` directly, and equal the
`V4_6_TURBO_12` preset that `run_inference.py` passes.

| Parameter | Default | Notes |
| :-------- | :-----: | :---- |
| `height` / `width` | `None` | Required for text-to-image. Must be multiples of 16. Each side at least 256, up to 4K (at most 4096×4096 pixels in total). Aspect ratios up to 6:1 or 1:6. With reference images, omit both to get an output the size of the first reference image ([details](#output-size-with-reference-images)). |
| `num_steps` | 12 | Number of sampling steps. |
| `mu` | 1.25 | Logit-normal schedule mean. Auto-adjusted for resolution. |
| `std` | 2.25 | Logit-normal schedule standard deviation. |
| `alpha` | 0.25 | Strength of the resolution adjustment of `mu`. |
| `seed` | `None` | Seed for the initial noise. With `None` the generator starts from PyTorch's fixed default seed, so repeated calls give the same image; pass different seeds to get different images. |
| `reference_images` | `None` | One list of PIL reference images per prompt (`list[list[PIL.Image]]`); an empty inner list means text-to-image for that prompt. See below. |
| `schedule` | `None` | A `LogitNormalSchedule` to use instead of the one built from `mu`, `std` and `alpha`. |
| `raise_on_caption_issues` | `True` | A JSON prompt that fails the [caption check](prompting.md#json-caption-schema) raises a `ValueError`; with `False` it warns and generates anyway. |

## CLI flags

`run_inference.py` flags not covered elsewhere (`python run_inference.py --help` lists all of them):

| Flag | Default | Notes |
| :--- | :-----: | :---- |
| `--output` | `output.png` | Where the image is saved. |
| `--seed` | `0` | Seed for the initial noise. The same seed and inputs give the same image, so change it to get a different one. |
| `--device` | auto | `cuda` if available, then `mps`, then `cpu`. |
| `--weights-repo` | `ideogram-ai/Ideogram-4.6-dev` | A Hugging Face repo id or a local directory in the same layout. |
| `--warn-on-caption-issues` | off | Warn instead of exiting when a JSON prompt fails the caption check. |
| `--snapback` / `--no-snapback` | on | Restore pixels the edit did not change from the first reference image. See [Keeping unedited pixels exact](#keeping-unedited-pixels-exact-snapback). |

## Reference-image conditioning

Ideogram 4.6 dev (`Ideogram4_6Pipeline`) supports image-to-image conditioning on
one or more reference images. From the CLI:

```bash
python run_inference.py \
  --prompt "the character from image 1 as a bronze statue, in the style of image 2" \
  --reference-image character.png \
  --reference-image style.png \
  --output out.png
```

Or directly from Python:

```python
from PIL import Image
from ideogram4 import PRESETS_4_6, Ideogram4_6Pipeline, Ideogram4_6PipelineConfig

pipe = Ideogram4_6Pipeline.from_pretrained(config=Ideogram4_6PipelineConfig())
preset = PRESETS_4_6["V4_6_TURBO_12"]
images = pipe(
  caption,  # structured JSON caption string
  reference_images=[[Image.open("character.png"), Image.open("style.png")]],
  height=1024,
  width=1024,
  num_steps=preset.num_steps,
  mu=preset.mu,
  std=preset.std,
  alpha=preset.alpha,
)
```

`reference_images` takes **one list per prompt**, so a batch of two prompts
with one reference each is `[[img_a], [img_b]]`. Passing `None` (or empty
inner lists) runs plain text-to-image.

### Reference image constraints

- Each reference image is automatically resized so that both sides are
  multiples of **32 pixels** (the pixel footprint of one reference token:
  8× VAE downsampling × 4×4 latent patching), emitting a warning when a
  resize happens.
- Each reference image is downscaled so its area is at most
  **4096×4096 pixels** (`max_reference_pixels`).
- After resizing, each reference image must be a size the model supports: every
  side from **256 to 8192 pixels** and an aspect ratio of at most **6:1**.
  Smaller or more elongated references raise a `ValueError`; they are not
  upscaled or cropped.
- The output image has the same limits (`height` and `width` from 256 to 8192
  pixels, at most 4096×4096 pixels in total, aspect ratio at most 6:1), on top of
  both sides being multiples of 16.
- Across all references for one prompt, at most **20480 reference tokens**
  (`max_reference_tokens`) are allowed; each token covers a 32×32-pixel tile.
  Exceeding the budget raises a `ValueError`.
- The prompt itself is still limited to **2048 text tokens**
  (`max_text_tokens`).

These limits live on
[`Ideogram4_6PipelineConfig`](../src/ideogram4/pipeline_ideogram4_6.py).

### Output size with reference images

`--width` and `--height` (`width` and `height` in Python) are required for
text-to-image. With reference images you can omit both, and the output comes
back at exactly the size of the first reference image, so an edit lines up with
the image it edits:

```bash
# input.png is 1000x750; edited.png is 1000x750 too
python run_inference.py \
  --prompt "make the hat bright red" \
  --reference-image input.png \
  --output edited.png
```

The model works on a 32-pixel grid, so when the reference's sides are not
multiples of 32 the image is generated at the nearest smaller size on the grid
(992×736 here) and then resized to the reference's size. In a Python batch,
every prompt needs a reference image and their first reference images must share
one size; otherwise pass `height` and `width`.

Passing `--width` and `--height` gives an output of exactly that size, whatever
the reference size is.

Regions the prompt does not mention can still differ slightly from the input.
The hosted [Ideogram API](https://developer.ideogram.ai) applies additional
processing to edits that is not part of this repository.

### Keeping unedited pixels exact (snapback)

The model regenerates every pixel of an edit, so regions the prompt does not
mention can drift slightly, and the drift adds up when each output is the
source of the next edit. Snapback restores the pixels an edit did not change
from the first reference image exactly. It is on by default and applies when the
output is the size of the first reference image (so not to text-to-image, or
when `--width` and `--height` set another size). An edit that changes the whole
image only slightly, such as a subtle restyle, can be partly reverted; pass
`--no-snapback` (`snapback=False` in Python) to get the raw model output.

## Weights and precision

- Weights load from
  [ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)
  by default (`Ideogram4_6PipelineConfig.weights_repo`); the repo is in
  diffusers layout (`transformer/`, `vae/`, `text_encoder/`, `tokenizer/`). A local directory with the same layout also
  works via `--weights-repo` / `weights_repo`.
- The default weights are bf16. The fp8 and nf4 repos listed in the README's
  [Model Zoo](../README.md#model-zoo) load the same way: pass the repo as
  `--weights-repo` / `weights_repo`, and the loader detects the quantization
  from the checkpoint.

## Supported Resolutions

Ideogram 4.6 dev natively supports any output resolution where both
height and width are multiples of 16, each side is at least 256, and the total is
at most 4K (4096×4096 pixels), with aspect ratios up to 6:1 or 1:6.

| Use case | Resolution | Aspect ratio |
| :------- | :--------: | :----------: |
| Square | 1024 × 1024 | 1:1 |
| Landscape | 1536 × 1024 | 3:2 |
| Portrait | 1024 × 1536 | 2:3 |
| Widescreen | 1920 × 1088 | ~16:9 |
| Ultrawide | 2048 × 768 | ~21:9 |
| 4K UHD | 3840 × 2160 | 16:9 |
| 4K square | 4096 × 4096 | 1:1 |
| Phone wallpaper | 1024 × 1792 | ~9:16 |
| Social banner | 1600 × 400 | 4:1 |

Resolution buckets use 16-pixel increments, giving fine-grained control over
output dimensions.

