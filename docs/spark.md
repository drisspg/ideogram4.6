# Iterating on DGX Spark (GB10)

There are two useful starting points: a single denoiser block you can run without
weights, and the full CLI for testing real generations or edits.

## Environment

From the checkout root, activate its own environment with `source .venv/bin/activate`.
To recreate the environment used on this Spark (Linux aarch64, Python 3.13):

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e '.[torchao]' 'torch==2.12.0' 'torchvision==0.27.0' 'transformers==5.10.1' 'bitsandbytes==0.49.2' pytest
```

The commands below use the local `gpu-run` helper to reserve the Spark's only
GPU. Select it explicitly: GB10 has unified memory, and `nvidia-smi` can
report free device memory as N/A. On a standalone system without that helper,
run the Python command directly.

## Browser editor

The personal editor requires Python 3.11 or newer, keeps one pipeline resident,
and processes one edit at a time.
Upload a still PNG, JPEG, HEIC, or HEIF photo as **Image 1**, describe the change, and click **Edit from Original**.
Optionally add **Image 2** as a reference and refer to each image by number, e.g.
“Give the jacket in image 1 the fabric from image 2.” Image 1 determines the output size.
The output pane shows actual denoising previews every three steps. **Download PNG**
saves the final image at Image 1’s editing dimensions, not the thumbnail resolution.
Each finished result becomes Image 1 for the next instruction. In the **Edit tree**,
select any earlier version to branch without overwriting its children. The **Next input**
label and the generate button name the source for your next edit.
This history stays in the current tab. Click **Compare** to see a version beside
the source used for that step. **1:1 pixels** shows native resolution; drag either image to pan
both together, or press **Fit** to see the whole image again.
Use **Edit resolution** to cap each input at 4.2 MP (Maximum, the default),
2 MP (Large), 1 MP (Medium), or 0.5 MP (Small). The dimensions next to each
loaded image update for the next edit, even if that image is already in the tree.
The browser resizes only the submitted copies, preserving the aspect ratio without
upscaling. Choose a higher limit to reuse more of the original image; this cannot
add detail to a previous edit that was saved at a lower resolution. **Compare**
continues to show the source copy used for the displayed edit.

HEIC/HEIF photos up to 24 MiB are converted to an editing-size PNG on your Spark,
including in browsers without HEIC support. The original file is unchanged, and
the resolution selector uses the converted PNG. The editor accepts still images
up to 100 megapixels before resizing. Submitted images must fit within 24 MiB and
4,194,304 pixels, with sides of 256–4096 pixels and an aspect ratio up to 6:1.
The model also checks its 32-pixel edit grid.
Prompts and images stay on the Spark. Unlike the CLI's hosted options, this
private editor does not use an external prompt enhancer or Hive screening.

The editor uses unmasked attention by default for its single unpadded edit. On GB10 this allows PyTorch to select flash attention. Use `--no-unmasked-single-sample` when comparing to the explicit-mask reference; pixel values can differ. The editor also reuses conditioning and compiles BF16 denoiser pointwise operations by default. The first request can pay a compilation cost. Use `--no-optimize-denoiser` to disable this option and `--no-fp8-fusion` to disable the separate Spark FP8 preset.

### Choosing precision

Under **Advanced**, the **Denoiser precision** menu selects the checkpoint **and** the
arithmetic used by its quantized denoiser projections. It loads one pipeline at
a time. The first edit after a switch pays the reload cost. Models that are not
fully cached are shown as unavailable; an uploaded prompt never triggers a
remote download.

| Selection | Official weights | Denoiser computation |
| --- | --- | --- |
| FP8 (default) | FP8 | Use the checkpoint's E4M3 weights and row scales. Dynamically quantize inputs to E4M3 and run FP8 × FP8 GEMMs on the quantized denoiser projections. |
| NVFP4 | BF16 | Quantize the attention and MLP weights to packed E2M1 once at load. Dynamically quantize inputs to the same 4-bit format with a scale per 16 values. Both operands go into native block-scaled matmul. |
| MXFP8 | BF16 | Quantize the same weights once, and inputs at each forward, to E4M3 with a shared power-of-two scale per 32 values. Both operands go into native block-scaled matmul. |
| BF16 | BF16 | BF16 weights and activations, without quantization of these projections. |

On GB10, the verified [PyTorch nightly](spark-nightly.md) defaults to compiled
FlexGEMM with the QuACK backend for the four measured large FP8 projection
shapes. It multiplies the FP32 accumulator by the activation-row and
weight-column scales *before* storing BF16. The editor does not run this
expression eagerly: an eager FP8 intermediate would change the answer.
Short sequences and unsupported feature widths retain `torch._scaled_mm`. Eligible projections use the selected large-row backend from 4,096 rows upward. The checked-in sweep stops at 12,033; larger row counts are supported by the selector, not measured speedups.

`IDEOGRAM_FP8_BACKEND=auto` (default) uses PyTorch on other builds. To
compare on Spark, select `flex`, `quack` (standalone pinned `.[quack]`), or
`torch` before loading the checkpoint. The old `IDEOGRAM_QUACK_FP8=1`
continues to select standalone QuACK unless the new setting is present.

The released NF4 checkpoint uses a lookup table, not NVIDIA FP4. It is not an editor mode. NVFP4 here is a local conversion of the official BF16 denoiser, not a published NVIDIA-format checkpoint. Both block formats use a Triton packer that writes quantized values and hardware-layout scales together, followed by a PyTorch native block-scaled matrix multiply.

On the pinned nightly, set `IDEOGRAM_NVFP4_BACKEND=flex` before loading NVFP4 to
opt in to a fused output-scale operation. It keeps native packing and rounding;
the four supported projection widths now accept variable row counts of two or more.
Zero or one row and other projection widths stay on the native route. Existing GPU
measurements cover 1,302 and 6,425 rows, not all eligible lengths. The default is `torch`. See the
[whole-edit measurements and trace](benchmarks/spark-nightly-roofline.md).

Text encoding, attention softmax, normalization, VAE, and sampling are not
uniformly low precision. To see how the precision choice affects an edit, keep
the source image, prompt, and seed fixed. For
model access and official repo IDs see the [model zoo](../README.md#model-zoo).

See [GB10 layer sensitivity and measured edit performance](benchmarks/spark-quantization.md) for quality, latency, and hardware comparisons.

To launch manually from the checkout:

```bash
uv pip install --python .venv/bin/python -e '.[editor]'
.venv/bin/hf download ideogram-ai/Ideogram-4.6-dev-fp8 --revision ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72
HF_HUB_OFFLINE=1 gpu-run --no-wait 0 -- .venv/bin/python -m ideogram4.editor
```

The default listen address is loopback. On the laptop, forward the port with
`ssh -N -L 7860:127.0.0.1:7860 USER@SPARK`, then open
`http://127.0.0.1:7860`.

For direct access on trusted Wi-Fi, launch with `--host SPARK_LAN_IP` and open
`http://SPARK_LAN_IP:7860` on the laptop. Anyone who can reach that port can
submit edits, and HTTP is not encrypted. On other networks, keep the loopback
default and use the SSH tunnel. Do not expose this port to the Internet. When
the editor is bound to the LAN address, use that address rather than
`127.0.0.1` as the **remote** target of the SSH tunnel.

To measure what a laptop client receives, run this against the **running**
editor from a checkout with Python and requests installed:

```bash
python examples/bench_editor.py photo.png 'Turn the jacket red' --url http://SPARK_LAN_IP:7860 --seed 42 --runs 2
```

Each JSON line reports seconds from submission to each preview and the final
PNG, plus its SHA-256 for repeat comparisons. This includes HTTP and image
encoding but not browser rendering. Pass `--precision nvfp4` or `--precision mxfp8` to measure one of the native block formats on Spark. The first edit after a switch includes loading and packing from BF16; repeat before comparing warm latency.

To test the browser UI without running the editor service or using a GPU:

```bash
uv pip install --python .venv/bin/python pytest playwright
.venv/bin/playwright install chromium
.venv/bin/pytest -q tests/test_editor_browser.py
```

## Isolated NF4 projection benchmark

To compare on-chip NF4 decoding against bitsandbytes and resident BF16 with
actual checkpoint weights, run:

```bash
gpu-run --no-wait 0 -- .venv/bin/python examples/bench_nf4_gemm.py --checkpoint /path/to/nf4/snapshot/transformer --tokens 1302 6425 --peak-memory
```

This measures a projection, not browser delivery or the whole edit. The resident
BF16 comparison decodes the NF4 weights ahead of time; it is not an editor mode.

## No-download iteration

```bash
gpu-run --no-wait 0 -- .venv/bin/python examples/bench_spark_block.py --mode bf16 --tokens 512
gpu-run --no-wait 0 -- .venv/bin/python examples/bench_spark_block.py --mode mxfp8_mlp_padded --tokens 512
```

This times one full-width 4.6 denoiser block with batch size one and fixed
random weights and activations. It runs eagerly by default; add
`--compile-model` to compile before timing. It reports median warm forward time (ms)
and relative L2 output error against the same block before conversion. It does
**not** measure loading, the whole denoiser, prompt encoding, decoding, or image
quality. Change `--tokens` to probe a different packed sequence length;
`--help` lists the available precision modes.

To isolate the BF16 MLP gate on a QUACK-capable PyTorch nightly, run
`gpu-run --no-wait 0 -- ~/.venvs/nightly/bin/python examples/bench_flex_gate.py --tokens 1302`.
This checks eager, ordinary `torch.compile`, and explicit FlexGEMM with the
same inputs. It excludes the sibling/up and down projections, NF4 dequantization,
and compilation time. On GB10 at 1,302 rows the warm CUDA graph medians were
2.354, 2.103 and 2.140 ms respectively: the single fused FlexGEMM kernel did
not beat ordinary compilation at this shape. Measurements used PyTorch 2.14.0.dev20260706+cu132 and
transformer-nuggets at `a1b9281`. The web service does not require nightly or
this experimental kernel.

## Conditioning on the Spark

The editor doesn't run the text encoder on all the image and reference tokens.
It keeps the packed text prefix, then pads the *projected* features to the
denoiser length. For CUDA NF4 Qwen it retains masked rows up to the **next**
128-row boundary (or the original sequence length, if shorter). On GB10 this
preserved the full sequence's text features exactly in a sweep of ten prompt
lengths from 6 to 730 tokens with 1,280 trailing image/reference slots.
Trimming to the final text token changed the features. This is a measured
choice for this checkpoint and hardware, not a bitwise guarantee for every edit.

## Full inference

First [get access to the weights](../README.md#model-access). Start with the
[NF4 checkpoint](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) to
exercise the fast loader:

```bash
gpu-run --no-wait 0 -- .venv/bin/python run_inference.py --weights-repo ideogram-ai/Ideogram-4.6-dev-nf4 --no-magic-prompt --prompt 'A paper sailboat floating in a blue ceramic bowl' --width 512 --height 512 --seed 0 --output boat.png
```

For an edit, replace the size flags with `--reference-image boat.png`, change
the prompt to `make the sail red`, and use a different output filename.
`--no-magic-prompt` keeps prompt expansion out of the experiment.

For denoiser precision experiments, use the
[weight-only FP8 checkpoint](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8)
or the BF16 checkpoint instead. Start with `--torchao-linear bf16` for a
materialized BF16 comparison, then try `--torchao-linear mxfp8_mlp_padded`
or `--torchao-linear nvfp4_mlp` on the same input. These options do not
convert the shared text encoder or the VAE. NF4 checkpoints are for native
bitsandbytes inference, not torchao conversion. `--compile-model` is a separate
opt-in; the first call pays compilation costs.

For repeatable comparisons, download the selected checkpoint once with
`.venv/bin/hf download REPO_ID --revision COMMIT_SHA`. Pass the returned snapshot
**directory** to `--weights-repo` and set `HF_HUB_OFFLINE=1`; a repo ID alone
resolves cached `main`, not necessarily that revision. Keep the checkpoint,
prompt, dimensions, seed and number of reference images fixed.
Use a long-lived pipeline for repeated generations: re-running the CLI starts
a new Python process each time.
