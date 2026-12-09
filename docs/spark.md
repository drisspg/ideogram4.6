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
Upload a still PNG or JPEG, describe the change, and click **Generate edit**.
The output pane shows actual denoising previews every three steps. **Download PNG**
saves the final image at the source dimensions, not the thumbnail resolution.
After an edit finishes, click **Compare** to inspect the original and final PNG
side by side. **1:1 pixels** shows native resolution; drag either image to pan
both together, or press **Fit** to see the whole image again.
The upload limit is 24 MiB / 4 megapixels, with sides of 256–4096 pixels and
an aspect ratio up to 6:1; the model also checks its 32-pixel edit grid.
Prompts and images stay on the Spark. Unlike the CLI's hosted options, this
private editor does not use an external prompt enhancer or Hive screening.

On the 128 GB Spark, `--materialize-nf4-blocks` keeps the denoiser's attention
and MLP weights in BF16 instead of unpacking them from NF4 at every step. This
uses about 12 GiB more memory; the text encoder and other NF4 layers stay
packed. Leave the option off on smaller devices. Add `--unmasked-single-sample`
to avoid constructing an all-true attention mask for a single edit. On GB10
this allows PyTorch to select flash attention. It can change pixel values
slightly; omit it when comparing to the explicit-mask reference. With those
two options, add **`--optimize-denoiser`** to reuse text and reference projections
across steps and fuse the BF16 rotary and SwiGLU pointwise operations with
ordinary PyTorch. The first request can pay a compilation cost.

### Choosing precision

The editor's **Denoiser precision** menu selects the checkpoint **and** the
arithmetic used by its quantized denoiser projections. It loads one pipeline at
a time. The first edit after a switch pays the reload cost. Models that are not
fully cached are shown as unavailable; an uploaded prompt never triggers a
remote download.

| Selection | Official weights | Denoiser computation |
| --- | --- | --- |
| NF4 | NF4 | BF16 activations. The fast service keeps decoded block weights resident. With `--fused-nf4-blocks` instead, decode packed weights tile by tile inside BF16 GEMM. |
| NF4-A4 (experimental) | NF4 | Quantize block inputs to NF4 too. Decode both packed operands for BF16 tensor-core GEMM; this is **not** native NVIDIA NVFP4 arithmetic. |
| FP8 | FP8 | Use the checkpoint's FP8 weights and row scales; dynamically scale activations to FP8 for supported denoiser projections. |
| BF16 | BF16 | BF16 weights and activations, without quantization of these projections. |

Text encoding, attention softmax, normalization, VAE, and sampling are not
uniformly low precision. NF4-A4 and FP8 activation quantization can change the
edit relative to BF16 activations; compare the result at the same seed. For
model access and official repo IDs see the [model zoo](../README.md#model-zoo).

To benchmark the fused NF4 projection against bitsandbytes and resident BF16
using the actual weights, run `examples/bench_nf4_gemm.py --help`; pass
`--checkpoint /path/to/nf4/snapshot/transformer --tokens 1302 6425 --peak-memory`.
This measures a projection, not browser delivery or the whole edit.

To launch manually from the checkout:

```bash
uv pip install --python .venv/bin/python -e '.[editor]'
gpu-run --no-wait 0 -- .venv/bin/python -m ideogram4.editor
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
encoding but not browser rendering. The first edit at a new size can be colder.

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

For repeatable comparisons, download the selected checkpoint once
(`.venv/bin/hf download REPO_ID`), then set `HF_HUB_OFFLINE=1`. Keep the
checkpoint, prompt, dimensions, seed and number of reference images fixed.
Use a long-lived pipeline for repeated generations: re-running the CLI starts
a new Python process each time.
