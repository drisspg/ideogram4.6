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
