# Ideogram 4.6 on DGX Spark

This fork of [Ideogram 4.6 dev](https://github.com/ideogram-oss/ideogram4.6) adds a
local browser editor and optimizes FP8 inference for NVIDIA GB10. Describe a
change, watch the preview, then keep editing the result or branch from an earlier version.

![The editor showing a blue denim jacket beside the cherry-red result, with the prompt and edit tree](assets/demo/spark-editor.webp)

## Quick start

On the Spark, install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
The [launcher](start_server.py) uses Linux AArch64 wheels and requires a CUDA 13.2-compatible driver.

### Model access

Accept the [FP8 model terms](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8)
on Hugging Face, then log in with the same account on the Spark:

```bash
git clone https://github.com/drisspg/ideogram4.6.git
cd ideogram4.6
uvx --from huggingface-hub hf auth login
```

### Start the editor

From the checkout, run:

```bash
uv run start_server.py
```

On first launch, uv sets up Python 3.13 and the [pinned PyTorch nightly](docs/spark-nightly.md)
in a separate environment. The server downloads the FP8 files it needs and reuses
them on later starts. Use `--no-download` for cached weights only or `--help` for all options.

Open <http://127.0.0.1:7860> on the Spark. **From a laptop**, first open an SSH
tunnel in a laptop terminal and leave it running, then visit the same URL:

```bash
ssh -N -L 7860:127.0.0.1:7860 USER@SPARK
```

Keep the default loopback address. Anyone who can reach the server can submit edits.

### Try an edit

Drop a photo into **Image 1**, describe what to change, and click **Edit from Original**.
The first edit can take longer while kernels compile. Use **Compare** to inspect the
result or select a version in the **Edit tree** to branch from it. **Download PNG**
before closing the tab: the server doesn’t save your history.

## Model zoo

| Weights | Use |
| --- | --- |
| [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | Editor default |
| [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | Accept the BF16 terms, then use `--precision bf16`, `--precision nvfp4` or `--precision mxfp8` |
| [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | CLI only, distinct from NVFP4 |

See [editor settings](docs/spark.md#browser-editor), [precision benchmarks](docs/benchmarks/spark-quantization.md)
and [WarpDrive kernels](docs/warpdrive.md).

## CLI

For scripted edits and text-to-image generation, follow the [CLI environment setup](docs/spark.md#environment)
and [inference examples](docs/spark.md#full-inference). See [CLI flags](docs/inference.md#cli-flags)
for all options. For Diffusers and other platforms,
see the [upstream README](https://github.com/ideogram-oss/ideogram4.6#quick-start).

## License

[Apache-2.0](LICENSE.md) covers the code. The weights and outputs are subject to
[Ideogram’s separate terms](model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL),
including restrictions on commercial use and hosting.
