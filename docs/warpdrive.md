# WarpDrive

Installing this fork installs [Attention Gym’s WarpDrive](https://github.com/meta-pytorch/attention-gym/tree/12487231bc227c5c38f2f1faeeeec8541e35bb3f/attn_gym/warpdrive). Import it as `attn_gym.warpdrive`; do not install the unrelated `warpdrive` package from PyPI. The dependency is pinned to a Git commit, so a fresh source install needs Git and access to GitHub.

WarpDrive is a library for writing warp-specialized CuTeDSL kernels, not an inference backend. The `[linear]` extra supplies its kernel-authoring dependencies, including CuTeDSL for CUDA 13 on Linux. To check the install without launching a kernel:

```sh
python -c 'from attn_gym.warpdrive import Ring, WarpSpecialized'
```

GPU support depends on the kernel. For example, the [upstream GEMM tutorial](https://github.com/meta-pytorch/attention-gym/blob/12487231bc227c5c38f2f1faeeeec8541e35bb3f/docs/warpdrive/writing-kernels.md) targets SM100-family GPUs, not DGX Spark (SM121). A successful import does not establish that a particular kernel runs on Spark.

### Packed Q/K on Spark

WarpDrive computes Q/K weighted RMS normalization and rotary position embeddings in one launch and leaves V unchanged. On Linux SM121, the FP8 editor defaults to `qk-warpdrive` on the [pinned FlexGEMM nightly](spark-nightly.md) when the pinned WarpDrive dependencies are available. Otherwise that nightly keeps packed `qk` and the rest of its fusion preset. The stable preset still defaults to packed `qk`; `--fp8-fusion qk-warpdrive` is an explicit alternative to `--fp8-fusion qk` on supported builds. Do not specify both. Unsupported explicit requests raise an error.

The nightly accepts variable positive token counts: the launch grid scales with sequence length. It requires canonical singleton BF16 inputs with 18 heads of dimension 256 and a packed QKV buffer smaller than 2 GiB for 32-bit indexing. Stable, which does not run the nightly first-use comparison, retains the two verified token counts (1,300 and 6,432). Ineligible inputs still use packed Q/K, including noncanonical layouts and overridden normalization. The packed route also stays in use when compilation is disabled or the default compiler stance/backend is overridden: eager and Inductor rotary do not always produce the same sign for zero.

On the pinned nightly, the first eligible use outside CUDA graph capture on each device and shape compares the WarpDrive Q and K bits against the real packed outputs for that input. If the bits differ or WarpDrive cannot initialize, that device and shape keep using packed Q/K for the rest of the process. A passing sample enables subsequent WarpDrive calls without another comparison; it does not establish parity for future inputs. No nightly speedup has been measured.

To exercise the GPU regression tests, set `IDEOGRAM_TEST_WARPDRIVE_QK_GPU=1` and run `pytest -q tests/test_warpdrive_qk.py -k 'test_cuda_'` on a reserved stable SM121.
