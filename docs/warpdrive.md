# WarpDrive

Installing this fork installs [Attention Gym’s WarpDrive](https://github.com/meta-pytorch/attention-gym/tree/12487231bc227c5c38f2f1faeeeec8541e35bb3f/attn_gym/warpdrive). Import it as `attn_gym.warpdrive`; do not install the unrelated `warpdrive` package from PyPI. The dependency is pinned to a Git commit, so a fresh source install needs Git and access to GitHub.

WarpDrive is a library for writing warp-specialized CuTeDSL kernels, not an inference backend. The `[linear]` extra supplies its kernel-authoring dependencies, including CuTeDSL for CUDA 13 on Linux. To check the install without launching a kernel:

```sh
python -c 'from attn_gym.warpdrive import Ring, WarpSpecialized'
```

GPU support depends on the kernel. For example, the [upstream GEMM tutorial](https://github.com/meta-pytorch/attention-gym/blob/12487231bc227c5c38f2f1faeeeec8541e35bb3f/docs/warpdrive/writing-kernels.md) targets SM100-family GPUs, not DGX Spark (SM121). A successful import does not establish that a particular kernel runs on Spark.
