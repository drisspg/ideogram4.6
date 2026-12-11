# Spark editor, December 9 cu132 nightly

Use Linux AArch64, CPython 3.13.12 and a repo-local virtual environment. The
specific PyTorch build is `2.17.0.dev20261209+cu132`, Git
`bb6a67499572a6101c53a0e26cb0f0df45793794`; choose the same date and CUDA flavor
for torchvision. Do not let a resolver substitute another nightly. The stable
editor stack stays on Transformers 5.10.1, bitsandbytes 0.49.2, TorchAO 0.17.0,
CuTeDSL 4.8.1 and TVM FFI 0.1.16. The project’s `quack` extra installs direct
QuACK at `8bfb6922996e72e2898f575b96d7fb19f46fb8d9` for comparison with the
separate QuACK backend vendored by the nightly’s FlexGEMM.

For the browser editor, run `uv run start_server.py` from the checkout. It installs the verified nightly wheels directly and uses the nightly’s bundled FlexGEMM backend on supported GB10 projections. The manual environment below also includes research and comparison dependencies; it is not required for the launcher.

## Public-source install

Run at the checkout root. The URLs are public wheel artifacts; when you already
have any of the three wheels, pass its local wheel path to `uv pip install`
instead of its URL to avoid downloading it again. This recipe pins the nightly
and editor/CUDA compatibility dependencies; it does not lock unrelated transitive dependencies.

```bash
uv venv --python 3.13.12 .venv-spark-nightly
python="$PWD/.venv-spark-nightly/bin/python"
nightly=https://download-r2.pytorch.org/whl/nightly
uv pip install --python "$python" --prerelease explicit --link-mode hardlink \
  -e '.[editor,torchao,quack]' \
  "torch @ $nightly/cu132/torch-2.17.0.dev20261209%2Bcu132-cp313-cp313-manylinux_2_28_aarch64.whl#sha256=6826263e3acc8870cb904cc24c7ba8969c511367cb5db60d8a55d7e5bb7dc689" \
  "torchvision @ $nightly/cu132/torchvision-0.30.0.dev20261209%2Bcu132-py3-none-manylinux_2_28_aarch64.whl#sha256=a5bc3d750282780d0df939a013b4a70412d8e50378e4e3864673e69406f204c3" \
  "triton @ $nightly/triton-3.9.0%2Bgitb7ddcf86-cp312-abi3-linux_aarch64.whl#sha256=07eae673d5811be153d28d4fadeb2b7864cacc95f7541ad05ded9852c5969781" \
  'transformers==5.10.1' 'bitsandbytes==0.49.2' 'torchao==0.17.0' \
  'starlette==1.10.0' 'uvicorn==0.56.0' 'python-multipart==0.0.34' \
  'cuda-toolkit[cudart,cufft,cufile,cupti,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2' \
  'cuda-bindings==13.5.1' 'cuda-pathfinder==1.9.1' \
  'nvidia-cublas==13.4.3.11' 'nvidia-cuda-cccl==13.3.5.0.6' \
  'nvidia-cuda-cupti==13.2.86' 'nvidia-cuda-nvrtc==13.2.86' \
  'nvidia-cuda-runtime==13.2.86' 'nvidia-cudnn-cu13==9.28.1.4' \
  'nvidia-cufft==12.2.0.57' 'nvidia-cufile==1.17.1.22' \
  'nvidia-cusolver==12.2.0.11' 'nvidia-cusparse==12.7.10.12' \
  'nvidia-cusparselt-cu13==0.8.1.post1' 'nvidia-nccl-cu13==2.32.3' \
  'nvidia-nvjitlink==13.2.86' 'nvidia-nvshmem-cu13==3.8.0' 'nvidia-nvtx==13.2.86'
uv pip check --python "$python"
```

## Service and validation

Keep the existing working directory, `gpu-run` reservation, bind address, port,
editor flags and `HF_HUB_OFFLINE=1`. Only substitute the Python path in
`ExecStart`: `/home/drisspg/code/ideogram4.6/.venv-spark-nightly/bin/python`.
The installed PyTorch resolves its NVIDIA libraries inside the environment;
no `PYTHONPATH` or `LD_LIBRARY_PATH` is needed. To select FlexGEMM when the
backend selector is present, use `Environment=IDEOGRAM_FP8_BACKEND=auto` (or
`flex` to require it). This overrides the existing legacy QuACK opt-in.

Bitsandbytes 0.49.2 ships a CUDA 13.0 binary, not a CUDA 13.2 binary.
Set `BNB_CUDA_VERSION=130` on this pinned stack. The editor's official FP8 and
BF16-derived modes do not use BNB kernels, but two NF4 regression tests need
the override. With it the full nightly suite passed (251 tests).

A stable-to-nightly migration check on two 12-step edits found final RGB mean
absolute differences of 0.155/255 for a red denim jacket and 1.180/255 for a
blue cube. Both preserved the requested edit on visual review. This is not a
bitwise equivalence claim across PyTorch versions; on the same nightly the
jacket matched direct QuACK at all six saved stages.
