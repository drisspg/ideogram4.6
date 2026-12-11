# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#   "ideogram-4-6[editor]",
#   "torch @ https://download-r2.pytorch.org/whl/nightly/cu132/torch-2.17.0.dev20261209%2Bcu132-cp313-cp313-manylinux_2_28_aarch64.whl#sha256=6826263e3acc8870cb904cc24c7ba8969c511367cb5db60d8a55d7e5bb7dc689",
#   "torchvision @ https://download-r2.pytorch.org/whl/nightly/cu132/torchvision-0.30.0.dev20261209%2Bcu132-py3-none-manylinux_2_28_aarch64.whl#sha256=a5bc3d750282780d0df939a013b4a70412d8e50378e4e3864673e69406f204c3",
#   "triton @ https://download-r2.pytorch.org/whl/nightly/triton-3.9.0%2Bgitb7ddcf86-cp312-abi3-linux_aarch64.whl#sha256=07eae673d5811be153d28d4fadeb2b7864cacc95f7541ad05ded9852c5969781",
#   "nvidia-cutlass-dsl[cu13]==4.8.1",
#   "apache-tvm-ffi==0.1.16",
#   "cuda-bindings==13.5.1",
#   "cuda-pathfinder==1.9.1",
#   "transformers==5.10.1",
#   "bitsandbytes==0.49.2",
# ]
# [tool.uv.sources]
# ideogram-4-6 = { path = ".", editable = true }
# ///
"""Start the DGX Spark FP8 editor on the pinned Linux AArch64 FlexGEMM nightly."""

import logging
import os
from time import perf_counter

if __name__ == "__main__":
  started = perf_counter()
  # bitsandbytes 0.49.2 ships a CUDA 13.0 binary, not a 13.2 binary.
  if os.environ.setdefault("BNB_CUDA_VERSION", "130") == "130":
    logging.getLogger("bitsandbytes.cextension").addFilter(
      lambda record: not (
        record.levelno == logging.WARNING
        and record.getMessage().startswith(
          "WARNING: BNB_CUDA_VERSION=130 environment variable detected; loading libbitsandbytes_cuda130.so.\n"
        )
      )
    )
  # Keep the pinned Triton 3.9 arithmetic when its implicit default changes.
  os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
  from ideogram4.editor import main

  main(obj=started)
