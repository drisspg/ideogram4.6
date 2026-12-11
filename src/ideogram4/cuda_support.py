"""Device checks shared by the FP8 kernels, fusions and block-scaled projections."""

import torch

# Row-wise E4M3 GEMMs and the Triton/CuTeDSL kernels that feed them (Hopper+).
FP8_CAPABILITY = (9, 0)
# Native NVFP4/MXFP8 block-scaled matrix multiplies (Blackwell+).
BLOCK_SCALED_CAPABILITY = (10, 0)


def has_capability(device: torch.device, minimum: tuple[int, int]) -> bool:
  return (
    device.type == "cuda"
    and torch.version.cuda is not None
    and torch.cuda.get_device_capability(device) >= minimum
  )


def gpu_arch(device: torch.device) -> str:
  """Return the arch-specific PTX target, e.g. sm_100a, for compiling to this device."""
  major, minor = torch.cuda.get_device_capability(device)
  return f"sm_{major}{minor}a"
