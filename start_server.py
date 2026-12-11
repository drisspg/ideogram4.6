# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#   "ideogram-4-6[editor]",
#   "torch==2.12.0",
#   "torchvision==0.27.0",
#   "transformers==5.10.1",
#   "bitsandbytes==0.49.2",
# ]
# [tool.uv.sources]
# ideogram-4-6 = { path = ".", editable = true }
# ///
"""Start the DGX Spark browser editor with its own uv-managed environment."""

from ideogram4.editor import main

if __name__ == "__main__":
  main()
