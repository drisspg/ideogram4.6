"""Measure an edit through the running Spark editor, including upload and PNG delivery."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from time import perf_counter

import requests


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("image", type=Path)
  parser.add_argument("prompt")
  parser.add_argument("--url", default="http://127.0.0.1:7860")
  parser.add_argument(
    "--precision", help="Denoiser profile (omit to use the server default)"
  )
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--runs", type=int, default=1)
  args = parser.parse_args()
  if args.runs < 1:
    parser.error("--runs must be positive")
  data = {"prompt": args.prompt, "seed": str(args.seed)}
  if args.precision:
    data["precision"] = args.precision
  with requests.Session() as session:
    session.trust_env = False
    for run in range(1, args.runs + 1):
      previews = []
      with args.image.open("rb") as source:
        start = perf_counter()
        with session.post(
          args.url.rstrip("/") + "/api/edit",
          headers={"X-Editor-Request": "1"},
          data=data,
          files={"image": (args.image.name, source)},
          stream=True,
          timeout=(5, 300),
          allow_redirects=False,
        ) as response:
          response.raise_for_status()
          # Keep the server's HTTP chunks: each preview and PNG is flushed as one record.
          for line in response.iter_lines(chunk_size=None):
            record = json.loads(line)
            elapsed = round(perf_counter() - start, 3)
            if record["type"] == "error":
              raise RuntimeError(record["message"])
            if record["type"] == "preview":
              previews.append(elapsed)
            if record["type"] == "result":
              png = base64.b64decode(record["image"].split(",", 1)[1], validate=True)
              print(
                json.dumps(
                  {
                    "run": run,
                    "seed": record["seed"],
                    "precision": record.get("precision", args.precision),
                    "size": [record["width"], record["height"]],
                    "preview_s": previews,
                    "final_s": elapsed,
                    "png_sha256": hashlib.sha256(png).hexdigest(),
                  }
                ),
                flush=True,
              )
              break
          else:
            raise RuntimeError("Edit stream ended without a PNG result")


if __name__ == "__main__":
  main()
