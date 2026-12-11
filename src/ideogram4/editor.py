"""Single-user Spark editor. One resident pipeline serves streamed edits; nothing is archived."""

from __future__ import annotations

import asyncio
import base64
import gc
import hashlib
import io
import json
import logging
import math
import secrets
import socket
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import redirect_stdout
from dataclasses import dataclass, field, replace
from importlib import import_module
from logging.config import dictConfig
from pathlib import Path
from time import perf_counter
from typing import Annotated

import anyio
import torch
import typer
import uvicorn
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from PIL import Image, ImageChops, ImageCms, ImageOps
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import Message, Receive, Scope, Send
from uvicorn.config import LOGGING_CONFIG

from ideogram4.checkpoint_fp8 import (
  FLEX_TORCH_REVISION,
  enable_checkpoint_fp8_compute,
  resolve_fp8_backend,
)
from ideogram4.low_precision import enable_native_blocks, require_native_support
from ideogram4.pipeline_ideogram4_6 import (
  Ideogram4_6Pipeline,
  Ideogram4_6PipelineConfig,
  check_sizes,
)
from ideogram4.spark_fusions import (
  REGIONS,
  activate_spark_fusions,
  require_spark_fusions,
)

logger = logging.getLogger("ideogram4.editor")

MAX_UPLOAD = 24 * 1024 * 1024
MAX_REQUEST = 2 * MAX_UPLOAD + 64 * 1024  # Allow multipart headers and fields.
UPLOAD_TIMEOUT = 60.0
MAX_PIXELS = 2048**2
HEADERS = {
  "Cache-Control": "no-store",
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
}


def read_image(upload: UploadFile) -> Image.Image:
  try:
    with Image.open(upload.file, formats=("PNG", "JPEG")) as image:
      w, h = image.size
      if w * h > MAX_PIXELS or max(w, h) > 4096:
        raise ValueError(
          "Use an image up to 4,194,304 pixels, with sides no longer than 4096."
        )
      if getattr(image, "is_animated", False):
        raise ValueError("Please upload a still image, not an animation.")
      oriented = ImageOps.exif_transpose(image)
      if "A" in oriented.getbands() or "transparency" in oriented.info:
        rgba = oriented.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
      return oriented.convert("RGB")
  except (OSError, Image.DecompressionBombError) as exc:
    raise ValueError("Could not decode this image. Use a still PNG or JPEG.") from exc


def photo_to_png(data: bytes) -> bytes:
  from pillow_heif import HeifImageFile

  try:
    stream = io.BytesIO(data)
    with (
      Image.open(stream, formats=("TIFF",))
      if data.startswith((b"II*\0", b"MM\0*"))
      else HeifImageFile(stream)
    ) as photo:
      if photo.n_frames != 1:
        raise ValueError("Choose a single still photo.")
      if photo.width * photo.height > 100_000_000:
        raise ValueError(
          "This image is over 100 megapixels. Export a smaller copy first."
        )
      image = ImageOps.exif_transpose(photo)
      mode = "RGBA" if "A" in image.getbands() else "RGB"
      profile = image.info.get("icc_profile")
      if profile:
        if image.mode in {"P", "PA"}:
          image = image.convert(
            mode
          )  # The profile describes colors, not palette indices.
        # LittleCMS does not carry alpha from grayscale to RGB.
        alpha = image.getchannel("A") if image.mode == "LA" else None
        if alpha is not None:
          image = image.getchannel("L")
        try:
          image = ImageCms.profileToProfile(
            image,
            io.BytesIO(profile),
            ImageCms.createProfile("sRGB"),
            outputMode="RGB" if alpha is not None else mode,
          )
        except ImageCms.PyCMSError as exc:
          raise ValueError(
            "Could not convert this photo’s color profile to sRGB."
          ) from exc
        if alpha is not None:
          image.putalpha(alpha)
      else:
        image = image.convert(mode)
    width, height = image.size
    scale = min(1, 4096 / max(width, height), math.sqrt(MAX_PIXELS / (width * height)))
    image.thumbnail(
      (max(1, int(width * scale)), max(1, int(height * scale))),
      Image.Resampling.LANCZOS,
    )
    image.info.clear()  # Do not copy camera metadata into the browser's working PNG.
    encoded = io.BytesIO()
    image.save(encoded, "PNG")
    return encoded.getvalue()
  except (
    OSError,
    EOFError,
    RuntimeError,
    SyntaxError,
    Image.DecompressionBombError,
  ) as exc:
    raise ValueError("Could not decode this still photo.") from exc


def image_url(image: Image.Image, fmt: str) -> str:
  encoded = io.BytesIO()
  image.save(encoded, format=fmt)
  return f"data:image/{fmt.lower()};base64," + base64.b64encode(
    encoded.getbuffer()
  ).decode("ascii")


class EditStream(StreamingResponse):
  """Watch for disconnect even when the model has no frame ready to send."""

  def __init__(self, content: AsyncIterator[bytes], stopped: threading.Event):
    super().__init__(content, media_type="application/x-ndjson", headers=HEADERS)
    self.stopped = stopped

  async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
    try:
      async with anyio.create_task_group() as group:

        async def watch_disconnect() -> None:
          await self.listen_for_disconnect(receive)
          group.cancel_scope.cancel()

        group.start_soon(watch_disconnect)
        try:
          await self.stream_response(send)
        except OSError:
          pass  # ASGI servers may signal a disconnect on send first.
        finally:
          group.cancel_scope.cancel()
    finally:
      self.stopped.set()


def resolve_bind_address(host: str) -> str:
  if ":" in host:
    raise ValueError("IPv6 binds are not supported; use IPv4 or a hostname.")
  try:
    address = socket.gethostbyname(host)
  except OSError as exc:
    raise ValueError("Use a resolvable IPv4 address or hostname.") from exc
  if address == "0.0.0.0" or "*" in host or not host:
    raise ValueError(
      "Use a specific trusted LAN address or the default loopback address."
    )
  return address


SERVING_COMPONENTS = ("transformer", "text_encoder", "vae", "tokenizer")


@dataclass(frozen=True)
class Checkpoint:
  repo: str
  revision: str
  transformer_index_sha256: str
  encoder_config_sha256: str
  indexed_encoder: bool = True

  @property
  def setup_steps(self) -> str:
    return (
      f"Accept the license at https://huggingface.co/{self.repo}, log in with "
      "`uvx --from huggingface-hub hf auth login` (or set HF_TOKEN), then restart the "
      f"editor to download it, or run `uvx --from huggingface-hub hf download {self.repo} "
      f"--revision {self.revision}`."
    )

  def download(self) -> None:
    """Fetch the serving components of this pinned revision into the Hub cache."""
    snapshot_download(
      self.repo,
      revision=self.revision,
      allow_patterns=[f"{component}/*" for component in SERVING_COMPONENTS],
    )

  def resolve(self, weights: str | None) -> Path:
    """Resolve only local files and reject partial or mislabeled snapshots before eviction."""
    try:
      if weights is None or weights == self.repo:
        # Resolve a serving file rather than asking snapshot_download for the
        # entire repository (an offline cache need not include docs or LoRAs).
        marker = hf_hub_download(
          self.repo,
          "transformer/config.json",
          revision=self.revision,
          local_files_only=True,
        )
        root = Path(marker).parent.parent
      else:
        root = Path(weights).expanduser().resolve()
      denoiser = root / "transformer/diffusion_pytorch_model.safetensors.index.json"
      encoder = root / "text_encoder"
      # A --weights directory can have any name. Check the official manifests,
      # not a substring of that name, before using it for this compute profile.
      for manifest, digest in [
        (denoiser, self.transformer_index_sha256),
        (encoder / "config.json", self.encoder_config_sha256),
      ]:
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
          raise ValueError(f"{manifest.name} does not match the official checkpoint")
      required = [
        root / filename
        for filename in (
          "transformer/config.json",
          "vae/config.json",
          "vae/diffusion_pytorch_model.safetensors",
          "tokenizer/tokenizer.json",
          "tokenizer/tokenizer_config.json",
          "tokenizer/chat_template.jinja",
        )
      ]
      indices = [denoiser]
      if self.indexed_encoder:
        indices.append(encoder / "model.safetensors.index.json")
      else:
        required.append(encoder / "model.safetensors")
      for index in indices:
        shards = set(json.loads(index.read_bytes())["weight_map"].values())
        if not shards:
          raise ValueError(f"{index.name} lists no shards")
        required.extend(index.parent / shard for shard in shards)
      for filename in required:
        if not filename.is_file():
          raise FileNotFoundError(f"missing {filename.relative_to(root)}")
    except (LocalEntryNotFoundError, OSError, KeyError, TypeError, ValueError) as exc:
      if weights not in (None, self.repo):
        raise ValueError(
          f"Cannot use --weights {weights} ({exc}). Point it at a complete {self.repo} "
          "checkpoint, or drop --weights to use the Hugging Face cache."
        ) from exc
      raise ValueError(
        f"Cannot use {self.repo} locally ({exc}). {self.setup_steps}"
      ) from exc
    return root


def checkpoint_for(kind: str) -> Checkpoint:
  """NVFP4 and MXFP8 quantize the BF16 checkpoint at load."""
  return CHECKPOINTS["bf16" if kind in NATIVE_PROFILES else kind]


CHECKPOINTS = {
  "fp8": Checkpoint(
    "ideogram-ai/Ideogram-4.6-dev-fp8",
    "ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72",
    "e0e44dd348d17f0b928a107a95666092cb6c86d1b3bac5a904510be54ff2902d",
    "1f989f6e502d370fdbfd8e6a28de2cb576492517fd633438f33ca8f43b0c5e17",
  ),
  "bf16": Checkpoint(
    "ideogram-ai/Ideogram-4.6-dev",
    "3293483fef40536b15b2edbb9696ecb870432493",
    "300a1ccd26837792d1fe95509c0c248b15c17bf8d988df8e0d8027614a045036",
    "24db0009fc4d7801f0d1698b489a8ac3a3f38de0330088fd18444ea274e6b756",
    indexed_encoder=False,
  ),
}
NATIVE_PROFILES = {"nvfp4", "mxfp8"}
PRECISION_LABELS = {
  "fp8": "FP8 W8A8 · FP8 denoiser GEMM",
  "bf16": "BF16 · BF16 GEMM",
  "nvfp4": "NVFP4 W4A4 · block-scaled denoiser GEMM",
  "mxfp8": "MXFP8 W8A8 · block-scaled denoiser GEMM",
}


@dataclass
class EditorModels:
  """Own the only resident pipeline. Selection runs at startup or inside the edit slot."""

  default: str = "fp8"
  weights: str | None = None
  config: Ideogram4_6PipelineConfig = field(default_factory=Ideogram4_6PipelineConfig)
  fp8_fusions: frozenset[str] = frozenset()
  resident: Ideogram4_6Pipeline | None = field(default=None, init=False)
  precision: str | None = field(default=None, init=False)

  def check_device(self, kind: str) -> None:
    """Raise ValueError if this GPU or runtime cannot serve the profile."""
    if kind == "bf16" and not torch.cuda.is_available():
      raise ValueError("BF16 needs an accessible CUDA device.")
    if kind == "fp8" and not (
      torch.version.cuda is not None
      and torch.cuda.is_available()
      and torch.cuda.get_device_capability()[0] >= 9
    ):
      raise ValueError(
        "FP8 needs an NVIDIA CUDA device with compute capability "
        "9.0 or newer. Choose another precision."
      )
    if kind == "fp8":
      device = torch.device("cuda")
      require_spark_fusions(self.fp8_fusions, device)
      try:
        resolve_fp8_backend(device)
      except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    if kind in NATIVE_PROFILES:
      require_native_support(kind)

  def resolve(self, kind: str) -> Path:
    self.check_device(kind)
    override = self.weights if kind == self.default else None
    return checkpoint_for(kind).resolve(override)

  def download_default(self) -> None:
    """Fetch the startup checkpoint into the Hub cache if this GPU can serve it and it is missing.

    An explicit --weights is used as given, never downloaded.
    """
    if self.weights is not None:
      return
    try:
      self.check_device(self.default)
    except ValueError:
      return  # select() reports the device problem without fetching weights.
    checkpoint = checkpoint_for(self.default)
    try:
      checkpoint.resolve(None)
      return
    except ValueError:
      pass
    logger.info(
      "Downloading %s at %s (first run only)…", checkpoint.repo, checkpoint.revision
    )
    try:
      checkpoint.download()
    # Startup must still bind HTTP: gating, auth, disk, and transport errors
    # (httpx errors are not OSErrors) all end in the same setup guidance.
    except Exception as exc:  # noqa: BLE001
      logger.warning(
        "Could not download %s: %s. %s", checkpoint.repo, exc, checkpoint.setup_steps
      )

  def choices(self) -> dict[str, dict[str, str | bool]]:
    choices: dict[str, dict[str, str | bool]] = {}
    for kind, label in PRECISION_LABELS.items():
      choice: dict[str, str | bool] = {"label": label, "available": True}
      try:
        self.resolve(kind)
      except ValueError as exc:
        choice["available"] = kind == self.precision
        if not choice["available"]:
          choice["reason"] = str(exc)
      choices[kind] = choice
    return choices

  def select(self, precision: str) -> Ideogram4_6Pipeline:
    if self.resident is not None and self.precision == precision:
      return self.resident
    started = perf_counter()
    logger.info("Loading %s checkpoint…", precision)
    root = self.resolve(precision)
    self.precision = None
    self.resident = None
    gc.collect()
    if torch.cuda.is_initialized():
      torch.cuda.empty_cache()
    pipe = Ideogram4_6Pipeline.from_pretrained(
      config=replace(self.config, weights_repo=str(root)),
      device="cuda",
      dtype=torch.bfloat16,
    )
    if precision == "fp8":
      if not enable_checkpoint_fp8_compute(pipe.conditional_transformer):
        raise ValueError(
          "No eligible checkpoint FP8 denoiser weights found for W8A8 compute."
        )
      if self.fp8_fusions:
        activate_spark_fusions(pipe, self.fp8_fusions)
    elif precision in NATIVE_PROFILES:
      enable_native_blocks(pipe.conditional_transformer, precision)
    self.resident = pipe
    self.precision = precision
    logger.info("Model ready: %s in %.2f s", precision, perf_counter() - started)
    if precision == "fp8":
      logger.info(
        "Backend for eligible FP8 projections: %s; FP8 fusions: %s",
        resolve_fp8_backend(pipe.device),
        ", ".join(sorted(self.fp8_fusions)) or "none",
      )
    return pipe


def create_app(
  pipe: Ideogram4_6Pipeline | EditorModels, host: str = "127.0.0.1"
) -> Starlette:
  resolve_bind_address(host)
  busy = threading.Lock()

  def error(detail: str, code: int) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=code, headers=HEADERS)

  async def favicon(request: Request) -> Response:
    return FileResponse(
      Path(__file__).with_name("favicon.ico"), media_type="image/x-icon"
    )

  async def index(request: Request) -> Response:
    return FileResponse(
      Path(__file__).with_name("editor.html"),
      media_type="text/html",
      headers={
        **HEADERS,
        "X-Frame-Options": "DENY",
        "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
      },
    )

  async def health(request: Request) -> Response:
    profiles = {}
    available = True
    reason = ""
    if isinstance(pipe, EditorModels):
      choices = await anyio.to_thread.run_sync(pipe.choices)
      reason = str(choices[pipe.default].get("reason", ""))
      available = any(option["available"] for option in choices.values())
      profiles = {
        "precisions": choices,
        "precision": pipe.precision,
        "default_precision": pipe.default,
      }
    occupied = busy.locked()
    message = "GPU busy" if occupied else "Spark ready"
    if not occupied and not available:
      message = f"No precision available. {reason} Checking again shortly."
    return JSONResponse(
      {
        "ready": not occupied and available,
        "busy": occupied,
        **profiles,
        "message": message,
      },
      headers=HEADERS,
    )

  async def edit(request: Request) -> Response:
    # A foreign page cannot send this header without a successful CORS preflight.
    if request.headers.get("x-editor-request") != "1":
      return error("Submit the edit from the editor page.", 403)
    length = request.headers.get("content-length", "")
    if not length.isascii() or not length.isdecimal() or len(length) > 12:
      return error("A Content-Length is required.", 411)
    declared = int(length)
    converting = request.url.path in {"/api/convert-heif", "/api/convert-photo"}
    limit = MAX_UPLOAD if converting else MAX_REQUEST
    if declared > limit:
      return error("Multipart request is too large.", 413)
    if not busy.acquire(blocking=False):
      return error("The Spark is processing another edit. Try again shortly.", 409)
    handed_off = False
    try:
      upload_request = bounded_upload(request, declared, limit)
      if converting:
        with anyio.fail_after(UPLOAD_TIMEOUT):
          data = await upload_request.body()
        png = await anyio.to_thread.run_sync(photo_to_png, data)
        return Response(png, media_type="image/png", headers=HEADERS)
      response = await start_edit(upload_request)
      handed_off = True
      return response
    except HTTPException as exc:
      return error(str(exc.detail), exc.status_code)
    except TimeoutError:
      return error("Upload timed out. Try again.", 408)
    except ClientDisconnect:
      return error("Upload interrupted.", 400)
    except ValueError as exc:
      return error(str(exc), 400)
    finally:
      if not handed_off:
        busy.release()

  def bounded_upload(request: Request, declared: int, limit: int) -> Request:
    received = 0

    async def bounded_receive() -> Message:
      nonlocal received
      message = await request.receive()
      if message["type"] == "http.request":
        received += len(message.get("body", b""))
        if received > limit:
          raise HTTPException(413, "Multipart request is too large.")
        if received > declared or (
          not message.get("more_body") and received != declared
        ):
          raise HTTPException(400, "Upload does not match Content-Length.")
      return message

    return Request(request.scope, bounded_receive)

  async def start_edit(upload_request: Request) -> EditStream:
    try:
      with anyio.fail_after(UPLOAD_TIMEOUT):
        form = await upload_request.form(max_files=2, max_fields=3, max_part_size=16384)
      if any(len(form.getlist(name)) != 1 for name in form):
        raise ValueError("Each multipart field may be supplied only once.")
      if any(
        isinstance(part, UploadFile) and name not in {"image", "reference"}
        for name, part in form.multi_items()
      ):
        raise ValueError("Use image or reference for uploaded files.")
      file = form.get("image")
      reference = form.get("reference")
      prompt = form.get("prompt")
      precision = form.get(
        "precision", pipe.default if isinstance(pipe, EditorModels) else None
      )
      if precision is not None and (
        not isinstance(pipe, EditorModels)
        or not isinstance(precision, str)
        or precision not in PRECISION_LABELS
      ):
        raise ValueError(
          "Unsupported precision. Choose a profile advertised by /api/health."
        )
      raw_seed = form.get("seed")
      if (
        not isinstance(file, UploadFile)
        or not isinstance(prompt, str)
        or not 0 < len(prompt.strip()) <= 4096
      ):
        raise ValueError(
          "Provide an image and an edit prompt (up to 4,096 characters)."
        )
      if reference is not None and not isinstance(reference, UploadFile):
        raise ValueError("Reference must be an image file.")
      uploads = [file] if reference is None else [file, reference]
      if any(upload.size is None or upload.size > MAX_UPLOAD for upload in uploads):
        raise HTTPException(413, "Choose a file no larger than 24 MiB.")
      if raw_seed is None:
        seed = secrets.randbits(31)
      elif (
        isinstance(raw_seed, str)
        and raw_seed.isascii()
        and raw_seed.isdecimal()
        and len(raw_seed) <= 10
        and int(raw_seed) < 2**31
      ):
        seed = int(raw_seed)
      else:
        raise ValueError("Seed must be between 0 and 2147483647.")
      images = [
        await anyio.to_thread.run_sync(read_image, upload) for upload in uploads
      ]
      check_sizes([images], config=pipe.config)
    finally:
      await upload_request.close()

    loop = asyncio.get_running_loop()
    events: asyncio.Queue[bytes | None] = asyncio.Queue()
    stopped = threading.Event()

    def publish(kind: str, **data: object) -> None:
      record = json.dumps({"type": kind, **data}, separators=(",", ":")) + "\n"
      loop.call_soon_threadsafe(events.put_nowait, record.encode())

    def preview(step: int, total: int, frame: Image.Image) -> None:
      if stopped.is_set():
        raise InterruptedError
      publish("preview", step=step, total=total, image=image_url(frame, "JPEG"))

    def render() -> None:
      model: Ideogram4_6Pipeline | None = None
      started = perf_counter()
      logger.info(
        "Edit started: %dx%d, %d input image(s), precision=%s",
        *images[0].size,
        len(images),
        precision or "resident",
      )
      try:
        if stopped.is_set():
          return
        if isinstance(pipe, EditorModels):
          assert isinstance(precision, str)
          if precision != pipe.precision:
            publish("status", message=f"Loading {PRECISION_LABELS[precision]}…")
          model = pipe.select(precision)
        else:
          model = pipe
        if stopped.is_set():
          return
        publish("status", message="Encoding your reference and prompt…")
        with torch.inference_mode():
          result = model(
            prompt.strip(), reference_images=[images], seed=seed, on_preview=preview
          )[0]
        if not stopped.is_set():
          publish(
            "result",
            image=image_url(result, "PNG"),
            unchanged=(
              result.size == images[0].size
              and ImageChops.difference(result.convert("RGB"), images[0]).getbbox()
              is None
            ),
            width=result.width,
            height=result.height,
            seed=seed,
            precision=precision,
          )
          logger.info(
            "Edit completed: %dx%d in %.2f s", *result.size, perf_counter() - started
          )
      except InterruptedError:
        stopped.set()
      except ValueError as exc:
        logger.warning(
          "Edit rejected after %.2f s; details returned to the client",
          perf_counter() - started,
        )
        publish("error", message=str(exc))
      except torch.OutOfMemoryError:
        logger.warning(
          "Edit ran out of GPU memory after %.2f s", perf_counter() - started
        )
        publish(
          "error",
          message="The GPU ran out of memory. Choose a lower-memory precision or a smaller image and retry.",
        )
      except Exception:
        logger.exception("Edit failed after %.2f s", perf_counter() - started)
        publish(
          "error",
          message="The edit failed on the Spark. Try a smaller image or check the service log.",
        )
      finally:
        if stopped.is_set():
          logger.info("Edit cancelled after %.2f s", perf_counter() - started)
        # A new worker can evict the model as soon as the slot is released.
        model = None
        busy.release()
        loop.call_soon_threadsafe(events.put_nowait, None)

    async def stream() -> AsyncIterator[bytes]:
      while (event := await events.get()) is not None:
        yield event

    response = EditStream(stream(), stopped)
    loop.run_in_executor(None, render)
    return response

  return Starlette(
    middleware=[
      Middleware(TrustedHostMiddleware, allowed_hosts=[host, "localhost", "127.0.0.1"])
    ],
    routes=[
      Route("/", index),
      Route("/favicon.ico", favicon),
      Route("/api/health", health),
      Route("/api/edit", edit, methods=["POST"]),
      Route("/api/convert-heif", edit, methods=["POST"]),
      Route("/api/convert-photo", edit, methods=["POST"]),
    ],
  )


_COMMON_FP8_FUSIONS = frozenset({"qk", "text", "vae", "swiglu-pack", "norm-pack"})


def default_fp8_fusions() -> frozenset[str]:
  if torch.cuda.is_available():
    nightly = (
      torch.version.git_version == FLEX_TORCH_REVISION and torch.version.cuda == "13.2"
    )
    regions = _COMMON_FP8_FUSIONS | {"residual" if nightly else "residual-aten"}
    try:
      require_spark_fusions(regions, torch.device("cuda"))
    except ValueError as exc:
      logger.info("Automatic FP8 fusion preset inactive: %s", str(exc))
    else:
      if nightly:
        from ideogram4.warpdrive_qk import require_warpdrive_qk

        try:
          require_warpdrive_qk(torch.device("cuda"))
        except ValueError as exc:
          logger.info("Automatic FP8 fusion preset using packed Q/K: %s", str(exc))
        else:
          return regions - {"qk"} | {"qk-warpdrive"}
      return regions
  return frozenset()


def _import_qwen_for_editor() -> None:
  """Keep two Transformers docstring diagnostics out of the startup console."""
  # auto_docstring prints directly to stdout, not via logging or warnings.
  # Import before serving requests so the redirect never spans a live edit.
  output = io.StringIO()
  ignored: set[str] = set()
  try:
    with redirect_stdout(output):
      module = import_module("transformers.models.qwen3_vl.modeling_qwen3_vl")
    ignored = {
      f"[ERROR] `{field}` is part of Qwen3VLCausalLMOutputWithPast.__init__'s signature, "
      f"but not documented. Make sure to add it to the docstring of the function in {module.__file__}."
      for field in ("loss", "logits")
    }
  finally:
    for line in output.getvalue().splitlines(keepends=True):
      if line.rstrip("\r\n") not in ignored:
        sys.stdout.write(line)


main = typer.Typer(
  add_completion=False,
  pretty_exceptions_enable=False,
  context_settings={"help_option_names": ["-h", "--help"]},
)


@main.command()
def serve(
  ctx: typer.Context,
  host: Annotated[
    str, typer.Option(help="Address to listen on.", rich_help_panel="Server")
  ] = "127.0.0.1",
  port: Annotated[
    int, typer.Option(help="HTTP port.", rich_help_panel="Server")
  ] = 7860,
  precision: Annotated[
    str,
    typer.Option(
      help="Startup profile: " + ", ".join(PRECISION_LABELS) + ".",
      rich_help_panel="Model",
    ),
  ] = EditorModels.default,
  weights: Annotated[
    str | None,
    typer.Option(
      help="Local checkpoint or cached official repo ID for the startup profile.",
      rich_help_panel="Model",
    ),
  ] = None,
  unmasked_single_sample: Annotated[
    bool,
    typer.Option(
      help="Use unmasked attention for a single edit.", rich_help_panel="Performance"
    ),
  ] = True,
  optimize_denoiser: Annotated[
    bool,
    typer.Option(
      help="Reuse conditioning and compile denoiser operations.",
      rich_help_panel="Performance",
    ),
  ] = True,
  fp8_fusion: Annotated[
    list[str] | None,
    typer.Option(
      metavar="REGION",
      help="Replace the automatic preset. Repeat to combine: "
      + ", ".join(REGIONS)
      + ".",
      rich_help_panel="Performance",
    ),
  ] = None,
  no_fp8_fusion: Annotated[
    bool,
    typer.Option(
      "--no-fp8-fusion",
      help="Disable all FP8 fusions.",
      rich_help_panel="Performance",
    ),
  ] = False,
  download: Annotated[
    bool,
    typer.Option(
      help="Download the startup checkpoint from Hugging Face when it is not cached.",
      rich_help_panel="Model",
    ),
  ] = True,
) -> None:
  """Start the local image editor. One pipeline serves edits; nothing is archived."""
  if precision not in PRECISION_LABELS:
    raise typer.BadParameter(
      "Choose from " + ", ".join(PRECISION_LABELS), param_hint="--precision"
    )
  if no_fp8_fusion and fp8_fusion:
    raise typer.BadParameter("Cannot combine --no-fp8-fusion with --fp8-fusion.")
  for region in fp8_fusion or ():
    if region not in REGIONS:
      raise typer.BadParameter(
        f"Unknown region {region!r}. Choose from " + ", ".join(REGIONS),
        param_hint="--fp8-fusion",
      )
  try:
    address = resolve_bind_address(host)
  except ValueError as exc:
    raise typer.BadParameter(str(exc), param_hint="--host") from exc
  started = ctx.obj if ctx.obj is not None else perf_counter()
  logger.info(
    "Starting editor: torch %s, CUDA %s, precision=%s",
    torch.__version__,
    torch.version.cuda,
    precision,
  )
  _import_qwen_for_editor()
  models = EditorModels(
    default=precision,
    weights=weights,
    fp8_fusions=frozenset(fp8_fusion or ())
    if no_fp8_fusion or fp8_fusion
    else default_fp8_fusions(),
    config=Ideogram4_6PipelineConfig(
      unmasked_single_sample=unmasked_single_sample,
      optimize_denoiser=optimize_denoiser,
    ),
  )
  if download:
    models.download_default()
  try:
    models.select(models.default)
  except (ValueError, torch.OutOfMemoryError) as exc:
    logger.warning("Default precision unavailable: %s", str(exc))
  logger.info(
    "Editor initialization: %.2f s before HTTP bind (model %s)",
    perf_counter() - started,
    "ready" if models.resident is not None else "unavailable",
  )
  uvicorn.run(
    create_app(models, host),
    host=address,
    port=port,
    proxy_headers=False,
    access_log=False,
    log_config=None,
  )


def run(started: float | None = None) -> None:
  # Use the same stderr handler before model load and after HTTP bind.
  loggers = LOGGING_CONFIG["loggers"]
  dictConfig(
    {**LOGGING_CONFIG, "loggers": {**loggers, "ideogram4": loggers["uvicorn"]}}
  )
  main(obj=started)


if __name__ == "__main__":
  run()
