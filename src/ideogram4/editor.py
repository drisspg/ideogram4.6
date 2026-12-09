"""Single-user Spark editor. One resident pipeline serves streamed edits; nothing is archived."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import secrets
import socket
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import torch
import uvicorn
from PIL import Image, ImageOps
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import Message, Receive, Scope, Send

from ideogram4.low_precision import materialize_nf4_blocks
from ideogram4.pipeline_ideogram4_6 import (
  Ideogram4_6Pipeline,
  Ideogram4_6PipelineConfig,
  check_sizes,
)

MAX_UPLOAD = 24 * 1024 * 1024
MAX_REQUEST = MAX_UPLOAD + 64 * 1024  # Allow multipart headers, prompt, and seed.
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


def create_app(pipe: Ideogram4_6Pipeline, host: str = "127.0.0.1") -> Starlette:
  resolve_bind_address(host)
  busy = threading.Lock()

  def error(detail: str, code: int) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=code, headers=HEADERS)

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
    occupied = busy.locked()
    return JSONResponse(
      {
        "ready": not occupied,
        "busy": occupied,
        "message": "GPU busy" if occupied else "Spark ready",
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
    if declared > MAX_REQUEST:
      return error("Multipart request is too large.", 413)
    if not busy.acquire(blocking=False):
      return error("The Spark is processing another edit. Try again shortly.", 409)
    handed_off = False
    try:
      response = await start_edit(request, declared)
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

  async def start_edit(request: Request, declared: int) -> EditStream:
    received = 0

    async def bounded_receive() -> Message:
      nonlocal received
      message = await request.receive()
      if message["type"] == "http.request":
        received += len(message.get("body", b""))
        if received > MAX_REQUEST:
          raise HTTPException(413, "Multipart request is too large.")
        if received > declared or (
          not message.get("more_body") and received != declared
        ):
          raise HTTPException(400, "Upload does not match Content-Length.")
      return message

    upload_request = Request(request.scope, bounded_receive)
    try:
      with anyio.fail_after(UPLOAD_TIMEOUT):
        form = await upload_request.form(max_files=1, max_fields=2, max_part_size=16384)
      file = form.get("image")
      prompt = form.get("prompt")
      raw_seed = form.get("seed")
      if (
        not isinstance(file, UploadFile)
        or not isinstance(prompt, str)
        or not 0 < len(prompt.strip()) <= 4096
      ):
        raise ValueError(
          "Provide an image and an edit prompt (up to 4,096 characters)."
        )
      if file.size is None or file.size > MAX_UPLOAD:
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
      image = await anyio.to_thread.run_sync(read_image, file)
      check_sizes([[image]], config=pipe.config)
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
      try:
        publish("status", message="Encoding your reference and prompt…")
        if stopped.is_set():
          return
        with torch.inference_mode():
          result = pipe(
            prompt.strip(), reference_images=[[image]], seed=seed, on_preview=preview
          )[0]
        if not stopped.is_set():
          publish(
            "result",
            image=image_url(result, "PNG"),
            width=result.width,
            height=result.height,
            seed=seed,
          )
      except InterruptedError:
        pass
      except ValueError as exc:
        publish("error", message=str(exc))
      except Exception:
        logging.exception("Edit failed")
        publish(
          "error",
          message="The edit failed on the Spark. Try a smaller image or check the service log.",
        )
      finally:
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
      Route("/api/health", health),
      Route("/api/edit", edit, methods=["POST"]),
    ],
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=7860)
  parser.add_argument("--weights", default="ideogram-ai/Ideogram-4.6-dev-nf4")
  parser.add_argument(
    "--materialize-nf4-blocks",
    action="store_true",
    help="Use about 12 GiB extra memory to avoid repeatedly dequantizing attention and MLP weights.",
  )
  parser.add_argument(
    "--unmasked-single-sample",
    action="store_true",
    help="Use unmasked SDPA for the editor's single unpadded sequence.",
  )
  parser.add_argument(
    "--optimize-denoiser",
    action="store_true",
    help="Reuse conditioning across steps and compile the BF16 rotary and MLP pointwise operations.",
  )
  args = parser.parse_args()
  try:
    address = resolve_bind_address(args.host)
  except ValueError as exc:
    parser.error(str(exc))
  pipe = Ideogram4_6Pipeline.from_pretrained(
    config=Ideogram4_6PipelineConfig(
      weights_repo=args.weights,
      unmasked_single_sample=args.unmasked_single_sample,
      optimize_denoiser=args.optimize_denoiser,
    ),
    device="cuda",
    dtype=torch.bfloat16,
  )
  if args.materialize_nf4_blocks:
    materialize_nf4_blocks(pipe.conditional_transformer)
  uvicorn.run(
    create_app(pipe, args.host),
    host=address,
    port=args.port,
    proxy_headers=False,
    access_log=False,
  )


if __name__ == "__main__":
  main()
