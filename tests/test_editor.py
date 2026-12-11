import asyncio
import base64
import io
import json
import threading
from dataclasses import replace

import pytest
from PIL import Image, ImageCms

pytest.importorskip("httpx")
pytest.importorskip("starlette")
pytest.importorskip("uvicorn")
pytest.importorskip("python_multipart")
import httpx
from starlette.testclient import TestClient

from ideogram4 import editor
from ideogram4.editor import create_app
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6PipelineConfig


class EditModel:
  config = Ideogram4_6PipelineConfig()

  def __call__(self, prompt, *, reference_images, seed, on_preview):
    assert prompt == "make it blue"
    assert seed == 42
    src = reference_images[0][0]
    assert src.getpixel((0, 0)) == (255, 0, 0)
    frame = Image.new("RGB", (64, 64), "purple")
    on_preview(3, 12, frame)
    return [Image.new("RGB", src.size, "blue")]


def upload(size=(513, 321)):
  encoded = io.BytesIO()
  Image.new("RGB", size, "red").save(encoded, "PNG")
  return {"image": ("source.png", encoded.getvalue(), "image/png")}


@pytest.mark.parametrize("name", ["0", "0.0", "0.0.0.0"])
def test_unspecified_bind_is_rejected(name):
  with pytest.raises(ValueError, match="specific trusted LAN"):
    create_app(EditModel(), name)


def test_ipv6_bind_is_rejected():
  with pytest.raises(ValueError, match="IPv6"):
    create_app(EditModel(), host="::1")


def test_file_size_limit_excludes_multipart_overhead(monkeypatch):
  files = upload()
  name, data, mime = files["image"]
  monkeypatch.setattr(editor, "MAX_UPLOAD", len(data))
  with TestClient(
    create_app(EditModel()),
    base_url="http://localhost",
    headers={"X-Editor-Request": "1"},
  ) as client:
    for content, expected in [(data + b"x", 413), (data, 200)]:
      response = client.post(
        "/api/edit",
        files={"image": (name, content, mime)},
        data={"prompt": "make it blue", "seed": "42"},
      )
      assert response.status_code == expected


def test_convert_phone_photo_to_editable_png():
  heif = pytest.importorskip("pillow_heif")
  data = io.BytesIO()
  phone = Image.new("RGB", (320, 256), "red")
  exif = Image.Exif()
  exif[315] = "Private artist"
  phone.info["exif"] = exif.tobytes()
  heif.from_pillow(phone).save(data)
  with heif.HeifImageFile(io.BytesIO(data.getvalue())) as original:
    assert original.getexif()[315] == "Private artist"
  with TestClient(create_app(EditModel()), base_url="http://localhost") as client:
    assert client.post("/api/convert-heif", content=data.getvalue()).status_code == 403
    client.headers["X-Editor-Request"] = "1"
    response = client.post("/api/convert-heif", content=data.getvalue())
    assert response.status_code == 200, response.text[:128]
    with Image.open(io.BytesIO(response.content)) as im:
      assert im.format == "PNG" and im.size == (320, 256)
      assert not im.getexif()
      assert im.convert("RGB").getpixel((10, 10))[0] > 245
    assert client.post("/api/convert-heif", content=b"not HEIF").status_code == 400
    clipboard = io.BytesIO()
    Image.new("RGB", (320, 256), "green").save(clipboard, "TIFF")
    response = client.post("/api/convert-photo", content=clipboard.getvalue())
    assert response.status_code == 200
    with Image.open(io.BytesIO(response.content)) as image:
      assert image.format == "PNG" and image.getpixel((10, 10))[:3] == (0, 128, 0)


@pytest.mark.parametrize("palette", [False, True], ids=["rgba", "palette"])
def test_photo_conversion_applies_profile_but_removes_private_metadata(palette):
  # Swap the red and blue primaries in an sRGB matrix profile: source red is sRGB blue.
  profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
  profile = (
    profile.replace(b"rXYZ", b"xXYZ")
    .replace(b"bXYZ", b"rXYZ")
    .replace(b"xXYZ", b"bXYZ")
  )
  source = io.BytesIO()
  if palette:
    image = Image.new("P", (256, 256))
    image.putpalette([255, 0, 0] + [0] * 765)
  else:
    image = Image.new("RGBA", (256, 256), (255, 0, 0, 127))
  image.save(source, "TIFF", icc_profile=profile, tiffinfo={315: "Private artist"})
  with Image.open(io.BytesIO(editor.photo_to_png(source.getvalue()))) as png:
    assert png.getpixel((0, 0)) == ((0, 0, 255) if palette else (0, 0, 255, 127))
    assert not png.getexif() and "icc_profile" not in png.info


def test_profiled_grayscale_tiff_preserves_alpha():
  # Build a gray profile using the sRGB profile's white point and tone curve.
  profile = bytearray(
    ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
  )
  profile[16:20] = b"GRAY"
  source = io.BytesIO()
  Image.new("LA", (256, 256), (64, 127)).save(
    source, "TIFF", icc_profile=bytes(profile).replace(b"rTRC", b"kTRC")
  )
  with Image.open(io.BytesIO(editor.photo_to_png(source.getvalue()))) as png:
    assert png.getpixel((0, 0)) == (64, 64, 64, 127)


def test_two_images_are_ordered_and_primary_controls_output():
  class TwoImageModel:
    config = Ideogram4_6PipelineConfig()

    def __call__(self, prompt, *, reference_images, **kwargs):
      assert len(reference_images) == 1
      primary, reference = reference_images[0]
      assert primary.size == (513, 321) and primary.getpixel((0, 0)) == (255, 0, 0)
      assert reference.size == (640, 512) and reference.getpixel((0, 0)) == (0, 128, 0)
      return [primary]

  encoded = io.BytesIO()
  Image.new("RGB", (640, 512), "green").save(encoded, "PNG")
  files = {**upload(), "reference": ("reference.png", encoded.getvalue(), "image/png")}
  with TestClient(
    create_app(TwoImageModel()),
    base_url="http://localhost",
    headers={"X-Editor-Request": "1"},
  ) as client:
    response = client.post("/api/edit", files=files, data={"prompt": "edit"})
    assert response.status_code == 200
    result = json.loads(response.text.splitlines()[-1])
    assert result["type"] == "result"
    assert result["unchanged"] is True
    assert (result["width"], result["height"]) == (513, 321)

  config = TwoImageModel.config
  primary = Image.new("RGB", (513, 321))
  reference = Image.new("RGB", (640, 512))
  assert editor.check_sizes(
    [[primary, reference]], config=config
  ) == editor.check_sizes([[primary]], config=config)


@pytest.mark.parametrize("field", ["image", "reference", "prompt", "seed"])
def test_duplicate_fields_are_rejected(field):
  files = list(upload().items())
  data = [("prompt", "make it blue"), ("seed", "42")]
  if field in ("image", "reference"):
    files.extend([(field, upload()["image"])] * (2 if field == "reference" else 1))
  else:
    data.append((field, "42" if field == "seed" else "make it blue"))
  # Multipart fields can also be supplied as filename-less parts.
  files.extend((name, (None, value)) for name, value in data)
  with TestClient(
    create_app(EditModel()),
    base_url="http://localhost",
    headers={"X-Editor-Request": "1"},
  ) as client:
    response = client.post("/api/edit", files=files)
    assert response.status_code == 400
    assert client.get("/api/health").json()["ready"]


def test_misspelled_reference_is_rejected():
  with TestClient(
    create_app(EditModel()),
    base_url="http://localhost",
    headers={"X-Editor-Request": "1"},
  ) as client:
    response = client.post(
      "/api/edit", files={**upload(), "ref": upload()["image"]}, data={"prompt": "edit"}
    )
    assert response.status_code == 400 and "reference" in response.json()["detail"]
    assert client.get("/api/health").json()["ready"]


def test_reference_validation_and_individual_size_limit(monkeypatch):
  primary = upload()["image"]
  monkeypatch.setattr(editor, "MAX_UPLOAD", len(primary[1]))
  with TestClient(
    create_app(EditModel()),
    base_url="http://localhost",
    headers={"X-Editor-Request": "1"},
  ) as client:
    for reference, expected in [
      (("large.png", primary[1] + b"x"), 413),
      (("bad.png", b"bad"), 400),
      ((None, "not a file"), 400),
    ]:
      response = client.post(
        "/api/edit",
        files={"image": primary, "reference": reference},
        data={"prompt": "make it blue", "seed": "42"},
      )
      assert response.status_code == expected
      assert client.get("/api/health").json()["ready"]


def test_combined_reference_token_limit_is_checked_before_render():
  class LimitedModel:
    config = replace(Ideogram4_6PipelineConfig(), max_reference_tokens=150)

    def __call__(self, *args, **kwargs):
      pytest.fail("invalid references must not reach the model")

  primary = upload((320, 320))["image"]
  assert editor.check_sizes(
    [[Image.new("RGB", (320, 320))]], config=LimitedModel.config
  )
  with TestClient(
    create_app(LimitedModel()),
    base_url="http://localhost",
    headers={"X-Editor-Request": "1"},
  ) as client:
    response = client.post(
      "/api/edit",
      files={"image": primary, "reference": primary},
      data={"prompt": "edit"},
    )
    assert response.status_code == 400
    assert "max_reference_tokens" in response.json()["detail"]
    assert client.get("/api/health").json()["ready"]


def test_editor_serves_tab_icon():
  with TestClient(create_app(EditModel()), base_url="http://localhost") as client:
    response = client.get("/favicon.ico")
    assert response.status_code == 200
    with Image.open(io.BytesIO(response.content)) as icon:
      assert icon.format == "ICO" and icon.size == (48, 48)


def test_local_editor_stream(caplog):
  caplog.set_level("INFO", logger="ideogram4.editor")
  with TestClient(create_app(EditModel()), base_url="http://localhost") as client:
    assert client.get("/").status_code == 200
    assert (
      client.get("/api/health", headers={"Host": "other.example"}).status_code == 400
    )
    assert client.post("/api/edit").status_code == 403
    client.headers["X-Editor-Request"] = "1"
    assert client.get("/api/health").json()["ready"]
    result = client.post(
      "/api/edit", files=upload(), data={"prompt": "make it blue", "seed": "42"}
    )
    assert result.status_code == 200
    status, preview, final = [json.loads(line) for line in result.iter_lines()]
    assert [status["type"], preview["type"], final["type"]] == [
      "status",
      "preview",
      "result",
    ]
    assert (preview["step"], preview["total"]) == (3, 12)
    assert preview["image"].startswith("data:image/jpeg;base64,")
    png = Image.open(io.BytesIO(base64.b64decode(final["image"].split(",")[1])))
    assert png.format == "PNG" and png.size == (513, 321)
    assert (final["width"], final["height"], final["seed"]) == (*png.size, 42)
    assert png.getpixel((0, 0)) == (0, 0, 255)
    assert "Edit started" in caplog.text and "Edit completed" in caplog.text
    assert "513x321" in caplog.text and "make it blue" not in caplog.text
    assert final["unchanged"] is False


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "APNG"])
def test_only_still_png_and_jpeg_with_white_background(fmt):
  class ImageModel(EditModel):
    def __call__(self, prompt, *, reference_images, **kwargs):
      return [reference_images[0][0]]

  frame = Image.new("RGBA", (512, 320), (255, 0, 0, 0))
  encoded = io.BytesIO()
  if fmt == "APNG":
    frame.save(
      encoded,
      "PNG",
      save_all=True,
      append_images=[Image.new("RGBA", frame.size, "red")],
    )
  elif fmt == "JPEG":
    frame.convert("RGB").save(encoded, fmt)
  else:
    frame.save(encoded, fmt)
  with TestClient(
    create_app(ImageModel()),
    base_url="http://localhost",
    headers={"X-Editor-Request": "1"},
  ) as client:
    response = client.post(
      "/api/edit",
      files={"image": ("image", encoded.getvalue())},
      data={"prompt": "edit"},
    )
    if fmt in ("WEBP", "APNG"):
      assert response.status_code == 400
    else:
      assert response.status_code == 200
      image = json.loads(response.text.splitlines()[-1])["image"]
      with Image.open(io.BytesIO(base64.b64decode(image.split(",")[1]))) as output:
        with Image.open(io.BytesIO(encoded.getvalue())) as source:
          expected = (255, 255, 255) if fmt == "PNG" else source.getpixel((0, 0))
          assert output.getpixel((0, 0)) == expected


def test_upload_errors_release_slot(monkeypatch):
  app = create_app(EditModel())
  monkeypatch.setattr(editor, "MAX_REQUEST", 256)
  monkeypatch.setattr(editor, "UPLOAD_TIMEOUT", 0.05)

  async def exercise():
    async def oversized():
      yield b'--test\r\nContent-Disposition: form-data; name="image"; filename="x"\r\n\r\n'
      yield b"x" * 200

    async def stalled():
      await asyncio.Event().wait()
      yield b""

    async with httpx.AsyncClient(
      transport=httpx.ASGITransport(app=app),
      base_url="http://localhost",
      headers={"X-Editor-Request": "1"},
    ) as client:
      for body, length, code in [
        (oversized(), 240, 413),
        (b"123", 257, 413),
        (stalled(), 12, 408),
        (b"broken", 6, 400),
      ]:
        response = await asyncio.wait_for(
          client.post(
            "/api/edit",
            headers={
              "Content-Type": "multipart/form-data; boundary=test",
              "Content-Length": str(length),
            },
            content=body,
          ),
          1,
        )
        assert response.status_code == code and response.json()["detail"]
        assert (await client.get("/api/health")).json()["ready"]

  asyncio.run(exercise())


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_disconnect_keeps_slot_until_worker_stops(spec_version):
  entered, checkpoint, cancelled, finish = (threading.Event() for _ in range(4))

  class WaitingModel(EditModel):
    def __call__(self, prompt, *, reference_images, on_preview, **kwargs):
      entered.set()
      assert checkpoint.wait(5)
      try:
        on_preview(1, 2, reference_images[0][0])
      except InterruptedError:
        cancelled.set()
        assert finish.wait(5)
        raise
      return [reference_images[0][0]]

  app = create_app(WaitingModel())

  async def exercise():
    post = httpx.Request(
      "POST",
      "http://localhost/api/edit",
      headers={"X-Editor-Request": "1"},
      files=upload(),
      data={"prompt": "edit"},
    )
    incoming = asyncio.Queue()
    await incoming.put({"type": "http.request", "body": post.read()})
    scope = {
      "type": "http",
      "asgi": {"spec_version": spec_version},
      "http_version": "1.1",
      "scheme": "http",
      "method": "POST",
      "path": "/api/edit",
      "query_string": b"",
      "headers": [(k.lower(), v) for k, v in post.headers.raw],
    }

    async def send(message):
      pass

    async with httpx.AsyncClient(
      transport=httpx.ASGITransport(app=app),
      base_url="http://localhost",
      headers={"X-Editor-Request": "1"},
    ) as client:
      response = asyncio.create_task(app(scope, incoming.get, send))
      try:
        assert await asyncio.to_thread(entered.wait, 2)
        await incoming.put({"type": "http.disconnect"})
        await asyncio.wait_for(response, 1)
        checkpoint.set()
        assert await asyncio.to_thread(cancelled.wait, 1)
        health = (await client.get("/api/health")).json()
        assert health["busy"] and not health["ready"]
        assert (await client.post("/api/edit", files=upload())).status_code == 409
      finally:
        checkpoint.set()
        finish.set()

      async def ready():
        while not (await client.get("/api/health")).json()["ready"]:
          await asyncio.sleep(0.001)

      await asyncio.wait_for(ready(), 1)

  asyncio.run(exercise())


def test_bad_uploads_do_not_occupy_gpu_slot():
  with TestClient(
    create_app(EditModel()),
    base_url="http://localhost",
    headers={"X-Editor-Request": "1"},
  ) as client:
    for files in ({"image": ("bad.png", b"not an image")}, upload((100, 64))):
      assert (
        client.post("/api/edit", files=files, data={"prompt": "edit"}).status_code
        == 400
      )
    assert (
      client.post(
        "/api/edit", files=upload(), data={"prompt": "make it blue", "seed": "42"}
      ).status_code
      == 200
    )
