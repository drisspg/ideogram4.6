import base64
import json
from email import policy
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pytest
from PIL import Image

if TYPE_CHECKING:
  from collections.abc import Iterator

  from playwright.sync_api import Page, Route


EDITOR = Path(__file__).resolve().parents[1] / "src" / "ideogram4" / "editor.html"


@pytest.fixture
def editor_page() -> "Iterator[tuple[Page, list[dict[str, bytes]]]]":
  playwright = pytest.importorskip("playwright.sync_api")
  posts: list[dict[str, bytes]] = []

  def route_editor(route: "Route") -> None:
    match urlsplit(route.request.url).path:
      case "/":
        route.fulfill(content_type="text/html", body=EDITOR.read_text())
      case "/api/health":
        route.fulfill(json={"ready": True})
      case "/api/edit":
        body = route.request.post_data_buffer
        assert body is not None
        content_type = route.request.headers["content-type"]
        form = BytesParser(policy=policy.default).parsebytes(
          f"Content-Type: {content_type}\r\n\r\n".encode() + body
        )
        files = {
          part.get_param("name", header="Content-Disposition"): part.get_payload(
            decode=True
          )
          for part in form.iter_parts()
          if part.get_filename()
        }
        posts.append(files)
        # Echo the submitted source as the finished PNG so chaining is verifiable.
        with Image.open(BytesIO(files["image"])) as image:
          png = BytesIO()
          image.save(png, "PNG")
        result = {
          "type": "result",
          "seed": len(posts),
          "image": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode(),
        }
        route.fulfill(
          content_type="application/x-ndjson", body=json.dumps(result) + "\n"
        )
      case _:
        route.abort()

  with playwright.sync_playwright() as driver:
    if not Path(driver.chromium.executable_path).is_file():
      pytest.skip(
        "Install Chromium with `playwright install chromium` to run browser tests."
      )
    browser = driver.chromium.launch(
      channel="chromium", args=["--disable-gpu", "--disable-background-networking"]
    )
    try:
      page = browser.new_page()
      page.set_default_timeout(5_000)
      page.route("**/*", route_editor)
      page.goto("http://editor.invalid/")
      yield page, posts
    finally:
      browser.close()


def upload(page: "Page", slot: str, size: tuple[int, int], fmt: str = "PNG") -> bytes:
  buffer = BytesIO()
  Image.new("RGB", size, "purple").save(buffer, fmt)
  encoded = buffer.getvalue()
  page.locator(f"#{slot}").set_input_files(
    {
      "name": f"test.{fmt.lower()}",
      "mimeType": f"image/{fmt.lower()}",
      "buffer": encoded,
    }
  )
  page.get_by_role("status").filter(
    has_text=f"Image {'1' if slot == 'file' else '2'} loaded."
  ).wait_for()
  return encoded


def generate(page: "Page", version: int) -> None:
  page.get_by_role("button", name="Edit from ").click()
  page.locator("#outputLabel", has_text=f"Version {version}").wait_for()


def submitted_size(payload: dict[str, bytes], field: str) -> tuple[int, int]:
  with Image.open(BytesIO(payload[field])) as image:
    return image.size


def test_resolution_changes_loaded_images_without_rewriting_history(
  editor_page: "tuple[Page, list[dict[str, bytes]]]",
) -> None:
  page, posts = editor_page
  source = upload(page, "file", (1600, 900))
  reference = upload(page, "referenceFile", (1200, 1600), "JPEG")
  page.get_by_label("What should change?").fill("Keep the composition")

  resolution = page.get_by_label("Edit resolution")
  resolution.select_option(label="Small · 0.5 MP")
  assert "1600 × 900 px → 942 × 530 px" in page.locator("#baseLabel").inner_text()
  assert "1200 × 1600 px → 612 × 816 px" in page.locator("#referenceMeta").inner_text()
  generate(page, 1)
  first = posts[0]
  assert submitted_size(first, "image") == (942, 530)
  assert submitted_size(first, "reference") == (612, 816)
  with page.expect_download() as download:
    page.get_by_role("link", name="Download PNG").click()
  version_png = download.value.path().read_bytes()

  resolution.select_option(label="Maximum · 4.2 MP (default)")
  page.get_by_role("button", name="Compare", exact=True).click()
  assert (
    page.locator("#before").evaluate(
      "async img => { await img.decode(); return img.naturalWidth; }"
    )
    == 942
  )
  assert (
    page.locator("#after").evaluate(
      "async img => { await img.decode(); return img.naturalWidth; }"
    )
    == 942
  )
  page.get_by_role("button", name="Close", exact=True).click()
  generate(page, 2)
  assert posts[1] == {"image": version_png, "reference": reference}

  page.get_by_role("button", name="Original Upload").click()
  generate(page, 3)
  assert posts[2] == {"image": source, "reference": reference}
  assert page.get_by_role("button", name="Version 1 From Original").count() == 1
  assert page.get_by_role("button", name="Version 2 From Version 1").count() == 1
  assert page.get_by_role("button", name="Version 3 From Original").count() == 1


@pytest.mark.parametrize(
  ("selection", "expected"),
  [
    pytest.param(None, (4032, 672), id="maximum-default"),
    pytest.param("Medium · 1 MP", (2304, 384), id="medium"),
  ],
)
def test_resolution_keeps_panorama_and_portrait_within_model_grid(
  editor_page: "tuple[Page, list[dict[str, bytes]]]",
  selection: str | None,
  expected: tuple[int, int],
) -> None:
  page, posts = editor_page
  if selection is not None:
    page.get_by_label("Edit resolution").select_option(label=selection)
  upload(page, "file", (5400, 900))
  upload(page, "referenceFile", (900, 5400))
  page.get_by_label("What should change?").fill("Keep the aspect ratio")
  generate(page, 1)
  assert submitted_size(posts[0], "image") == expected
  assert submitted_size(posts[0], "reference") == expected[::-1]
