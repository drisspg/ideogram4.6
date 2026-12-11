import hashlib
import io
import json
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
pytest.importorskip("uvicorn")
pytest.importorskip("python_multipart")
from huggingface_hub import hf_hub_download
from starlette.testclient import TestClient
from typer.testing import CliRunner

from ideogram4 import autoencoder, editor, low_precision, quantized_loading


def test_qwen_startup_preserves_other_import_messages(monkeypatch, capsys):
  module = SimpleNamespace(
    __file__="/lib/transformers/models/qwen3_vl/modeling_qwen3_vl.py"
  )

  def diagnostic(field):
    return (
      f"[ERROR] `{field}` is part of Qwen3VLCausalLMOutputWithPast.__init__'s signature, "
      f"but not documented. Make sure to add it to the docstring of the function in {module.__file__}."
    )

  def import_qwen(name):
    print(diagnostic("loss"), diagnostic("logits"), diagnostic("other"), sep="\n")
    print("[ERROR] unrelated import diagnostic")
    return module

  monkeypatch.setattr(editor, "import_module", import_qwen)
  editor._import_qwen_for_editor()
  assert capsys.readouterr().out.splitlines() == [
    diagnostic("other"),
    "[ERROR] unrelated import diagnostic",
  ]


@pytest.fixture
def cache(tmp_path, monkeypatch):
  """Tiny component manifests in a real offline Hub cache layout."""
  folders = {}
  for kind, checkpoint in editor.CHECKPOINTS.items():
    root = (
      tmp_path
      / ("models--" + checkpoint.repo.replace("/", "--"))
      / "snapshots"
      / checkpoint.revision
    )
    folders[kind] = root
    for component in ("vae", "transformer", "text_encoder", "tokenizer"):
      (root / component).mkdir(parents=True)
    for name in (
      "vae/config.json",
      "vae/diffusion_pytorch_model.safetensors",
      "transformer/config.json",
      "transformer/shard1.safetensors",
      "transformer/shard2.safetensors",
      "tokenizer/tokenizer.json",
      "tokenizer/chat_template.jinja",
      "tokenizer/tokenizer_config.json",
      "text_encoder/model.safetensors",
    ):
      (root / name).touch()
    transformer = json.dumps(
      {"weight_map": {kind: "shard1.safetensors", "bias": "shard2.safetensors"}}
    ).encode()
    encoder = json.dumps({"kind": kind}).encode()
    (root / "transformer/diffusion_pytorch_model.safetensors.index.json").write_bytes(
      transformer
    )
    (root / "text_encoder/config.json").write_bytes(encoder)
    if kind != "bf16":
      (root / "text_encoder/model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model.safetensors"}})
      )
    monkeypatch.setitem(
      editor.CHECKPOINTS,
      kind,
      replace(
        checkpoint,
        transformer_index_sha256=hashlib.sha256(transformer).hexdigest(),
        encoder_config_sha256=hashlib.sha256(encoder).hexdigest(),
      ),
    )

  def offline(repo_id, filename, *, revision, local_files_only):
    assert local_files_only
    return hf_hub_download(
      repo_id, filename, revision=revision, cache_dir=tmp_path, local_files_only=True
    )

  monkeypatch.setattr(editor, "hf_hub_download", offline)
  return folders


@pytest.fixture
def downloads(monkeypatch):
  """Record startup download attempts against a Hub that is never reachable."""
  attempts = []

  def no_network(repo_id, *, revision, allow_patterns):
    attempts.append((repo_id, revision, allow_patterns))
    # The Hub client lets transport errors escape; they are not OSErrors.
    raise httpx.ConnectError("synthetic offline Hub")

  monkeypatch.setattr(editor, "snapshot_download", no_network)
  return attempts


@pytest.fixture
def service(cache, downloads, monkeypatch):
  monkeypatch.setattr(torch.version, "cuda", "synthetic")
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 1))
  monkeypatch.setattr(torch.utils._triton, "has_triton_package", lambda: True)
  monkeypatch.setattr("torch._inductor.list_options", lambda: ["strict_pointwise"])
  live = weakref.WeakSet()
  loaded, rendered, rendered_fusions = [], [], []
  loading, resume = threading.Event(), threading.Event()
  resume.set()

  class Pipeline:
    def __init__(self, config, kind):
      self.config = config
      self.conditional_transformer = SimpleNamespace(compute="native", fusions=set())
      self.text_encoder = SimpleNamespace(language_model=self.conditional_transformer)
      self.autoencoder = self.conditional_transformer
      self.device = torch.device("cuda")
      self.kind = kind

    def __call__(self, prompt, *, reference_images, **kwargs):
      rendered.append((self.kind, self.conditional_transformer.compute))
      rendered_fusions.append(frozenset(self.conditional_transformer.fusions))
      return [reference_images[0][0]]

  def load(*, config, device, dtype):
    assert not live, "loading two full pipelines at once"
    assert device == "cuda" and dtype == torch.bfloat16
    kind = next(
      name for name, folder in cache.items() if folder == Path(config.weights_repo)
    )
    loaded.append(kind)
    loading.set()
    assert resume.wait(5)
    pipe = Pipeline(config, kind)
    live.add(pipe)
    return pipe

  def fp8(model):
    model.compute = "w8a8"
    return 1

  monkeypatch.setattr(editor, "require_native_support", lambda kind: None)
  monkeypatch.setattr(
    editor, "enable_native_blocks", lambda model, kind: setattr(model, "compute", kind)
  )
  monkeypatch.setattr(editor.Ideogram4_6Pipeline, "from_pretrained", load)
  monkeypatch.setattr(editor, "enable_checkpoint_fp8_compute", fp8)

  def configure_region(model, name):
    assert model.compute == "w8a8"
    assert name not in model.fusions
    model.fusions.add(name)
    return 1

  monkeypatch.setattr(
    quantized_loading,
    "enable_compiled_fp8_dequant",
    lambda model: configure_region(model, "text"),
  )
  monkeypatch.setattr(
    autoencoder,
    "enable_compiled_vae_swish",
    lambda model: configure_region(model, "vae"),
  )

  def start(*args):
    apps = []
    monkeypatch.setattr(editor.uvicorn, "run", lambda app, **kwargs: apps.append(app))
    result = CliRunner().invoke(editor.main, list(map(str, args)))
    assert result.exit_code == 0, result.exception or result.output
    return TestClient(
      apps[0], base_url="http://localhost", headers={"X-Editor-Request": "1"}
    )

  return SimpleNamespace(
    start=start,
    loaded=loaded,
    rendered=rendered,
    rendered_fusions=rendered_fusions,
    loading=loading,
    resume=resume,
  )


def edit(client, precision=None):
  image = io.BytesIO()
  Image.new("RGB", (256, 256)).save(image, "PNG")
  data = {"prompt": "make it blue", "seed": "42"}
  if precision is not None:
    data["precision"] = precision
  return client.post(
    "/api/edit", files={"image": ("in.png", image.getvalue())}, data=data
  )


def last_event(response):
  assert response.status_code == 200
  return json.loads(response.text.splitlines()[-1])


def test_startup_distinguishes_model_ready_from_http_initialization(service, caplog):
  caplog.set_level("INFO", logger="ideogram4.editor")
  with service.start() as client:
    assert client.get("/api/health").json()["ready"]
  assert "Model ready: fp8 in " in caplog.text
  assert "Editor initialization:" in caplog.text
  assert "before HTTP bind (model ready)" in caplog.text


def test_switch_official_weights_and_denoiser_compute(service, cache):
  with service.start("--weights", cache["fp8"]) as client:
    health = client.get("/api/health").json()
    assert health["precision"] == health["default_precision"] == "fp8"
    assert set(health["precisions"]) == {"fp8", "bf16", "nvfp4", "mxfp8"}
    for retired in ("nf4", "nf4-a4"):
      assert edit(client, retired).status_code == 400
    assert all(
      value["available"] and value["label"] for value in health["precisions"].values()
    )
    for mode in [None, "fp8", "bf16", "nvfp4", "mxfp8", "mxfp8", None]:
      result = last_event(edit(client, mode))
      assert result["type"] == "result" and result["precision"] == (mode or "fp8")
      assert client.get("/api/health").json()["precision"] == (mode or "fp8")
    assert service.loaded == ["fp8", "bf16", "bf16", "bf16", "fp8"]
    assert service.rendered == [
      ("fp8", "w8a8"),
      ("fp8", "w8a8"),
      ("bf16", "native"),
      ("bf16", "nvfp4"),
      ("bf16", "mxfp8"),
      ("bf16", "mxfp8"),
      ("fp8", "w8a8"),
    ]
    assert not any(service.rendered_fusions)


@pytest.mark.parametrize("stable", [False, True], ids=["strict-inductor", "stable"])
def test_fp8_fusion_flags_only_activate_requested_regions_on_fp8_loads(
  service, monkeypatch, stable
):
  if stable:
    monkeypatch.setattr("torch._inductor.list_options", lambda: [])
    monkeypatch.setattr(torch, "__version__", "2.12.0+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
  with service.start(
    "--precision", "bf16", "--fp8-fusion", "vae", "--fp8-fusion", "text"
  ) as client:
    for mode in ("fp8", "fp8", "mxfp8", "bf16", "fp8"):
      result = last_event(edit(client, mode))
      assert result["type"] == "result" and result["precision"] == mode
    assert service.loaded == ["bf16", "fp8", "bf16", "bf16", "fp8"]
    both = {"vae", "text"}
    assert service.rendered_fusions == [both, both, set(), set(), both]


@pytest.mark.parametrize(
  ("nightly", "warpdrive_available"),
  [(False, True), (True, True), (True, False)],
  ids=["stable", "nightly-warpdrive", "nightly-packed-fallback"],
)
@pytest.mark.parametrize("opt_out", [False, True])
def test_editor_defaults_and_opt_out_on_supported_spark(
  service, monkeypatch, opt_out, nightly, warpdrive_available
):
  monkeypatch.setattr(
    "ideogram4.aten_residual.is_pinned_aten_build", lambda: not nightly
  )
  if nightly:
    monkeypatch.setattr(torch, "__version__", "2.17.0.dev20261209+cu132")
    monkeypatch.setattr(
      torch.version, "git_version", "bb6a67499572a6101c53a0e26cb0f0df45793794"
    )
    monkeypatch.setattr(torch.version, "cuda", "13.2")
  monkeypatch.setattr(
    "ideogram4.warpdrive_qk._package_problem",
    lambda: None if warpdrive_available else "missing WarpDrive dependency",
  )
  configs = []

  def record_config(cls, *, config, **kwargs):
    configs.append(config)
    return load(config=config, **kwargs)

  load = editor.Ideogram4_6Pipeline.from_pretrained
  monkeypatch.setattr(
    editor.Ideogram4_6Pipeline, "from_pretrained", classmethod(record_config)
  )
  monkeypatch.setattr(
    editor,
    "activate_spark_fusions",
    lambda pipe, regions: pipe.conditional_transformer.fusions.update(regions),
  )
  flags = (
    ("--no-fp8-fusion", "--no-unmasked-single-sample", "--no-optimize-denoiser")
    if opt_out
    else ()
  )
  with service.start(*flags) as client:
    assert last_event(edit(client))["precision"] == "fp8"
  assert configs[0].unmasked_single_sample == (not opt_out)
  assert configs[0].optimize_denoiser == (not opt_out)
  assert service.rendered_fusions == [
    set()
    if opt_out
    else {
      "residual" if nightly else "residual-aten",
      "qk-warpdrive" if nightly and warpdrive_available else "qk",
      "text",
      "vae",
      "swiglu-pack",
      "norm-pack",
    }
  ]


@pytest.mark.parametrize(
  ("args", "error"),
  [
    (["--fp8-fusion", "unknown-region"], "unknown-region"),
    (["--fp8-fusion", "vae", "--no-fp8-fusion"], "Cannot combine"),
    (["--precision", "unknown"], "--precision"),
  ],
)
def test_invalid_options_rejected_before_loading(service, args, error):
  result = CliRunner().invoke(editor.main, args)
  assert result.exit_code == 2
  assert error in result.output
  assert not service.loaded


@pytest.mark.parametrize("missing", ["9.0", "Triton"])
def test_fp8_fusion_rejects_unsupported_runtime_before_evicting(
  service, monkeypatch, missing
):
  if missing == "9.0":
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
  else:
    monkeypatch.setattr(torch.utils._triton, "has_triton_package", lambda: False)
  with service.start("--precision", "bf16", "--fp8-fusion", "text") as client:
    assert not client.get("/api/health").json()["precisions"]["fp8"]["available"]
    failure = last_event(edit(client, "fp8"))
    assert failure["type"] == "error" and missing in failure["message"]
    assert last_event(edit(client))["type"] == "result"
    assert service.loaded == ["bf16"]


@pytest.mark.parametrize(
  ("version", "cuda"),
  [
    pytest.param("2.12.1+cu130", "13.0", id="unvalidated-torch-version"),
    pytest.param("2.12.0+cu128", "12.8", id="unvalidated-cuda-version"),
  ],
)
def test_vae_fusion_rejects_unsupported_build_before_evicting(
  service, monkeypatch, version, cuda
):
  monkeypatch.setattr("torch._inductor.list_options", lambda: [])
  monkeypatch.setattr(torch, "__version__", version)
  monkeypatch.setattr(torch.version, "cuda", cuda)
  with service.start("--precision", "bf16", "--fp8-fusion", "vae") as client:
    health = client.get("/api/health").json()
    assert (
      health["precision"] == "bf16" and not health["precisions"]["fp8"]["available"]
    )
    failure = last_event(edit(client, "fp8"))
    assert failure["type"] == "error" and "strict_pointwise" in failure["message"]
    assert last_event(edit(client))["type"] == "result"
    assert service.loaded == ["bf16"]


def test_fp8_fusion_without_eligible_sites_does_not_serve_plain_fp8(
  service, monkeypatch
):
  monkeypatch.setattr(autoencoder, "enable_compiled_vae_swish", lambda model: 0)
  with service.start("--fp8-fusion", "text", "--fp8-fusion", "vae") as client:
    failure = last_event(edit(client, "fp8"))
    assert failure["type"] == "error" and "vae" in failure["message"]
    assert client.get("/api/health").json()["precision"] is None
    assert not service.rendered
    assert last_event(edit(client, "bf16"))["type"] == "result"
    assert service.rendered_fusions == [set()]


def test_native_default_uses_official_bf16_override(service, cache, tmp_path):
  local = tmp_path / "custom-local-copy"
  cache["bf16"] = cache["bf16"].rename(local)
  with service.start("--precision", "nvfp4", "--weights", local) as client:
    health = client.get("/api/health").json()
    assert health["precision"] == "nvfp4"
    assert not health["precisions"]["bf16"]["available"]
    assert not health["precisions"]["mxfp8"]["available"]
    assert last_event(edit(client))["type"] == "result"
    assert service.rendered == [("bf16", "nvfp4")]


def test_native_default_rejects_fp8_checkpoint(service, cache):
  with service.start("--precision", "mxfp8", "--weights", cache["fp8"]) as client:
    assert not client.get("/api/health").json()["precisions"]["mxfp8"]["available"]
    assert last_event(edit(client, "fp8"))["type"] == "result"
    failure = last_event(edit(client))
    assert failure["type"] == "error" and "official checkpoint" in failure["message"]
    assert client.get("/api/health").json()["precision"] == "fp8"
    assert service.loaded == ["fp8"]


@pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
def test_missing_native_prerequisite_preserves_resident(
  service, monkeypatch, precision
):
  def missing_packer(kind):
    raise ValueError(f"{kind} needs a block quantizer")

  monkeypatch.setattr(editor, "require_native_support", missing_packer)
  with service.start("--precision", "bf16") as client:
    assert not client.get("/api/health").json()["precisions"][precision]["available"]
    failure = last_event(edit(client, precision))
    assert failure["type"] == "error" and "block quantizer" in failure["message"]
    assert last_event(edit(client))["type"] == "result"
    assert service.loaded == ["bf16"]


@pytest.mark.parametrize("backend", ["flex", "quack"])
def test_unavailable_fp8_backend_preserves_resident(service, monkeypatch, backend):
  from ideogram4 import checkpoint_fp8

  monkeypatch.setenv("IDEOGRAM_FP8_BACKEND", backend)
  monkeypatch.setattr(checkpoint_fp8, "_has_flex_build", lambda: False)

  def missing_quack(device):
    raise RuntimeError("install the quack extra")

  monkeypatch.setattr(checkpoint_fp8, "quack_backend", missing_quack)
  with service.start("--precision", "bf16") as client:
    assert not client.get("/api/health").json()["precisions"]["fp8"]["available"]
    failure = last_event(edit(client, "fp8"))
    assert failure["type"] == "error" and backend in failure["message"].lower()
    assert last_event(edit(client))["type"] == "result"
    assert service.loaded == ["bf16"]


def test_incomplete_snapshot_and_arbitrary_precision_keep_resident(service, cache):
  with service.start("--precision", "bf16") as client:
    shard = cache["fp8"] / "transformer/shard2.safetensors"
    shard.unlink()
    health = client.get("/api/health").json()
    assert (
      health["precision"] == "bf16" and not health["precisions"]["fp8"]["available"]
    )
    assert edit(client, "other/model").status_code == 400
    failure = last_event(edit(client, "fp8"))
    assert (
      failure["type"] == "error"
      and "hf download" in failure["message"]
      and shard.name in failure["message"]
    )
    assert last_event(edit(client))["type"] == "result"
    assert service.loaded == ["bf16"]
    shard.touch()
    assert last_event(edit(client, "fp8"))["type"] == "result"


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "wrong-precision"])
def test_bad_default_can_start_and_serve_another_profile(service, cache, missing):
  weights = cache["fp8"] / "absent" if missing else cache["bf16"]
  with service.start("--weights", weights) as client:
    health = client.get("/api/health").json()
    assert health["precision"] is None and not health["precisions"]["fp8"]["available"]
    failure = last_event(edit(client))
    assert failure["type"] == "error" and "Ideogram-4.6-dev-fp8" in failure["message"]
    assert last_event(edit(client, "bf16"))["type"] == "result"
    assert service.loaded == ["bf16"]


@pytest.mark.parametrize(
  ("default", "requested", "capability", "minimum"),
  [
    ("bf16", "fp8", (8, 0), "9.0"),
    ("fp8", "nvfp4", (9, 0), "SM100+"),
    ("bf16", "mxfp8", (9, 0), "SM100+"),
  ],
)
def test_unsupported_gpu_does_not_evict_running_model(
  service, monkeypatch, default, requested, capability, minimum
):
  monkeypatch.setattr(
    editor, "require_native_support", low_precision.require_native_support
  )
  monkeypatch.setattr(
    torch.cuda, "get_device_capability", lambda device=None: capability
  )
  with service.start("--precision", default) as client:
    assert not client.get("/api/health").json()["precisions"][requested]["available"]
    failure = last_event(edit(client, requested))
    assert failure["type"] == "error" and minimum in failure["message"]
    assert client.get("/api/health").json()["precision"] == default
    assert service.loaded == [default]


def test_bf16_requires_accessible_cuda_before_evicting(service, monkeypatch):
  with service.start() as client:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    health = client.get("/api/health").json()
    assert (
      health["precision"] == "fp8" and not health["precisions"]["bf16"]["available"]
    )
    failure = last_event(edit(client, "bf16"))
    assert failure["type"] == "error" and "CUDA" in failure["message"]
    assert last_event(edit(client))["type"] == "result"
    assert service.loaded == ["fp8"]


def test_default_out_of_memory_does_not_block_smaller_profile(service, monkeypatch):
  load = editor.Ideogram4_6Pipeline.from_pretrained

  def limited_load(**kwargs):
    if "dev-fp8" not in kwargs["config"].weights_repo:
      raise torch.OutOfMemoryError("synthetic checkpoint OOM")
    return load(**kwargs)

  monkeypatch.setattr(editor.Ideogram4_6Pipeline, "from_pretrained", limited_load)
  with service.start("--precision", "bf16") as client:
    assert client.get("/api/health").json()["precision"] is None
    assert last_event(edit(client, "fp8"))["type"] == "result"


def test_startup_downloads_missing_default_checkpoint(service, cache, monkeypatch):
  shard = cache["fp8"] / "transformer/shard1.safetensors"
  shard.unlink()
  requested = []

  def download(repo_id, *, revision, allow_patterns):
    requested.append((repo_id, revision, allow_patterns))
    shard.touch()

  monkeypatch.setattr(editor, "snapshot_download", download)
  with service.start() as client:
    assert client.get("/api/health").json()["precision"] == "fp8"
  checkpoint = editor.CHECKPOINTS["fp8"]
  assert requested == [
    (
      checkpoint.repo,
      checkpoint.revision,
      ["transformer/*", "text_encoder/*", "vae/*", "tokenizer/*"],
    )
  ]
  assert service.loaded == ["fp8"]


def test_cached_opted_out_or_overridden_startup_skips_download(
  service, cache, downloads, tmp_path
):
  with service.start():
    pass
  (cache["fp8"] / "transformer/shard1.safetensors").unlink()
  with service.start("--no-download"):
    pass
  repo = editor.CHECKPOINTS["fp8"].repo
  with service.start("--weights", repo) as client:
    assert (
      "hf auth login" in client.get("/api/health").json()["precisions"]["fp8"]["reason"]
    )
  with service.start("--weights", tmp_path) as client:
    reason = client.get("/api/health").json()["precisions"]["fp8"]["reason"]
    assert "--weights" in reason and "hf auth login" not in reason
  assert downloads == []


def test_unsupported_startup_profile_does_not_download(
  service, cache, downloads, monkeypatch
):
  (cache["bf16"] / "transformer/shard1.safetensors").unlink()

  def unsupported(kind):
    raise ValueError(f"{kind} requires NVIDIA CUDA SM100+")

  monkeypatch.setattr(editor, "require_native_support", unsupported)
  with service.start("--precision", "nvfp4") as client:
    assert "SM100+" in client.get("/api/health").json()["precisions"]["nvfp4"]["reason"]
  assert downloads == []


def test_failed_download_tells_the_editor_how_to_get_weights(service, cache, downloads):
  (cache["fp8"] / "transformer/shard1.safetensors").unlink()
  repo = editor.CHECKPOINTS["fp8"].repo
  with service.start() as client:
    health = client.get("/api/health").json()
    # BF16 stays usable while the startup profile explains its missing weights.
    assert health["ready"] and health["precisions"]["bf16"]["available"]
    reason = health["precisions"]["fp8"]["reason"]
    assert f"https://huggingface.co/{repo}" in reason and "hf auth login" in reason
    (cache["bf16"] / "transformer/shard1.safetensors").unlink()
    message = client.get("/api/health").json()["message"]
    assert message.startswith("No precision available.") and "hf auth login" in message
  assert [attempt[0] for attempt in downloads] == [repo]


def test_no_local_checkpoints_report_waiting_until_weights_arrive(service, cache):
  for root in cache.values():
    (root / "transformer/shard1.safetensors").unlink()
  with service.start() as client:
    health = client.get("/api/health").json()
    assert (
      not health["ready"] and not health["busy"] and "No precision" in health["message"]
    )
    (cache["bf16"] / "transformer/shard1.safetensors").touch()
    assert client.get("/api/health").json()["ready"]
    assert last_event(edit(client, "bf16"))["type"] == "result"


def test_no_silent_bf16_fallback_when_fp8_conversion_fails(service, monkeypatch):
  with service.start("--precision", "bf16") as client:
    monkeypatch.setattr(editor, "enable_checkpoint_fp8_compute", lambda model: 0)
    failure = last_event(edit(client, "fp8"))
    assert failure["type"] == "error" and "No eligible" in failure["message"]
    assert client.get("/api/health").json()["precision"] is None
    assert not service.rendered
    assert last_event(edit(client))["type"] == "result"
    assert service.rendered == [("bf16", "native")]


def test_failed_native_conversion_does_not_serve_unconverted_blocks(
  service, monkeypatch
):
  def unsupported_layout(model, kind):
    raise ValueError(f"Unsupported {kind} layout")

  monkeypatch.setattr(editor, "enable_native_blocks", unsupported_layout)
  with service.start() as client:
    failure = last_event(edit(client, "nvfp4"))
    assert (
      failure["type"] == "error" and "Unsupported nvfp4 layout" in failure["message"]
    )
    assert client.get("/api/health").json()["precision"] is None
    assert not service.rendered


def test_concurrent_switch_is_rejected_while_load_holds_only_slot(service):
  with (
    service.start("--precision", "bf16") as client,
    ThreadPoolExecutor(max_workers=1) as pool,
  ):
    service.loading.clear()
    service.resume.clear()
    switch = pool.submit(edit, client, "fp8")
    try:
      assert service.loading.wait(3)
      health = client.get("/api/health").json()
      assert health["busy"] and health["precision"] is None
      assert edit(client, "bf16").status_code == 409
    finally:
      service.resume.set()
    assert last_event(switch.result(timeout=3))["type"] == "result"
    assert client.get("/api/health").json()["precision"] == "fp8"
