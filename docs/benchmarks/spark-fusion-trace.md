# Spark FP8 vertical fusion: real edit trace

The Spark LAN editor uses six FP8 fusion regions on its stable PyTorch 2.12.0+cu130 runtime. On the two measured edits this cut end-to-end latency by **9.4–10.1%** without changing any preview, raw decode or final RGB. A one-step balcony trace recorded **4,984 → 4,163** actual CUDA kernels. Other precision modes and the CLI defaults are unchanged.

| Stable runtime, 12 steps | Baseline samples (s) | Fused samples (s) | Median latency reduction |
|---|---|---|---:|
| Balcony, 1024×1280 | 18.263, 18.203 | 16.511, 16.521 | 9.4% |
| Jacket holdout, 512×512 | 3.546, 3.543 | 3.186, 3.186 | 10.1% |

Each row is one warmed ABBA set on the same fixture, precision and runtime, including preview/final encoding. After restart, the live HTTP endpoint returned four JPEG previews and the final PNG byte-for-byte identical to the encoded baseline on **both** fixtures. These two edits are not a general latency guarantee.

The selected version keeps weighted RMSNorm native. It combines the two Q/K copies before native normalization and rotary, and fuses the residual gate multiply/add after native normalization. This removes another 34 + 68 launches relative to the four-region experiment below. Stable lacks nightly Inductor’s strict sigmoid option, so its VAE uses an SM121 Triton kernel checked against eager across all 65,536 BF16 input bit patterns. Nightly with all six revised regions also matched all RGB stages (balcony 18.266 → 16.437 s; jacket 3.502 → 3.155 s).

To reproduce on the serving stack use `.venv/bin/python`, `IDEOGRAM_FP8_BACKEND=quack` and add `--fusion residual --fusion qk` to the benchmark command below. The editor accepts the same six region names via repeatable `--fp8-fusion` flags. Final stable traces and timing logs are under `~/agent_space/ideogram46-gb10-fp8-trace/six-fusions-stable/`.

## What helped after the six fusions?

Each row compares **one replacement** against the same six-region configuration. Timings are median seconds for fixed 12-step edits (two samples per arm, ABBA, no profiler). All preview, raw and final RGB hashes matched. Kernel counts are from separate warmed one-step traces, not from the timed runs.

| Replacement | CUDA kernels | Balcony, six → replacement | Jacket, six → replacement |
|---|---:|---:|---:|
| Stable RMSNorm inside modulation + FP8 pack (prototype) | 4163 → 4095 | 16.632 → 16.360 s | 3.226 → 3.261 s |
| Stable RMSNorm inside gated residual (`b7137ed`) | 4163 → 4095 | 16.657 → 16.137 s | 3.185 → 3.123 s |
| Write the second VAE swish directly in the next convolution's layout (prototype) | 4163 → 4049 | 16.583 → 16.978 s | 3.179 → 3.215 s |

Only the gated residual won on both fixtures. The one-step trace shows 68 pairs of native RMSNorm and compiled multiply/add replaced by 68 `_aten_gated_residual` launches. A separate prototype ABBA also won (2.4% and 1.2% lower latency). The VAE layout change eliminated 114 transforms but **increased** full-edit time. Neither that version nor the full RMSNorm/FP8 pack is selected.

To reproduce the incremental comparison on the pinned stable SM121 runtime with cached weights and `IDEOGRAM_FP8_BACKEND=quack`:

```bash
export HF_HUB_OFFLINE=1 IDEOGRAM_FP8_BACKEND=quack
arms=(--baseline-fusion residual --fusion residual-aten)
for region in qk text vae swiglu-pack norm-pack; do
  arms+=(--baseline-fusion "$region" --fusion "$region")
done
gpu-run --no-wait 0 -- .venv/bin/python examples/bench_spark_fusions.py "${arms[@]}" \
  --case balcony --probe --trace --output /tmp/residual-probe
# For timings, drop --probe and --trace and choose a new output directory for each case.
```

## Earlier four-region experiment

The text dequant, VAE swish, SwiGLU pack and norm pack bundle was the first to pass exact-image checks on nightly. The residual and Q/K implementations tested in this first round replaced RMSNorm and were rejected; they are not the revised implementations selected above.

## Nightly/Flex: one-step balcony trace

| Region | Candidate calls | Baseline kernels | Candidate kernels | Launches removed |
|---|---:|---:|---:|---:|
| Text FP8 weight/scale casts → BF16 multiply | 252 | 756 | 252 | 504 |
| VAE sigmoid → multiply | 79 | 158 | 79 | 79 |
| Denoiser compiled SwiGLU → FP8 pack for `w2` | 34 | 68 | 34 | 34 |
| Denoiser native RMSNorm → modulation → FP8 pack for QKV and `w1`/`w3` | 68 | 238 | 136 | 102 |
| Kernels outside these regions | — | 3,761 | 3,761 | 0 |
| **Whole trace** | — | **4,981** | **4,262** | **719** |

Candidate counts use actual CUDA kernels joined by correlation ID to host launches inside `fusion/*` annotations. The baseline has no such annotations; the exact kernel-name deltas and production call sites reconcile the baseline counts. Norm pack keeps the native reduction (68 RMSNorm launches at these sites), folds 68 multiplies into packing, and replaces 102 ordinary packs with 68 fused packs by sharing the MLP up-input between `w1` and `w3`. The SwiGLU pack has the same `_pack_rows` kernel name as ordinary packing; the marked call distinguishes it. All 170 Flex denoiser GEMM launches remained, as did 56 GPU copies and 116 GPU memsets (not counted as kernels).

Summed kernel duration was **2,487 → 2,185 ms**. Inside the first-to-last GPU activity span (kernels, copies and memsets), idle gaps totaled **18.4 → 14.4 ms**. The trace difference was predominantly kernel activity, not less time between activities. These profiler durations are not a production latency measurement or an estimate for twelve steps.

## Nightly/Flex: unprofiled 12-step edits

| Case | Baseline samples (s) | Bundle samples (s) | Median A/B speedup |
|---|---:|---:|---:|
| Balcony, 1024×1280 | 18.009, 18.211 | 16.815, 16.821 | 1.077× |
| Jacket holdout, 512×512 | 3.555, 3.511 | 3.185, 3.203 | 1.106× |

Both variants matched RGB hashes at previews 3, 6, 9 and 12, raw decode and final image. Wall time includes the complete edit, GPU synchronization, preview JPEG encoding and final PNG encoding, but not disk saves, model load, or warmup. Each variant was warmed at one and twelve steps after loading, then measured in `ABBA` order (two samples each). This is a small matched sample, not a fleet or deployment claim.

## Serving runtime: one-step sanity check

PyTorch `2.12.0+cu130` (`7661cd9c6b84`), CUDA 13.0 and `IDEOGRAM_FP8_BACKEND=quack` passed the same balcony probe for **text + SwiGLU pack + norm pack**, without VAE fusion. Exact RGB held, and launches fell **4,984 → 4,344** (−640, 12.8%): text −504, SwiGLU −34, norm pack −102. Norm pack retained ATen's one-kernel RMSNorm rather than the nightly's vendored QuACK reduction; both arms used 170 QuACK GEMMs. All 80 ATen sigmoid launches remained. This establishes the route and one-step fidelity for that three-region bundle, not the four-region nightly result on stable.

## Rejected candidates and verifier limits

The **gated residual** and **Q/K norm/rotary** probes differed in preview, raw and final RGB during the one-step candidate warmup, both separately and together. Each baseline trace exists; no candidate trace was exported. These are numerical failures, not verifier rejections or evidence about candidate launch counts. A nightly shadow run on baseline layer-0 operands recovered the candidate normalization outputs and found 186 differing BF16 values for the attention residual, and 16 Q / 25 K values. Replaying the later gate/add and rotary arithmetic on those recovered values matched the corresponding candidate output, isolating the observed differences to normalization on that run.

The [verifier used for these runs](../../examples/bench_spark_fusions.py) gated on per-scope launch counts. Its norm-pack check assumes native RMSNorm launches one kernel, so a different RMSNorm lowering could fail the two-kernel check despite a working fused modulation/pack. The original VAE invocation check was a lower bound. Independently, every device kernel in the measured bundle traces had a unique recognized host launch, all 79 swish calls used the fused kernel, and the expected pack names were present in the candidate scopes.

## Reproduce

Dec 9 GB10 (SM121), checkout `d411948`, PyTorch `2.17.0.dev20261209+cu132` (`bb6a67499572`), CUDA 13.2, official cached FP8 weights and `IDEOGRAM_FP8_BACKEND=flex`. Both arms use the optimized, unmasked single-sample editor path, the same input and prompt and seed `843203`; A retains existing compiled rotary, compiled SwiGLU and FP8 packing. Clocks, power and temperature were not logged. The baseline and candidate were each warmed with an unprofiled one-step edit before the one-step capture; that capture uses one preview and a different schedule from the timed edit.

From the checkout root, using cached weights and an approved exclusive GPU reservation:

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IDEOGRAM_FP8_BACKEND=flex
export BNB_CUDA_VERSION=130 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1
python=.venv-spark-nightly/bin/python
bench=examples/bench_spark_fusions.py
gpu-run --no-wait 0 -- "$python" "$bench" --case balcony \
  --fusion text --fusion vae --fusion swiglu-pack --fusion norm-pack \
  --probe --trace --output /tmp/spark-fusion-probe
# New output directory for each run. Omit --probe and --trace for ABBA timing.
```

Original artifacts are gitignored under `.gitignored/fusion-loop`: `pass-yrgBWQBm` (nightly one-step traces), `pass-yhPP28Ap` (nightly 12-step timings and separate residual/Q/K probes), and `pass-qN4EzFCA` (nightly shadow diagnostic and stable one-step trace; stable checkout `4667970`). Run `analysis/summarize.py` from that directory or by path from the repo root; pass the closed job directory with its sibling `.log` and `.rc`.
