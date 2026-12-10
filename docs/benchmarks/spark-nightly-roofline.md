# GB10 nightly: one-step edit trace and roofline

**The denoiser dominates both captures, but faster NVFP4 GEMMs do not translate directly into faster projections.** The five denoiser GEMM families drop from **635.3 to 364.9 ms** of kernel activity; NVFP4 then spends **163.1 ms** rescaling output, **56.1 ms** packing activations, and **51.7 ms** reducing their tensor maxima. Denoiser BF16 attention is nearly unchanged at **318.8 / 314.7 ms** (FP8 / NVFP4). The largest difference outside the denoiser is the **217.3 ms** text phase delta; the two served modes use different text weights, not just different denoiser GEMMs.

## Reproduce offline

Run from the checkout root. The parser uses only Python's standard library; it does not import PyTorch or contact the GPU or editor service. The original artifacts are local and gitignored.

```sh
for mode in fp8 nvfp4; do
  python examples/analyze_spark_trace.py \
    ".gitignored/flex-prod/profile-${mode}/one-step.json.gz" \
    ".gitignored/flex-prod/profile-${mode}.log" --top 10 || break
done
for mode in fp8 nvfp4; do
  gzip -cd ".gitignored/flex-prod/profile-${mode}/one-step.json.gz" |
    jq -r '[.traceEvents[] | select(.cat == "kernel" and (.name | test("flex_gemm_epilogue|gemm_block_scaled"))) | .name] | unique[]'
done
jq -R 'fromjson? | select(.stage == "prepacked_gemm" or .stage == "device_copy_read_plus_write" or has("kernels"))' \
  .gitignored/flex-prod/roof.log
jq -R 'fromjson? | select(.m == 6432)' .gitignored/flex-prod/bench.log
```

Capture new traces with `gpu-run --no-wait 0 -- .venv-spark-nightly/bin/python examples/profile_spark_edit.py --precision fp8 --unmasked --optimize --rounds 1 --output /tmp/fp8-profile > /tmp/fp8-profile.log` (choose a new output directory per run, cached weights, `HF_HUB_OFFLINE=1`). Run the analyzer on that trace and log. The logged run used `--unmasked --optimize --rounds 1` for each precision, `IDEOGRAM_FP8_BACKEND=auto`, PyTorch `2.17.0.dev20261209+cu132`, CUDA 13.2, and GB10 (SM 12.1). Both environment rows record HEAD `3860bf5c33322112448032c5ffbbecb89ea1fd7d`; that is not a clean-tree guarantee. Kernel names confirm compiled FlexGEMM for the five FP8 projection families, and native block-scaled CUTLASS for NVFP4. The case is the 1024×1280 balcony image edit with one reference and seed `843203`; the denoiser has 6,432 packed tokens and 34 blocks. Each process warmed one 12-step edit, timed one unprofiled 12-step edit, warmed one one-step edit, then traced one one-step edit with shapes. Edit wall times include preview JPEG and final PNG encoding (not the disk-save time).

## What the trace actually counts

Count only Chrome `ph=X, cat=kernel` for the tables below. Time in `gpu_user_annotation` is an enclosing GPU range, not a dispatch; do not sum it with kernels or other annotations. Profile log fields named `kernel_sum_ms` and `cuda_kernel_events` include all four GPU categories below. In particular `projection_work` supplies the logical FLOP counts, **not** the measured kernel times: the corresponding Kineto range rows can omit driver-launched pack/rescale kernels or report an overlapping GPU annotation.

| GPU category or wall time | FP8 | NVFP4 |
| --- | ---: | ---: |
| Actual kernel activity | 2,548.742 ms / 4,981 | 2,260.488 ms / 5,086 |
| GPU memcpy activity | 25.328 ms / 56 | 31.681 ms / 14 |
| GPU memset activity | 0.111 ms / 116 | 0.269 ms / 253 |
| Excluded GPU annotations | 4,096.916 ms / 487 | 3,711.705 ms / 317 |
| Unfiltered log total | 6,671.097 ms / 5,640 | 6,004.142 ms / 5,670 |
| One step: unprofiled warm call / profiled wall | 2.743 / 2.865 s | 2.472 / 2.575 s |
| 12 steps: one unprofiled timed edit | 18.304 s | 17.193 s |

For each kernel, join its `External id` to a CPU op/annotation (4,770 FP8 / 4,780 NVFP4 kernels). Where absent, match the GPU `ac2g` flow end and CPU flow start through the CUPTI correlation ID of the launch, then use that host launch's CPU range (211 / 306 kernels). This rescues the Triton packing and rescale launches; no kernels were unlinked. Assign each kernel to the innermost named phase on the launch's CPU thread, then at most one projection stage or SDPA op. Thus `_build_inputs` does not double-count VAE encoding, and attention/projections are subsets, not additions to their phase. FLOP counts deduplicate CPU operation IDs; several kernels may implement one op. Kernel sums are **activity**, not stream union, critical path, or application latency.

### Phase and attention ranking

| Exclusive phase | FP8 kernel ms | NVFP4 kernel ms |
| --- | ---: | ---: |
| Denoiser | 1,398.359 | 1,324.888 |
| VAE final decode | 517.288 | 520.251 |
| VAE reference encode | 296.465 | 294.910 |
| Text encode | 290.768 | 73.497 |
| VAE preview decode | 40.636 | 40.430 |
| Build inputs, excluding VAE encode | 0.444 | 0.468 |
| Outside named phases | 4.782 | 6.044 |

| SDPA, ranked by kernel time | Calls | Q heads × query / key lengths, head dim | FP8 ms / TFLOP/s | NVFP4 ms / TFLOP/s |
| --- | ---: | --- | ---: | ---: |
| Denoiser, Flash | 34 | 18 × 6,432 / 6,432, 256 | 318.801 / 81.33 | 314.730 / 82.38 |
| VAE final decode, memory efficient | 1 | 1 × 20,480 / 20,480, 512 | 40.517 / 21.20 | 39.842 / 21.56 |
| VAE encode, memory efficient | 1 | 1 × 20,480 / 20,480, 512 | 38.977 / 22.04 | 39.015 / 22.02 |
| VAE preview decode, memory efficient | 1 | 1 × 1,824 / 1,824, 512 | 0.471 / 14.47 | 0.457 / 14.92 |
| Text, causal GQA Flash (8 KV heads) | 36 | 32 × 32 / 32, 128 | 0.284 / 1.09 | 0.313 / 0.99 |

All SDPA operands are BF16; useful FLOPs count the two matrix products (`2 × B × Hq × valid query/key pairs × (Dq + Dv)`), not softmax, padding, data movement, or any extra tile work. Only text is causal. Neither a matched Flash roof nor a matched memory-efficient BF16 attention roof was measured. About **80.0 / 79.3 ms** is VAE SDPA; most VAE activity is elsewhere. In the final decode alone, cuDNN convolution compute is **134.8 / 134.2 ms** at **92.0 / 92.5 TFLOP/s**, separate from cuDNN's NCHW↔NHWC conversions (**106.9 / 111.0 ms**) and non-cuDNN work such as group norm (~59 ms in each trace). Encode compute is **61.6 / 59.7 ms** at **88.0 / 90.8 TFLOP/s**, and preview compute **13.2 / 12.6 ms** at **83.8 / 87.4 TFLOP/s**. Convolution work is dense logical BF16 direct-convolution FLOPs inferred from the recorded shapes and strides, not a count of executed instructions. There is no measured matched BF16 convolution roof.

Text runs **252 BF16 `aten::mm` calls**, totaling **72.1 / 69.3 ms** (**6.17 / 6.41 useful TFLOP/s**, `2MNK`). The `aten::mul` and GPU *copy kernels* in the text phase total **216.4 / 1.8 ms**; this is consistent with FP8 [`Fp8Linear`](../../src/ideogram4/quantized_loading.py) converting and scaling weights before BF16 GEMM, versus NVFP4 serving from the [BF16 checkpoint](../../src/ideogram4/editor.py) with native quantization limited to the denoiser. The FP8 text trace is not evidence of slow FP8 GEMM or slow text attention. No matched small-M BF16 text GEMM roof was measured.

## Where to try vertical fusion

On the Spark, open `~/agent_space/ideogram46-gb10-fp8-trace/one-step-fp8-fusion-candidates.pftrace` in Perfetto. Filter tracks by **Fusion candidates**. Each slice groups the kernels of a particular producer→consumer chain. The raw CUDA kernels and the Transformer Nuggets Roofline track are unchanged. These are overlays on the original nightly trace, not a capture of newly fused kernels.

| Candidate | Occurrences | Current kernel activity in this one-step edit |
| --- | ---: | ---: |
| Text FP8 weight cast + row-scale cast → BF16 multiply, **excluding** the following BF16 GEMM | 252 per edit | 214.77 ms |
| Denoiser RMSNorm → gate multiply → residual add (after attention and MLP) | 68 per denoiser call | 116.40 ms |
| Denoiser Q/K layout copies → head RMSNorm → rotary | 34 per denoiser call | 103.14 ms |
| Already-fused SwiGLU → separate FP8 input pack for `w2` | 34 per denoiser call | 99.96 ms |
| VAE sigmoid → multiply | 21 encode / 29 preview / 29 final | 50.04 / 7.45 / 96.58 ms |

**Start with the residual chain:** it recurs twice per block and doesn't require changing attention or the GEMM. Offline Inductor codegen on the capture's PyTorch nightly for SM121 emitted one Triton kernel with one output store for RMSNorm, multiply and add. Text dequantization also lowered to one kernel for a 4,096 × 4,096 weight. Keeping `emulate_precision_casts=True` matters: the eager scales and intermediate products round to BF16. Codegen does not establish numerical parity on the GPU or a speedup. Compare GPU outputs and warm full edits before enabling either. For SwiGLU→pack, the existing pack is a separate Triton kernel; wrapping the Python caller in `torch.compile` does not by itself establish fusion across that boundary.

The roughly 290 ms `cudaStreamSynchronize` in `_build_inputs` is **not** a fusion candidate: a 256-byte upload (0.448 µs GPU copy) waited behind the reference encoder. The five input uploads now request nonblocking copies on the current stream. The captured wait predates this change; its duration is not recoverable GPU idle time or a measured wall-time improvement.

## Denoiser projections and measured reference points

The table uses `34 × 2MNK` logical work (M = 6,432) and **GEMM kernels only**, including their in-kernel epilogues, not separate packing/rescale. Rates are work divided by summed kernel duration. NVFP4's denominator for the last column is **355.279 TFLOP/s**, a measured 8,192³ prepacked GEMM using the *same named native CUTLASS kernel*; it is a route-matched, **not shape-matched**, reference, not an efficiency limit.

| Projection | N × K | FP8 ms / TFLOP/s | NVFP4 ms / TFLOP/s | NVFP4 vs same-kernel square reference |
| --- | --- | ---: | ---: | ---: |
| `attention.qkv` | 13,824 × 4,608 | 153.994 / 180.92 | 94.604 / 294.51 | 82.9% |
| `feed_forward.w2` | 4,608 × 12,288 | 148.796 / 166.44 | 75.221 / 329.24 | 92.7% |
| `feed_forward.w3` | 12,288 × 4,608 | 141.803 / 174.65 | 82.636 / 299.69 | 84.4% |
| `feed_forward.w1` | 12,288 × 4,608 | 137.605 / 179.98 | 83.906 / 295.16 | 83.1% |
| `attention.o` | 4,608 × 4,608 | 53.108 / 174.87 | 28.576 / 325.00 | 91.5% |

- `.gitignored/flex-prod/roof.log` measured **347.602 / 355.279 TFLOP/s** for NVFP4 at 4,096³ / 8,192³. The 8,192³ kernel name exactly matches the trace. The same log measured **177.234 / 52.507 TFLOP/s** for ATen row FP8 and **197.735 TFLOP/s** for direct QuACK row FP8 at 8,192³. Neither FP8 row in `roof.log` is the compiled FlexGEMM epilogue route, so there is **no matched FP8 roof percentage** from that log.
- An auxiliary prepacked **FlexGEMM** benchmark (`.gitignored/flex-prod/compare.py`, `bench.log`) provides two exact-shape synthetic references on the same reported nightly and GB10: **181.14 TFLOP/s** for w1/w3 (4.021 ms per GEMM) and **178.75 TFLOP/s** for w2 (4.075 ms). It uses the same row-scale epilogue, performed bitwise checks against direct QuACK, then measured fixed-pointer graph replay. These are shape/backend cross-checks, not deployment throughput: the benchmark used separate environments, synthetic operands and graph timing. There is no such row for qkv or attention.o.
- The roof harness (`.gitignored/nightly-model-profile/roofs.py`, [`bench_spark_roofline.py`](../../examples/bench_spark_roofline.py)) used warmed fixed-pointer graphs, three samples of six replays, seed zero, and default DVFS; no clock, thermal, or L2 counters were logged. Prepacked timing excludes activation packing and NVFP4's separate FP32 tensor-scale rescale. The copy sanity baseline is **219.674 GB/s** at 256 MiB payload, counting read **plus** write. It is not an upper bound on cache-sensitive SM kernels.

### Packing and rescale

| Separate kernels | FP8 | NVFP4 |
| --- | ---: | ---: |
| Activation pack for the five projection families | 83.258 ms, 170 calls | 56.070 ms, 136 calls |
| Per-tensor `aminmax` for activation scales | — | 51.675 ms, 136 calls |
| Output rescale | — | 163.062 ms, 170 calls |

The NVFP4 MLP shares the up-input pack between w1/w3, so **9.681 ms** of packing and **9.466 ms** of `aminmax` above are outside the projection ranges and charged once. FP8's extra 41 small pack launches outside the five families cost another **0.522 ms** and are not in the table. The largest pack is w2 (**33.675 / 27.122 ms**); qkv and w1/w3 dominate NVFP4 rescale (**47.723 + 42.663 + 42.234 ms**). Adding only the stages in these two tables yields **718.56 / 635.75 ms**, not the entire denoiser and not a wall-time saving.

Minimal algorithmic byte rates are **242 GB/s** for FP8 pack (BF16 input + FP8 output + FP32 row scales) and **261 GB/s** for NVFP4 pack (BF16 input + packed FP4 output + padded 1-byte block scales; scalar reads omitted). NVFP4 `aminmax` alone reads at least one BF16 input (**221 GB/s** in that byte model), and in-place rescale reads and writes BF16 output once (**255 GB/s**, with two FP32 scales treated as negligible). These are bytes implied by the operation divided by kernel duration, not measured DRAM traffic. Values above the 219.674 GB/s copy sanity reference do not imply a hardware-bandwidth violation or establish a bandwidth bottleneck.

## Follow-up: eliminate the separate rescale

Fusing NVFP4 tensor scaling into FlexGEMM's output store saved **0.50 s at 512²** (3.17 → 2.67 s) and **2.23 s at 1024×1280** (17.22 → 14.99 s). These are warm local 12-step cube and jacket edits on the same resident model: two measured pairs in opposite orders per case, including four previews and final PNG encoding. All four preview images, raw output and final image matched native RGB exactly in every run. One-step warmups also compared each of the 170 projection outputs directly.

A naive fused epilogue is not equivalent. Multiplying the global scales together first can underflow; an ordinary intermediate BF16 cast in the Flex expression did not preserve that rounding in generated code. The exact version explicitly rounds the accumulator to BF16 and widens it, then applies both FP32 scales in order before its final BF16 store. It passed the tiny-scale witness and was 1.26–1.71× faster than the prepacked native GEMM plus postscale across eight tested shapes. Weight and activation quantization did not change.

Sharing the FP8 MLP input pack removed 408 pack calls per 12-step jacket edit but changed wall time only **18.29 → 18.17 s** (0.66%, four timed runs). RGB was identical. We did not adopt the extra dispatch path on that evidence.

The separate one-step profile emits one preview versus four in the timed 12-step run, uses a different denoising schedule, and was instrumented. Do not multiply one-step totals by twelve, scale the measured 12-step result by a kernel ratio, or infer request latency or image-quality parity from these two captures.
