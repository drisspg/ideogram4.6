# GB10 quantization: where precision helps and where time goes

## Projection sensitivity

Starting with the official BF16 checkpoint (`3293483f`), we captured actual
inputs and BF16 outputs for all five attention/MLP projections in all 34
blocks. Calibration used three different procedural edits (recolor, remove an
object, replace lettering). We sampled steps 1, 6 and 12 and up to 32 output
image, 16 reference and 16 text tokens per projection per step. The NVFP4
activation scale came from the whole tensor, not just the sampled rows.

The [170-projection ranking](spark-quant-calibration.csv) orders projections by
the **smallest** reduction in relative mean squared output error from NVFP4 to
MXFP8 across the three edits. Each role, step and Q/K/V component has equal
weight within an edit. This measures local error with the teacher input, not
how much one layer causes the final image to change.

| Local projection method | Median relative RMS error vs BF16 |
| --- | ---: |
| NVFP4 | 8.19% |
| MXFP8 | 2.51% |
| NVFP4, paired signed 16-channel Hadamard on activations and weights | 9.48% |
| Same rotation, BF16 control | 0.24% |
| NVFP4, fit the E4M3 scale once per group of 16 weights | 7.77% |

The largest stable gains came from MLP down (`w2`) in blocks 28, 29 and 31,
MLP up (`w3`) in 28–31, and QKV in 33 (zero-based). The top entry in
the gain ranking, `layers.28.feed_forward.w2`, went from
13.51% NVFP4 to 4.06% MXFP8; the tested rotation instead raised it to 18.99%.
This is evidence against **this specific** rotation, not rotations in general.

### Held-out edits

We froze eight MXFP8 upgrades (5.31% of block weight elements) before testing
on four new edits: aurora recolor, portrait desaturation, dog bow tie, and
poster lettering. Same BF16 checkpoint and encoder, sources, prompts, seeds,
12 steps and preview cadence; two warm runs per quantized variant in rotated
then reversed order. Latency includes previews, snapback and PNG encoding, not
checkpoint conversion or HTTP. RGB errors are measured against BF16 for the
same edit, before and after snapback; they do not measure aesthetics or prompt
adherence. The following means weight **edits** equally.

| Projection recipe | Raw RGB MAE (0–255) | Delivered RGB MAE (0–255) | Warm time vs NVFP4 |
| --- | ---: | ---: | ---: |
| Pure NVFP4 | 7.389 | 6.107 | 1.000× |
| Upgrade eight projections to MXFP8 | 7.396 | 6.107 | 1.025× |
| Fit scales for weights only | 6.632 | 5.375 | 1.003× |

[Original per-round measurements](spark-heldout-rounds.csv) preserve the paired order and hashes. The frozen acceptance rule required at least 10% lower mean raw MAE, three of four raw wins, no case more than 10% worse, non-increasing mean delivered MAE, and at most 5% extra warm time. `examples/bench_quant_edits.py` replays one format at a time: it reproduces inputs and error metrics, not the interleaving of those historical timings.

Neither candidate passed all the predeclared gates. The eight upgrades made
one raw edit 13% worse; weight fitting cut delivered MAE on average but won
only two of four raw edits (three were required). Neither result justifies
silently changing the editor's quality defaults.

On a [second frozen set of five different edits](spark-confirmation-rounds.csv), fitting weights and choosing the lower-error of two scales (`amax/6` or `amax/4`) for each activation group also failed. It won three of five raw comparisons, but increased mean raw error **55%** and delivered error **62%** for a 0.6% latency cost. On changing a night scene to daylight, raw error rose from 19.06 to 41.57 RGB levels. These fits remain research-only; NVFP4 in the editor retains its original scales.

### Same-input runtime by editor profile, before the kernel changes

Warm seconds per complete local edit (base `f7463b9`, no HTTP; four previews
and final PNG included). One BF16 and two quantized measurements per case.
All four profiles used the same source, prompt, seed and sampler. FP8 includes
its official text encoder, so its image delta is not a denoiser-only ablation.

| Selection | Aurora | Portrait | Terrier | Poster | Speed vs BF16 across four edits | Mean delivered MAE (0–255) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 2.64 | 2.45 | 2.45 | 2.45 | 1.00× | 0.00 |
| FP8 | 2.63 | 2.36 | 2.35 | 2.34 | 1.03× | 1.27 |
| MXFP8 | 2.89 | 2.54 | 2.54 | 2.53 | 0.95× | 1.20 |
| NVFP4 | 2.20 | 1.93 | 1.93 | 1.93 | 1.25× | 6.11 |

## Throughput: nominal peaks are not edit latency

On NVIDIA GB10, PyTorch 2.12.0+cu130, three interleaved CUDA graph samples of
six replays on fixed synthetic BF16 inputs, the best prepacked square GEMMs
(4096³ and 8192³) sustained **93.7 BF16, 182.2 row-FP8, 351.1 NVFP4, and
166.5 MXFP8 dense TFLOP/s**. These are measured comparison points, not hard
upper bounds. The 256 MiB device-copy baseline was 220 GB/s counting both
read and write. Neither that number nor nominal 273 GB/s is a measurement
of this GEMM's DRAM traffic. The advertised 1 PFLOP includes sparsity, which
these dense weights do not use.

| Rows per projection | Mode | Prepacked GEMMs, TFLOP/s | Full projections, TFLOP/s | Full vs measured square GEMM |
| ---: | --- | ---: | ---: | ---: |
| 1,302 | NVFP4 | 263 | 161 | 46% |
| 1,302 | MXFP8 | 78 | 73 | 44% |
| 6,422 | NVFP4 | 131 | 96 | 27% |
| 6,422 | MXFP8 | 57 | 55 | 33% |

This table measures the base (`f7463b9`) projection paths, not the adaptive MXFP8 up projection. Rates use `sum(2*M*N*K) / sum(time)` across QKV, attention output, two MLP-up
projections and one MLP-down. Full projection includes quantization and
required rescaling. These are separately measured medians: the real MLP
shares one activation pack, and attention, nonlinearities, decoder and JPEGs
are outside this table. Normal system clock policy, not locked clocks or a
cold-DRAM bandwidth test. Reproduce with `examples/bench_spark_roofline.py
--run --mx-up-ab --trace` on a reserved GB10.

## What the editor uses

**Official FP8:** on SM121, a Triton kernel computes the per-row scale, casts
BF16 inputs to E4M3 and writes the required zero padding in one pass. Weights
and FP8 GEMMs are unchanged. On fixed-seed warm 12-step edits with four
previews and PNG encoding, eager → fused took **4.68 → 3.58 s** at 512×512
and **39.03 → 33.70 s** at 1024×1280. Both sets of four previews and both
final RGB outputs were byte-identical. One matched measurement per route and
size; these are not fleet averages.

**MXFP8:** the editor retains the original GEMM. An experiment padded the two
MLP-up weight matrices to 14,336 output columns and used 1,024-row GEMMs in
the 896–7,168 row band. These are conservative test limits, not measured
crossover points. It used 631 MiB more packed weights and scales. In the
matched standalone benchmark, the full up projection reached 76 vs 45 useful
TFLOP/s at 1,302 rows and 123 vs 49 at 6,422. Warm edit time fell from
5.24 to 4.09 s and from 35.20 to 27.87 s, respectively, on the 512² cube and
1024×1280 jacket (6,425 rows in that edit). Each edit route was timed twice.

However, on the independent five-edit comparison the changed accumulation
order increased mean delivered RGB error against BF16 by **69%**. On the
mascot edit it rose from **0.39 to 4.28** intensity levels. The 23% aggregate
latency reduction did not pass the quality requirement. The adaptive GEMM is
available to `bench_spark_roofline.py --run --mx-up-ab` only; the editor
neither pads nor keeps those extra weights.

To repeat the calibration, run `examples/quant_sensitivity.py --fit-weight`
with the BF16 snapshot cached on a reserved Spark. For image comparisons, use
`examples/bench_quant_edits.py --help`; the [case manifest](edit-cases.json)
pins source hashes, prompts, sizes, and seeds. RGB agreement with BF16 is a
fidelity measure, not a substitute for human preference. A useful next study
would measure how individual perturbations change the denoiser's final
velocity estimate, rather than ranking solely by a projection's local error.

## Official FP8: direct QuACK versus PyTorch on Spark

With the same packed E4M3 tensors, activation-row and weight-row FP32 scales,
PyTorch 2.12/CUDA 13 and CuTeDSL 4.8.1, the measured **8192³** cliff was real:
**52.1 TFLOP/s** in `torch._scaled_mm` versus **201.1** in direct QuACK
[`8bfb692`](https://github.com/Dao-AILab/quack/tree/8bfb6922996e72e2898f575b96d7fb19f46fb8d9).
At **4096³** PyTorch did not have that cliff (181.2 vs 178.0). On the actual
MLP-up dimensions (K=4608, N=12288), at 6425 logical rows PyTorch reached
57.7 vs QuACK's 190.8; at 1302 rows PyTorch won. See the [matched medians](spark-row-fp8.csv).
These are fixed-pointer prepacked GEMMs on default clocks, not cold-DRAM or
whole-editor TFLOP/s. Three alternating samples, six graph replays per sample.
A sampled FP64 oracle, zero-padded rows and the complete BF16 output were
checked; the four comparisons produced identical BF16 results.

Both squares dispatch the same 128³ tile in PyTorch's SM12 rowwise CUTLASS
path. At fixed M=N=4096, doubling K alone reduced PyTorch to 75 TFLOP/s;
at fixed K=4096, doubling **both** M and N reduced it to 55. Padding either
or both input leading dimensions by 128 did not fix 8192³ (53–54 TFLOP/s).
This establishes a shape-dependent backend bottleneck, not which cache or
instruction stalls. Both traced backends used real FP8 MMA. QuACK's epilogue
applies the real row and column scales in FP32 before writing BF16.

| Warm 12-step edit | PyTorch → selective QuACK | First preview | Final/preview RGB |
| --- | ---: | ---: | --- |
| 1024×1280 jacket, recolor red | 35.41 → 18.22 s | 9.14 → 4.83 s | identical |
| 950×1100 jacket, recolor forest green | 20.62 → 13.40 s | 5.41 → 3.61 s | identical |

One matched pair per case, opposite execution order, one resident official
FP8 model, seed 2026. Timed through four preview JPEGs and final PNG, without
HTTP. All four previews, raw decoded image and final snapback RGB matched.
Using QuACK for just the two MLP-up projections took 26.54 s on the first
edit; using it for all five main projections per block achieved 18.22 s.
Kept the PyTorch path for small shapes instead of enabling QuACK everywhere.
Reproduce the GEMM comparison with `examples/bench_spark_roofline.py --run
--quack-row-ab --trace` on a reserved GB10 with the project `quack` extra.

### Nightly FlexGEMM versus standalone QuACK

On [the pinned CUDA 13.2 nightly](../spark-nightly.md), the large official
FP8 path uses `torch.compile` and FlexGEMM's QuACK backend. Its epilogue applies
the two real FP32 scales to the accumulator before converting to BF16. A
precision witness on GB10 returned **109**, not the **112** produced by first
rounding an unscaled matrix product to FP8.

On the same resident model and input, the 12-step 1024×1280 jacket edit took
**17.88 s direct vs 18.06 s Flex** (one warm pair; first preview 4.75 vs
4.79 s). All four previews, the pre-snapback RGB and the final RGB matched
exactly between these two nightly routes. The 1-step warmup executed 170 Flex
calls. The ~2× improvement above is over the original PyTorch path, **not**
another doubling over standalone QuACK. Fixed-pointer graph medians for the
compiled dynamic-shape path at 6432×12288×4608 (M×N×K) were 4.021 vs
4.035 ms direct. Reproduce the shape sweep with `--run --flex-row-ab` on
a reserved Spark. Neither the kernel times nor equivalence on the same nightly
establish image equivalence between different PyTorch versions.
