# Pearl proof-of-useful-work cost on one H100 NVL

**Long-form results writeup**

- Run ID: `2026-12-15-h100-nvl`
- Governing spec: `docs/EXPERIMENT.md`
- Run window: `2026-12-16T13:00:26Z` to `2026-12-18T14:23:04Z`
- Report date: 2026-12-23
- Validation: `pouw_bench validate --run results/2026-12-15-h100-nvl` returned `VALID` (exit 0)

This report measures what Pearl's proof-of-useful-work arithmetic and proof path cost
when they run alone on one NVIDIA H100 NVL host. The L1/L2/commitment stages used
Pearl's CPU reference path rather than the CUDA kernels (see the correction below). It
does **not** measure co-residency with
arena serving, serving overhead, available arena slack, or verified inference. Those
claims require separate experiments and are explicitly out of scope.

> **Correction (2026-12-29): the L1/L2 stages measured Pearl's CPU reference path
> (`miner_base`), not Pearl's CUDA kernels.**
>
> In this run, `L1_tensor_hash`, `L1_noise`, `L1_commit`, and `L2` called Pearl's CPU
> reference implementations from `miner_base` / `pearl_mining`:
> `miner_base.matrix_merkle_tree.MatrixMerkleTree.tensor_hash` ("CPU version"),
> `miner_base.noise_generation.NoiseGenerator.generate_noise_metrices`,
> `miner_base.commitment_hash.CommitmentHasher` (backed by `pearl_mining.MerkleTree`),
> and `miner_base.noisy_gemm.NoisyGemm` (CPU `torch.matmul` plus Python tile loops).
> They did **not** call the CUDA kernels in `pearl_gemm`
> (`pearl_gemm.tensor_hash`, `pearl_gemm.noise_gen`, `pearl_gemm.noisy_gemm`,
> `pearl_gemm.commitment_hash_from_merkle_roots`). The harness routes those stages to
> the CPU reference implementations and times them on the host (`use_cuda=False`), and
> every `L1_*` and `L2` record in `samples.jsonl` has `gpu_ms = null`; among timed stages,
> only `L0_int8`, `L0_bf16`, and calibration ran on the GPU.
>
> Consequently, every `L1_tensor_hash`, `L1_noise`, `L1_commit`, and `L2` number below —
> and everything derived from them (L2/L0 ratios, effective TOPS, percent of measured
> peak, residual decomposition, per-token extrapolation, amortized table, memory
> snapshots, and the decision) — describes the cost of Pearl's **CPU reference path in
> `miner_base`**, not the cost of Pearl's CUDA kernels. These numbers must not be cited
> as Pearl CUDA-kernel or GPU PoUW cost. `L0_int8`, `L0_bf16`, and calibration are
> genuine GPU measurements and are unaffected; the L3 proofs were real and accepted by
> the verifier, but they were generated from the CPU-reference L2 path. The original
> numbers are retained below as the historical record of this run. A rerun with the
> `pearl_gemm` CUDA kernels is required before making claims about Pearl's GPU PoUW cost.

> **Second correction (2026-12-29): what the timed `L2` call contains.**
>
> 1. **`L2` excludes noise generation, commitments and tensor hashing.** The harness computes
>    the commitment in `PearlBackend.new_job` and the noise factors in `PearlBackend.prepare`,
>    both before the timer starts, and Pearl's `NoisyGemm.noisy_gemm` calls neither. `L2`
>    covers applying the noise, the tiled product, hashing the tiles into transcripts, the
>    target check and denoising. A full CPU-reference job therefore costs more than `L2`: add
>    `L1_noise` and the hashing.
> 2. **The time inside `L2` was not broken down.** The product runs there on the CPU, in tiles
>    of 128, and was never timed on its own. The earlier statement that the cost is not in the
>    useful arithmetic compared it with a GPU timing and is withdrawn.
> 3. **The smallest L2/L0 ratio, 1,463x, is a baseline outlier.** `v_proj` and `k_proj` have the
>    same dimensions, but at m = 128 their `L0_int8` medians are 0.369 ms and 0.124 ms. The next
>    smallest ratio is 4,335x (`k_proj`, m = 128).
> 4. **`L0` medians are host wall-clock times** that include two CUDA synchronisations. The GPU
>    event medians in `summary.csv` are lower (0.067 ms against 0.124 ms for `k_proj`, m = 128).
> 5. **The host CPU was not recorded** in `metadata.json` (model, cores, threads), so the
>    CPU-reference timings cannot be compared with another machine.

## 1. Executive summary

- The experiment pinned Pearl at commit `42dcf7777af880e4de14fe8334b35a76080aa64c` and
  measured its plain int8 GEMM, bf16 GEMM baseline, tensor hashing, noise generation,
  full NoisyGEMM job, and forced-hit proof path on Qwen2.5-32B-Instruct linear shapes.
- The same-run plain-int8 calibration peaked at **1,171.2 TOPS** (12,288 cubes). That
  measured peak is the denominator for every utilization percentage below; no vendor
  theoretical peak is used.
- **(CPU reference path in `miner_base`, not CUDA kernels — see correction above.)**
  Steady-state L2 (applying the noise, noised GEMM, denoising, transcript, and target
  check) took **538 ms to 285.5 s** per GEMM across all supported shapes. That is
  **1,463x to 218,076x** the plain-int8 GEMM at the same shape, or **0.0025-0.0059 TOPS**
  effective throughput (**under 0.001%** of the measured peak).
- **(CPU reference path in `miner_base`, not CUDA kernels.)** Noise generation alone cost
  **103-661 ms** and tensor hashing **10.6 ms-2.2 s** per job, both on top of L2. The time
  inside L2 was not broken down.
- The noise/L2 path supports only **m >= 128** (`noise_rank = 128`) on the CPU reference
  path. All eight ops at m = 1, 8, 16, 32, and 64 are recorded as `unsupported` for
  `L1_noise` and `L2`, so this implementation does not cover typical small decode
  batches; CUDA-kernel shape support was not tested.
- Forced-hit L3 worked end to end at m = 128 using the CPU-reference L2 path: all eight
  ops generated a real `zk_v3_dense` (`CERT_VERSION_ZK_V3`) proof of 59,724 bytes, and the
  separate verifier accepted every proof. Prover medians were **27.9-71.7 s**; verifier
  worker medians were **4.3-10.6 s** (host-observed 5.7-17.3 s, RSS 6.3-10.1 GB). No
  fixture fallback was used.
- **Decision (based on CPU-reference L1/L2 cost; must be revisited after the CUDA-kernel
  rerun):** the measured CPU-reference L2 cost is already large before any interference,
  and the supported shapes do not cover small decode batches. Per the spec's decision
  rule, **adapting this implementation to the arena needs a different design before a
  same-GPU co-residency experiment is worth doing.** Proof availability is not the
  blocker; steady state cost and shape coverage are. These are statements about the CPU
  reference path unless confirmed by a CUDA-kernel rerun.

## 2. Provenance and methodology

### 2.1 Pinned inputs and environment

| Item | Value |
|---|---|
| Pearl commit | `42dcf7777af880e4de14fe8334b35a76080aa64c` |
| Harness commit at run start | `4ab5cfd6feef341c18e00088da1da2db2a009dd3` |
| Entry point | `.venv/bin/python -m pouw_bench run` (wrapped by `harness/scripts/run_experiment.sh`) |
| Proof mode | `zk_v3_dense` with `CERT_VERSION_ZK_V3` |
| GPU | NVIDIA H100 NVL, 95,830 MiB, UUID `GPU-613f00fe-8e93-7748-c493-f7d77442ec7f` |
| GPU driver / clocks / power | driver `595.91.07`, max SM clock 1,785 MHz, 400 W limit |
| Software | Python 3.12.12, Torch 2.11.0+cu130, CUDA 13.0 (toolkit 13.0), Rust rustc 1.100.1 |
| Workload | Qwen2.5-32B-Instruct dimensions, 64 layers, decode m = 1...1024, prefill up to 1024 tokens, `lm_head_per_token = 1` |

No competing GPU compute process was present at preflight; timing ran alone. The run was
resumed several times with `--resume` after Slurm/SSH session interruptions (`srun keylen
decode error`). Completed records were preserved and skipped on resume; no harness or
Pearl error caused the interruptions.

Exact commands:

```bash
source harness/scripts/env.sh
harness/scripts/check_env.sh
.venv/bin/python -m pytest harness/tests -v
harness/scripts/run_experiment.sh --out results/2026-12-15-h100-nvl
# after each interruption, the same command with --resume:
harness/scripts/run_experiment.sh --out results/2026-12-15-h100-nvl --resume
.venv/bin/python -m pouw_bench validate --run results/2026-12-15-h100-nvl
.venv/bin/python -m pouw_bench report --run results/2026-12-15-h100-nvl
```

### 2.2 What was measured

The experiment extracted Pearl's NoisyGEMM, noise generation, tensor hashing, commitment,
and proof paths into an isolated harness with a local coordinator and a separate-process
verifier. It used synthetic int8 operands with a fixed key
(`1111...1111`, 32 bytes) and a guaranteed-miss target for steady-state timing. A separate
forced-hit pass used the easiest target at m = 128 to measure proof and verification costs.

**Correction:** in this run, `L1_tensor_hash`, `L1_noise`, `L1_commit`, and `L2` were
routed to Pearl's CPU reference implementations in `miner_base` / `pearl_mining` and
timed on the host (`use_cuda=False`), **not** the `pearl_gemm` CUDA kernels. All
L1/L2/commitment timings below are CPU-reference cost.

The cost ladder:

| Rung | What runs |
|---|---|
| `L0_int8` | Pearl's plain int8 GEMM at the shape (CUDA). Baseline for ratios and throughput. |
| `L0_bf16` | Stock PyTorch bf16 GEMM at the same shape (CUDA). **Context only**, not a utilization baseline. |
| `L1_tensor_hash` | Commitment/tensor-hash work without the noised GEMM. **CPU reference (`miner_base`).** |
| `L1_noise` | Noise-factor generation alone. **CPU reference (`miner_base`).** |
| `L2` | NoisyGEMM job, given its noise factors and commitment: noised operands, product, denoising, transcript, target check. **CPU reference (`miner_base`).** |
| `L1_commit` | One-time commitment setup. **CPU reference (`miner_base` / `pearl_mining`).** |
| `L3_prove` / `L3_verify` | One forced target hit: openings, proof generation, and fresh-process verification, generated from the CPU-reference L2 path. Reported separately and never included in L2. |

For each supported shape and stage, the runner collected 5 warmups and 20 timed samples.
Medians are reported with p10/p90/min/max in `summary.csv` and `summary.md`. One `L1_commit`
sample per shape records one-time commitment setup and is not amortized into the L2
medians. L3 used one repeat per op at m = 128.

### 2.3 Workload shapes

| Op | k | n | Per layer | Notes |
|---|---:|---:|---:|---|
| `q_proj` | 5120 | 5120 | 1 | |
| `k_proj` | 5120 | 1024 | 1 | |
| `v_proj` | 5120 | 1024 | 1 | |
| `o_proj` | 5120 | 5120 | 1 | |
| `gate_proj` | 5120 | 27648 | 1 | |
| `up_proj` | 5120 | 27648 | 1 | |
| `down_proj` | 27648 | 5120 | 1 | |
| `lm_head` | 5120 | 152064 | 0 | One LM-head GEMM per token, not per layer |

m values: 1, 8, 16, 32, 64, 128, 256, 512, 1024. The per-token extrapolation assumes 7
GEMMs per layer across 64 layers plus one LM-head GEMM per token (513 GEMMs per token).
Dimensions come from the Qwen2.5-32B-Instruct config and the arena's decode/prefill ranges;
see `metadata.json` for provenance fields.

### 2.4 Record and validity summary

`samples.jsonl` contains **7,243 records**: 7,163 `ok`, 80 `unsupported`, and **0 `error`**
records. The 80 unsupported records are 8 ops x m in {1, 8, 16, 32, 64} x stages
{`L1_noise`, `L2`}. They are retained rather than dropped. The run ends on a newline and
`validate` returned `VALID`.

## 3. Results

### 3.1 Measured plain-int8 calibration peak

| Shape (m = k = n) | Median ms (p10-p90) | TOPS | % of best |
|---:|---:|---:|---:|
| 4096 | 0.221 (0.204-0.247) | 623.2 | 53.2% |
| 8192 | 1.072 (1.044-1.095) | 1,026.1 | 87.6% |
| 12288 | 3.168 (3.154-3.186) | **1,171.2** | 100.0% |

The 12,288 calibration (1,171.200 TOPS) is the measured peak used throughout this report.
It is a same-run, same-H100, same-software measurement.

### 3.2 Steady-state cost ladder

**All `L1_tensor_hash`, `L1_noise`, and `L2` figures in this section are CPU-reference
(`miner_base`) timings, not `pearl_gemm` CUDA-kernel timings. See the correction above.**

Medians of 20 timed samples after 5 warmups, in milliseconds. `L2/L0` is the ratio of the
L2 median to the plain-int8 GEMM median at the same shape. `L0_bf16` is included for
context only.

| Op | m | L0 int8 | L0 bf16 (ctx) | L1 tensor hash | L1 noise | L2 | L2/L0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| q_proj | 128 | 0.127 | 0.296 | 54.040 | 159.533 | 2,072.271 | 16,270x |
| q_proj | 1024 | 0.171 | 0.282 | 76.866 | 162.503 | 9,365.167 | 54,845x |
| k_proj | 128 | 0.124 | 0.339 | 10.595 | 142.473 | 538.403 | 4,335x |
| k_proj | 1024 | 0.117 | 0.322 | 11.347 | 103.910 | 2,028.300 | 17,300x |
| v_proj | 128 | 0.369 | 0.401 | 11.277 | 142.831 | 540.148 | 1,463x |
| v_proj | 1024 | 0.116 | 0.311 | 10.923 | 104.193 | 2,020.806 | 17,356x |
| o_proj | 128 | 0.131 | 0.330 | 44.746 | 113.979 | 2,058.682 | 15,744x |
| o_proj | 1024 | 0.161 | 0.333 | 48.716 | 116.579 | 9,105.189 | 56,437x |
| gate_proj | 128 | 0.136 | 0.377 | 375.909 | 187.148 | 11,827.492 | 87,041x |
| gate_proj | 1024 | 0.360 | 0.659 | 595.795 | 189.352 | 50,603.729 | 140,700x |
| up_proj | 128 | 0.132 | 0.368 | 383.835 | 191.516 | 12,191.480 | 92,238x |
| up_proj | 1024 | 0.367 | 0.800 | 649.471 | 186.634 | 50,324.383 | 137,190x |
| down_proj | 128 | 0.385 | 0.473 | 464.982 | 544.887 | 11,791.091 | 30,650x |
| down_proj | 1024 | 0.418 | 0.668 | 423.526 | 546.988 | 49,947.562 | 119,497x |
| lm_head | 128 | 0.361 | 0.819 | 2,027.384 | 627.740 | 78,716.546 | 218,076x |
| lm_head | 1024 | 1.644 | 2.606 | 2,197.741 | 661.134 | 285,538.169 | 173,738x |

Key observations from the ladder:

- **Plain int8 GEMM is fast.** At the Qwen shapes `L0_int8` ranges from 0.113 ms to
  1.644 ms and reaches up to 970.2 TOPS (82.8% of measured peak) at `lm_head`, m = 1024.
- **Every L2 shape is orders of magnitude slower than L0.** Effective L2 throughput is
  0.0025-0.0059 TOPS, under 0.001% of the measured peak. The smallest L2/L0 ratio is
  1,463x (`v_proj`, m = 128) and the largest is 218,076x (`lm_head`, m = 128).
- **Noise and hashing are already expensive on their own.** For m >= 128,
  `L1_tensor_hash` is 10.6 ms-2.2 s and `L1_noise` is 103 ms-661 ms. Both are far larger
  than the int8 GEMM they accompany.

### 3.3 L2 across supported batch sizes

**These are CPU-reference (`miner_base`) L2 timings, not CUDA-kernel timings.** Median L2
per GEMM in milliseconds. Only m >= 128 is supported on this CPU reference path.

| Op | m = 128 | m = 256 | m = 512 | m = 1024 | 128 -> 1024 factor |
|---|---:|---:|---:|---:|---:|
| q_proj | 2,072.3 | 3,107.4 | 5,257.6 | 9,365.2 | 4.52x |
| k_proj | 538.4 | 843.2 | 1,079.8 | 2,028.3 | 3.77x |
| v_proj | 540.1 | 653.0 | 1,465.9 | 2,020.8 | 3.74x |
| o_proj | 2,058.7 | 3,079.0 | 5,104.2 | 9,105.2 | 4.42x |
| gate_proj | 11,827.5 | 17,285.1 | 27,997.3 | 50,603.7 | 4.28x |
| up_proj | 12,191.5 | 17,534.5 | 28,393.2 | 50,324.4 | 4.13x |
| down_proj | 11,791.1 | 17,179.6 | 28,028.5 | 49,947.6 | 4.24x |
| lm_head | 78,716.5 | 106,675.1 | 167,888.3 | 285,538.2 | 3.63x |

L2 scales sub-linearly with m: an 8x increase in tokens raises L2 by 3.6x-4.5x. That is
consistent with a large per-job fixed component dominating at small batches and gradually
being amortized as m grows. The full per-shape distribution (p10, p90, min, max,
throughput, memory, amortized values) is in `summary.csv`.

### 3.4 Where time goes (withdrawn)

**Withdrawn on 2026-12-29.** `L1_noise` and `L1_tensor_hash` are not part of the timed `L2`
call, so subtracting them from it is not valid, and the residual below has no meaning. The
text and table are kept as the record of the original report.

**This decomposition compares CPU-reference (`miner_base`) L1/L2 timings, not CUDA
kernels.** The `L1_noise` and `L1_tensor_hash` rungs isolate CPU-reference noise
generation and hashing. Subtracting those medians and the plain `L0_int8` median from L2
leaves a residual that covers the CPU-reference noised GEMM, denoising, transcript
construction, target check, and any work not separately exposed by the API. This subtraction is an approximation, not an instrumented breakdown.

Representative endpoints:

| Shape | L2 median | L1 noise | L1 tensor hash | L0 int8 | Residual | Residual share |
|---|---:|---:|---:|---:|---:|---:|
| k_proj, m=128 | 538.4 ms | 142.5 ms (26.5%) | 10.6 ms (2.0%) | 0.124 ms (<0.1%) | 385.2 ms | **71.5%** |
| lm_head, m=128 | 78,716.5 ms | 627.7 ms (0.8%) | 2,027.4 ms (2.6%) | 0.361 ms (<0.01%) | 76,061.1 ms | **96.6%** |

Across the m = 128 and m = 1024 endpoint shapes, the residual share ranges from 71.4% to
99.0%. The report first drew two conclusions from this table. The first, that the cost is not
in the useful arithmetic, is withdrawn. The second stands on the ladder alone: the separately
measured CPU-reference noise and hashing stages are 2-5 orders of magnitude above the plain
GEMM on the GPU.

### 3.5 Supported and unsupported shapes

- `L0_int8`, `L0_bf16`, and `L1_tensor_hash` ran for every configured shape, m = 1...1024.
- `L1_noise` and `L2` ran only for **m >= 128**. All eight ops at m = 1, 8, 16, 32, and 64
  are recorded as `unsupported` with Pearl's error:
  `ValueError: A_rows must be greater than or equal to noise_rank, got <m>`
  (`noise_rank = 128`).
- Forced-hit L3 was measured only at **m = 128**, the smallest shape the noise path
  supports. The L3 numbers are not m = 64 numbers and do not cover small decode batches.

This is a hard coverage gap for the arena on the CPU reference path: the supported
noise/L2 path starts at m = 128, while typical decode batches are smaller. Whether the
`pearl_gemm` CUDA noise kernels have the same restriction was not tested in this run.

### 3.6 Setup commitment cost

`L1_commit` (phase `setup`) is recorded once per `(op, m)` shape and is kept separate from
the per-job ladder. **It ran the CPU reference path
(`miner_base.commitment_hash.CommitmentHasher` / `pearl_mining.MerkleTree`); these are
not CUDA commitment-kernel costs.** These costs would be paid once per committed tensor
set, not once per job, though no reuse schedule is assumed here.

| Op | Median ms | Range ms |
|---|---:|---:|
| q_proj | 75.4 | 66.4-94.4 |
| k_proj | 10.1 | 6.5-12.5 |
| v_proj | 9.5 | 7.4-12.5 |
| o_proj | 62.9 | 58.2-86.4 |
| gate_proj | 451.6 | 435.8-547.8 |
| up_proj | 460.7 | 451.8-468.3 |
| down_proj | 464.3 | 437.1-568.3 |
| lm_head | 2,405.0 | 2,389.9-2,775.3 |

Setup cost is small compared with the per-job L2 cost for most ops, but it is still
hundreds of milliseconds to seconds for the large weight matrices.

### 3.7 GPU memory

Allocator snapshots are recorded after `prepare` (persistent) and as peak allocator usage
above persistent during the timed stage (transient). **These snapshots were taken while
L1/L2 ran the CPU reference path (`miner_base`); CUDA-kernel buffers (for example noised
operands, scratchpads, and host-signal buffers) were not exercised and should be
re-measured before use.** These are isolated-stage allocator figures, not a memory
carve-out recommendation and not available arena slack.

- **Largest persistent allocation:** `lm_head` m = 1024, **2.67 GB allocated / 2.67 GB
  reserved** in L2 (2.70 GB / 2.71 GB in the L0/L1 stages), dominated by the 152,064-wide
  weight.
- **Largest transient during L2:** `lm_head` m = 1024, **656 MB allocated / 1.44 GB
  reserved**. For `gate_proj` / `up_proj` m = 1024, transient reserved is 256 MB; for
  `down_proj` it is 63 MB.
- Large FFN shapes (`gate_proj`, `up_proj`, `down_proj`) hold roughly **0.46-0.56 GB**
  persistent across m = 128...1024.
- `L0_bf16` (context) has a 311 MB transient allocation at `lm_head` m = 1024.

### 3.8 Forced-hit L3: proof generation and verification

All eight ops at m = 128 ran with the easiest target separately from L2. Every op produced
a genuine `zk_v3_dense` proof (`CERT_VERSION_ZK_V3`), every proof was a fixed
**59,724 bytes**, and every separate-process verifier accepted it. No fixture fallback was
needed. **These proofs were generated from the CPU-reference (`miner_base`) L2 path;
proof generation and verification fed by the `pearl_gemm` CUDA kernels were not
measured.**

| Op | Prover median | Verifier worker | Verifier host-observed | Verifier RSS | Accepted |
|---|---:|---:|---:|---:|---|
| q_proj | 36.3 s | 4.49 s | 6.77 s | 6.29 GB | yes |
| k_proj | 27.9 s | 4.48 s | 5.99 s | 6.29 GB | yes |
| v_proj | 28.0 s | 4.34 s | 5.73 s | 6.29 GB | yes |
| o_proj | 28.3 s | 4.49 s | 6.15 s | 6.29 GB | yes |
| gate_proj | 30.5 s | 5.46 s | 7.92 s | 6.29 GB | yes |
| up_proj | 31.1 s | 5.39 s | 7.91 s | 6.29 GB | yes |
| down_proj | 71.7 s | 4.72 s | 6.33 s | 10.15 GB | yes |
| lm_head | 32.5 s | 10.56 s | 17.27 s | 10.15 GB | yes |

- Prover medians are **27.9-71.7 s** per proof (`down_proj` is the outlier at 71.7 s).
- Verifier worker medians are **4.3-10.6 s**; host-observed times add process-boundary
  overhead and range **5.7-17.3 s**. Verifier RSS is **6.3-10.1 GB**.
- L3 uses the easiest target at m = 128 only and is never included in L2 medians. Other
  targets and other shapes are not characterized.

### 3.9 Amortized cost at hypothetical hit rates

The amortized table in `summary.md` is arithmetic extrapolation. **The L2 medians it uses
are CPU-reference (`miner_base`) timings, not CUDA-kernel timings.**

```
expected_ms = L2_median_ms + hit_rate * (L3_prove_ms + L3_verify_ms)
```

using the separate forced-hit L3 measurements. At configured hit rates of 1e-9, 1e-6, and
1e-4, the proof term is negligible relative to L2:

- `k_proj`, m = 128: 538.403 ms -> 538.436 ms (1e-6) -> 541.640 ms (1e-4).
- `lm_head`, m = 128: 78,716.546 ms -> 78,716.589 ms (1e-6) -> 78,720.853 ms (1e-4).
- Across all supported shapes, the added cost at 1e-4 is at most about 7.7 ms.

These are extrapolations at assumed hit rates, not a measured mixed workload, and they do
not change the conclusion: steady-state L2 dominates even when proof generation is
amortized away.

### 3.10 Per-token extrapolation

From measured GEMM timings only: assume 7 GEMMs per layer x 64 layers plus one LM-head GEMM
per token (513 GEMMs per token), and divide measured batch timing by its token count.
**The L2 column is derived from CPU-reference (`miner_base`) L2 timings, not CUDA-kernel
timings.**

| m | L0 int8 ms/token | L2 ms/token |
|---:|---:|---:|
| 128 | 0.705 | 21,124.8 (~21.1 s) |
| 256 | 0.264 | 15,337.2 (~15.3 s) |
| 512 | 0.155 | 12,493.7 (~12.5 s) |
| 1024 | 0.108 | 11,116.0 (~11.1 s) |

These per-token values are **extrapolations from isolated GEMM timings**, not a serving
latency model. They exclude scheduling, batching, KV-cache work, and model activation
effects, and they do not show that the GEMM inputs correspond to real model inputs.

## 4. Interpretation and decision

**All three findings below rest on CPU-reference (`miner_base`) L1/L2 timings, not
`pearl_gemm` CUDA-kernel timings. They describe the CPU reference path and do not
establish Pearl's CUDA-kernel cost until rerun.**

Three findings drive the decision:

1. **The steady-state cost is already prohibitive before any co-residency question.**
   A single CPU-reference L2 GEMM takes 0.54-285.5 s on the H100 NVL host, versus
   0.11-1.64 ms for the same plain int8 GEMM on the GPU. Effective throughput is under
   0.001% of the measured int8 peak. Even a
   conservative per-token extrapolation gives 11-21 s/token.
2. **Noise generation and hashing add to L2.** On the CPU reference path they cost 103-661 ms
   and 10.6 ms-2.2 s per job. Which part of L2 itself dominates was not measured. The plain
   int8 GEMM on the GPU reaches 0.3% to 82.8% of the measured peak at m >= 128, depending on
   the shape.
3. **Small decode batches are unsupported.** The noise/L2 path requires m >= 128 because
   `noise_rank = 128`. Typical decode batches smaller than 128 cannot run on this path at
   all.

**Decision (based on CPU-reference L1/L2 cost; must be revisited after the CUDA-kernel
rerun):** following `docs/EXPERIMENT.md`, the next step is **not** a same-GPU co-residency
experiment with this implementation. Adapting this implementation to the arena needs a
different design first. Proof generation itself was not blocked - all eight forced-hit
proofs were generated and verified from the CPU-reference path - so the blocker claimed
here is steady-state CPU-reference cost and shape coverage, not proof availability.

## 5. Validity checks and explicit non-claims

Validation confirmed:

- The denoised L2 output matches the declared GEMM result before timing (correctness gate
  in the runner).
- Target and key handling is deterministic for timing runs; the fixed key is recorded in
  metadata and records.
- The verifier runs in a fresh process and rejects bad outputs, tampered openings, failed
  targets, and proofs for wrong public inputs.
- Proof-generation records (`L3_prove`, `L3_verify`, phase `l3`) are separate from the
  steady-state L2 records; `validate` rejects mislabeled proof work.
- All utilization percentages use the same-run measured plain-int8 calibration peak.
- `validate` returned `VALID` for the run (`7,243` records, `0` errors, `80` retained
  unsupported records).

Explicit non-claims:

- The `L1_tensor_hash`, `L1_noise`, `L1_commit`, and `L2` timings are **CPU reference
  (`miner_base` / `pearl_mining`) costs, not Pearl CUDA-kernel costs**; they do not
  represent `pearl_gemm` kernel performance.
- These are isolated stage/proof timings, **not serving overhead**.
- No arena interference, memory carve-out, or available arena slack was measured. Memory
  numbers are allocator snapshots.
- No inference output was validated against a model; these measurements do **not** show
  verified inference or useful work.
- No end-to-end Qwen2.5-32B execution, KV-cache behavior, batching scheduler, or multi-GPU
  effect is included.
- L3 uses the easiest target at m = 128 only; other targets and shapes are not
  characterized.
- The bf16 GEMM is context only and is never used as the utilization denominator.

## 6. Files in this run directory

| File | Purpose |
|---|---|
| `metadata.json` | Immutable run identity: schema version, run ID, UTC start, git/Pearl commits, config/toolchain/lock hashes, GPU/driver/clock/power, software versions, proof mode |
| `samples.jsonl` | One JSON record per attempted stage/repeat: warmups, timed samples, setup commitments, unsupported shapes, errors, and separately labeled L3 proof/verifier records |
| `run.log` | Timestamped stage progress log |
| `summary.csv` | Per-shape/stage timed statistics, throughput, percent of measured int8 peak, L2/L0 ratios, memory, and amortized values at configured hit rates |
| `summary.md` | Generated full tables: cost ladder, calibration, memory, setup vs per-job cost, L3, amortized table, per-token extrapolation |
| `NOTE.md` | Short results note required by the experiment spec |
| `../WRITEUP.md` | This long-form writeup |
