# Pearl PoUW cost experiment: H100 NVL results note

Run ID: `2026-12-15-h100-nvl`. Governing spec: `docs/EXPERIMENT.md`.

This note reports isolated GEMM, commitment, noise, and forced-hit proof costs
for the pinned Pearl implementation. It does **not** report serving overhead,
arena slack, interference, or verified inference; see the non-claims at the end.

> **Correction (2026-12-29): L1/L2/commitment timings are CPU reference cost, not
> Pearl CUDA-kernel cost.**
>
> In this run, `L1_tensor_hash`, `L1_noise`, `L1_commit`, and `L2` called Pearl's CPU
> reference implementations in `miner_base` / `pearl_mining`:
> `miner_base.matrix_merkle_tree.MatrixMerkleTree.tensor_hash` ("CPU version"),
> `miner_base.noise_generation.NoiseGenerator.generate_noise_metrices`,
> `miner_base.commitment_hash.CommitmentHasher` (backed by `pearl_mining.MerkleTree`),
> and `miner_base.noisy_gemm.NoisyGemm` (CPU `torch.matmul` plus Python tile loops).
> They did **not** call the `pearl_gemm` CUDA kernels (`pearl_gemm.tensor_hash`,
> `pearl_gemm.noise_gen`, `pearl_gemm.noisy_gemm`,
> `pearl_gemm.commitment_hash_from_merkle_roots`). The harness routes those stages to
> the CPU reference implementations and times them on the host (`use_cuda=False`), and
> every `L1_*` and `L2` record in `samples.jsonl` has `gpu_ms = null`; among timed
> stages, only `L0_int8`, `L0_bf16`, and calibration ran on the GPU.
>
> Therefore every L1/L2/commitment number below, the L2/L0 ratios, effective throughput,
> percent of measured peak, setup costs, memory snapshots, per-token extrapolation,
> amortized table, and the decision derived from L2 cost describe Pearl's **CPU
> reference path in `miner_base`**, not Pearl's CUDA-kernel PoUW cost, and must not be
> cited as Pearl CUDA cost. `L0_int8`, `L0_bf16`, and calibration are genuine GPU
> measurements and are unaffected. The L3 proofs were real and accepted by the verifier,
> but were generated from the CPU-reference L2 path. A rerun with the `pearl_gemm` CUDA
> kernels is required before making claims about Pearl's GPU PoUW cost.

> **Second correction (2026-12-29):** the timed `L2` call excludes noise generation,
> commitments and tensor hashing, which the harness computes before the timer starts. The
> 1,463x ratio rests on an outlying `v_proj` baseline; the next smallest is 4,335x. The host
> CPU was not recorded. Details in [`WRITEUP.md`](../WRITEUP.md).

## Provenance and commands

- Pearl commit: `42dcf7777af880e4de14fe8334b35a76080aa64c`.
- Proof mode: `zk_v3_dense` with `CERT_VERSION_ZK_V3`.
- Entry point: `.venv/bin/python -m pouw_bench run` (wrapped by
  `harness/scripts/run_experiment.sh`).
- Harness commit at run start: `4ab5cfd6feef341c18e00088da1da2db2a009dd3`.
- Run started `2026-12-16T13:00:26Z`; completed `2026-12-18T14:23:04Z`.
  The run was resumed several times with `--resume` after Slurm/SSH session
  terminations (`srun keylen decode error`); every completed record was
  preserved and skipped on resume. No harness or Pearl error caused the
  interruptions.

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

`validate` returned `VALID` (exit 0). The report wrote `summary.csv` and
`summary.md`. `samples.jsonl` contains 7,243 complete records and ends on a
newline; there are 0 `error` records and 80 `unsupported` records (8 ops ×
m = 1, 8, 16, 32, 64 × stages `L1_noise` and `L2`).

## Hardware and software

- GPU: NVIDIA H100 NVL, 95,830 MiB, UUID
  `GPU-613f00fe-8e93-7748-c493-f7d77442ec7f`, driver `595.91.07`,
  max SM clock 1,785 MHz, power limit 400 W.
- No competing GPU compute processes at preflight; timing ran alone.
- CUDA 13.0 (toolkit 13.0), Torch 2.11.0+cu130, Python 3.12.12,
  Rust rustc 1.100.1 (20ddd0171 2026-11-25).
- Workload: Qwen2.5-32B-Instruct dimensions, 64 layers, decode m = 1…1024,
  prefill up to 1024 tokens, `lm_head_per_token = 1`.
- Measured plain-int8 calibration peak from this same run: **1,171.200 TOPS**
  (12,288³ GEMM). This measured denominator is used instead of a vendor peak.

## Cost ladder

**All `L1_tensor_hash`, `L1_noise`, and `L2` figures in this table are CPU-reference
(`miner_base`) timings, not `pearl_gemm` CUDA-kernel timings.**

Medians of 20 timed samples after 5 warmups, in milliseconds. `L0_int8` is the
plain-int8 GEMM baseline, `L1_tensor_hash` adds the tensor-hash commitment
work, `L1_noise` is noise generation, and `L2` is the noised GEMM job given its
noise factors and commitment. `L2/L0` is the ratio of medians.

| op | m | L0_int8 | L1_tensor_hash | L1_noise | L2 | L2/L0 |
|---|---:|---:|---:|---:|---:|---:|
| q_proj | 128 | 0.127 | 54.040 | 159.533 | 2,072.271 | 16,270× |
| q_proj | 1024 | 0.171 | 76.866 | 162.503 | 9,365.167 | 54,845× |
| k_proj | 128 | 0.124 | 10.595 | 142.473 | 538.403 | 4,335× |
| k_proj | 1024 | 0.117 | 11.347 | 103.910 | 2,028.300 | 17,300× |
| v_proj | 128 | 0.369 | 11.277 | 142.831 | 540.148 | 1,463× |
| v_proj | 1024 | 0.116 | 10.923 | 104.193 | 2,020.806 | 17,356× |
| o_proj | 128 | 0.131 | 44.746 | 113.979 | 2,058.682 | 15,744× |
| o_proj | 1024 | 0.161 | 48.716 | 116.579 | 9,105.189 | 56,437× |
| gate_proj | 128 | 0.136 | 375.909 | 187.148 | 11,827.492 | 87,041× |
| gate_proj | 1024 | 0.360 | 595.795 | 189.352 | 50,603.729 | 140,700× |
| up_proj | 128 | 0.132 | 383.835 | 191.516 | 12,191.480 | 92,238× |
| up_proj | 1024 | 0.367 | 649.471 | 186.634 | 50,324.383 | 137,190× |
| down_proj | 128 | 0.385 | 464.982 | 544.887 | 11,791.091 | 30,650× |
| down_proj | 1024 | 0.418 | 423.526 | 546.988 | 49,947.562 | 119,497× |
| lm_head | 128 | 0.361 | 2,027.384 | 627.740 | 78,716.546 | 218,076× |
| lm_head | 1024 | 1.644 | 2,197.741 | 661.134 | 285,538.169 | 173,738× |

Across all supported L2 shapes, median cost is **538 ms to 285.5 s** per
GEMM. Effective throughput is **0.0025 to 0.0059 TOPS**, which is under
**0.001 %** of the 1,171.2 TOPS measured plain-int8 peak. The smallest ratio
is 1,463× (v_proj m = 128); the largest is 218,076× (lm_head m = 128). The
tensor-hash and noise stages are themselves 10.6 ms to 2.2 s (tensor hash) and
103 to 661 ms (noise) for the m ≥ 128 shapes, already far above the int8 GEMM.

L2 scales sub-linearly with m: for example lm_head goes from 78.7 s at m = 128
to 285.5 s at m = 1024 (3.6× for 8× the tokens), and gate_proj from 11.8 s to
50.6 s (4.3×). This is consistent with work that does not depend on m, such
as noising B, weighing more at small batches.

## Supported and unsupported shapes

- `L0_int8` and `L0_bf16` ran for every configured shape, m = 1…1024.
- `L1_tensor_hash` also ran for every configured shape.
- `L1_noise` and `L2` ran only for **m ≥ 128**. All 8 ops at m = 1, 8, 16, 32,
  and 64 are recorded as `unsupported` with Pearl's
  `ValueError: A_rows must be greater than or equal to noise_rank, got <m>`
  (`noise_rank = 128`). They are retained in the records, not dropped.
- Consequently the noise/L2 path does **not** cover small decode batches.
  Forced-hit L3 was measured at m = 128, the smallest supported shape; L3
  numbers are not m = 64 numbers.

## Setup versus per-job cost

`L1_commit` (phase `setup`) is kept separate from the per-job ladder and is
not amortized into the L2 medians. **It ran the CPU reference path
(`miner_base.commitment_hash.CommitmentHasher` / `pearl_mining.MerkleTree`), not the
CUDA commitment kernels.** One-time commitment medians:

- k_proj / v_proj: 6.5 to 12.5 ms.
- o_proj: 58 to 86 ms.
- q_proj: 66 to 94 ms.
- gate_proj / up_proj: 436 to 468 ms.
- down_proj: 437 to 568 ms.
- lm_head: 2.39 to 2.78 s.

These are per-shape commitment costs. They would be paid once per committed
tensor set, not once per job, but no reuse schedule is assumed here.

## Memory

Persistent allocation is recorded after `prepare`; transient is peak allocator
use above persistent during the timed stage. **These snapshots were taken while
L1/L2 ran the CPU reference path; CUDA-kernel buffers were not exercised and
should be re-measured before use.**

- Largest persistent allocation: lm_head m = 1024, **2.67 GB allocated /
  2.67 GB reserved** (L0/L2), dominated by the 152,064-wide weight.
- Largest transient during L2: lm_head m = 1024, **656 MB allocated /
  1.44 GB reserved**. For gate_proj/up_proj m = 1024, transient reserved is
  256 MB; for down_proj it is 63 MB.
- Large FFN shapes (gate/up/down) hold roughly 0.46 to 0.56 GB persistent.
- These are allocator figures for isolated stages, not a memory carve-out
  recommendation and not arena slack.

## Forced-hit L3 proof and verification

All 8 ops at m = 128 produced a real `zk_v3_dense` proof and were accepted by
the separate verifier process. No fixture fallback was used; every L3 record
has `CERT_VERSION_ZK_V3`, `proof_mode = zk_v3_dense`, and `accepted = True`.
**These proofs were generated from the CPU-reference (`miner_base`) L2 path;
proof generation/verification fed by the `pearl_gemm` CUDA kernels was not
measured.**

- Proof size: 59,724 bytes for every op.
- Prover median: **27.9 to 71.7 s** per proof.
  - k_proj 27.9 s, v_proj 28.0 s, o_proj 28.3 s, gate_proj 30.5 s,
    up_proj 31.1 s, lm_head 32.5 s, q_proj 36.3 s, down_proj 71.7 s.
- Verifier worker median: **4.3 to 10.6 s** (host-observed 5.7 to 17.3 s),
  verifier RSS 6.3 to 10.1 GB.

L3 uses the easiest target and is reported separately; it is never included
in the L2 medians. At hypothetical hit rates 1e-9, 1e-6, and 1e-4, adding
`hit_rate × (prove + verify)` changes the smallest L2 shape (k_proj m = 128)
from 538.4 ms to 538.4 / 538.4 / 541.6 ms; the effect is negligible at these
rates. The amortized table is an arithmetic extrapolation, not a measured
mixed workload.

## Per-token extrapolation

From measured GEMM timings only, assuming 7 GEMMs per layer × 64 layers plus
one LM-head GEMM per token, dividing the measured batch time by its token
count:

- `L0_int8`: **0.108 ms/token** at m = 1024, 0.155 at m = 512, 0.705 at
  m = 128, and 83.9 ms/token at m = 1 (small batches are dominated by fixed
  overhead).
- `L2`: **11.1 s/token** at m = 1024, 12.5 s at m = 512, 15.3 s at m = 256,
  and 21.1 s/token at m = 128.

These per-token values are extrapolations from isolated GEMMs. They are not a
serving latency model, do not include scheduling or KV-cache work, and do not
show that the GEMM inputs correspond to real model activations.

## Decision

**This decision is based on CPU-reference (`miner_base`) L1/L2 cost, not Pearl CUDA-kernel
cost, and must be revisited after the CUDA-kernel rerun.**

The measured CPU-reference L2 cost is already large before any co-residency interference:
0.54 to 285.5 s per supported GEMM, 11 to 21 s/token by extrapolation, and under
0.001 % of the measured int8 peak. In addition, the noise/L2 path does not
support m < 128, so it does not cover typical small decode batches. Following
the spec's decision rule, **adapting this implementation to the arena needs a
different design before a same-GPU co-residency experiment is worth doing.**
Proof generation itself was not blocked (all eight forced-hit proofs were
generated and verified), so the blocker is the steady-state cost and shape
coverage, not proof availability.

## Explicit non-claims

- The `L1_tensor_hash`, `L1_noise`, `L1_commit`, and `L2` timings are CPU reference
  (`miner_base` / `pearl_mining`) costs, not Pearl CUDA-kernel costs; they do not
  represent `pearl_gemm` kernel performance.
- These are isolated stage/proof timings, not serving overhead.
- No arena interference, memory carve-out, or available arena slack was
  measured; the memory numbers are allocator snapshots.
- No inference output was validated against a model, and these measurements do
  not show verified inference or useful work.
- No end-to-end Qwen2.5-32B execution, KV-cache behavior, batching scheduler,
  or multi-GPU effect is included.
- The L3 numbers use the easiest target at m = 128 only; other targets and
  shapes are not characterized.
