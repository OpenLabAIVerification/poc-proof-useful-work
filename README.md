# poc-proof-useful-work

Experiments on Proof of Useful Work, including a standalone measurement of Pearl's
proof-of-useful-work prover and verifier cost on one NVIDIA H100 NVL.

> **Correction (2026-12-29):** in the completed run, the `L1_tensor_hash`, `L1_noise`,
> `L1_commit`, and `L2` stages timed Pearl's **CPU reference implementations** in
> `miner_base` / `pearl_mining` (`use_cuda=False`; `gpu_ms = null` in `samples.jsonl`),
> **not** the `pearl_gemm` CUDA kernels. All L1/L2 numbers, ratios, throughput figures,
> and the decision below are therefore CPU-reference cost, not Pearl CUDA-kernel cost.
> `L0_int8`, `L0_bf16`, and calibration are genuine GPU measurements. A rerun with the
> CUDA kernels is pending.

## Results

Completed run: [`2026-12-15-h100-nvl`](results/2026-12-15-h100-nvl/).

- [`results/WRITEUP.md`](results/WRITEUP.md): long-form report with methodology,
  cost ladder, memory, forced-hit proof timings, and interpretation.
- [`results/2026-12-15-h100-nvl/NOTE.md`](results/2026-12-15-h100-nvl/NOTE.md):
  short results note with pinned commits, commands, hardware, supported shapes,
  and the decision.
- [`results/README.md`](results/README.md): results directory layout and which
  evidence is kept in the repository.

Headline findings from that run:

- The same-run plain-int8 calibration peaked at 1,171.2 TOPS. On the **CPU
  reference path (`miner_base`, not CUDA kernels)**, steady-state L2
  (noise, hashing, noised GEMM, denoising, transcript, target check) took
  538 ms to 285.5 s per GEMM, or 1,463x to 218,076x the same-shape plain-int8
  GEMM and under 0.001% of the measured peak.
- On the CPU reference path, the noise/L2 path supports only `m >= 128`; every
  configured shape with `m <= 64` is recorded as unsupported. All eight
  forced-hit `zk_v3_dense` proofs at `m = 128` were generated from that path and
  accepted by the separate verifier.
- Decision (based on CPU-reference L1/L2 cost; must be revisited after the
  CUDA-kernel rerun): adapting this implementation to the arena needs a
  different design before a same-GPU co-residency experiment is worthwhile.
  These are isolated kernel/proof timings, not serving overhead, arena slack,
  or verified inference.

## Harness

The standalone harness is in [`harness/`](harness/). It pins Pearl, builds an
isolated environment, and exposes the entry point
`.venv/bin/python -m pouw_bench run` (wrapped by
`harness/scripts/run_experiment.sh`). See the results note for the exact commands
used for the completed run.

## Documents

- [`docs/EXPERIMENT.md`](docs/EXPERIMENT.md): specification for the standalone
  experiment (completed; see the results above).
- [`docs/pearl-quantized-noise.tex`](docs/pearl-quantized-noise.tex): open problem
  on the hardness of Pearl's quantized low-rank noise.
