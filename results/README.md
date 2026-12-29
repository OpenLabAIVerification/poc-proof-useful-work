# Pearl PoUW cost experiment results

The completed standalone H100 NVL run is
[`2026-12-15-h100-nvl/`](2026-12-15-h100-nvl/). See
[`WRITEUP.md`](WRITEUP.md) for the long-form report on that run and
[`2026-12-15-h100-nvl/NOTE.md`](2026-12-15-h100-nvl/NOTE.md) for the short
results note.

> **Correction (2026-12-29):** the `L1_tensor_hash`, `L1_noise`, `L1_commit`, and `L2`
> stages in this run timed Pearl's **CPU reference implementations** in `miner_base` /
> `pearl_mining` (`use_cuda=False`; `gpu_ms = null` in `samples.jsonl`), **not** the
> `pearl_gemm` CUDA kernels. Treat those timings and derived ratios as CPU-reference
> cost, not Pearl CUDA-kernel cost. `L0_int8`, `L0_bf16`, and calibration are genuine
> GPU measurements. A CUDA-kernel rerun is pending.

Each run directory under `results/<run-id>/` keeps the raw evidence and the
human-readable report for one H100 run:

- `metadata.json` — immutable run identity: schema version, run ID, UTC start
  time, git commit, pinned Pearl commit, config/toolchain/lock hashes, GPU and
  driver identity, software versions, and proof mode.
- `samples.jsonl` — one JSON record per attempted stage/repeat, including
  warmups, timed samples, setup commitments, unsupported shapes, errors, and
  separately labelled forced-hit L3 proof and verifier records. An interrupted
  final line is ignored on resume.
- `run.log` — timestamped stage progress log.
- `summary.csv` — per-shape/stage timed statistics, effective throughput,
  percentage of the same-run measured plain-int8 calibration peak, L2/L0
  ratios, memory, and amortized values at configured hypothetical hit rates.
- `summary.md` — the cost ladder, calibration peak, memory, setup versus
  per-job cost, separate forced-hit L3 proof/verifier numbers, amortized table,
  and labelled per-token extrapolation.
- `NOTE.md` — the short results note stating the pinned Pearl commit, exact
  commands/entry point, hardware and software versions, supported and
  unsupported shapes, and the decision paragraph from `docs/EXPERIMENT.md`.

Raw JSONL/CSV records, metadata, summary files, and the results note are kept
in the repository. Proof binaries, large raw profiles, and generated proof
bytes are not committed. The committed evidence is not a serving-overhead,
arena-slack, or verified-inference claim.
