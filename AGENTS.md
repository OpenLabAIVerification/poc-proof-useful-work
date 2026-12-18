# Agent notes

This repository holds the standalone Pearl proof-of-useful-work cost experiment.
The governing spec is `docs/EXPERIMENT.md`. Read it before changing measurement
code or interpreting results.

## Branches and plans

- `main` holds the experiment documents. Do not commit implementation plans or
  harness work directly to `main`.
- Do implementation work on a separate branch named for the work, for example
  `experiment/pearl-pouw-cost-harness`.
- Planning documents belong under `docs/superpowers/plans/` on the feature
  branch, never on `main`.

## Environment

- There is no root access and no Docker or other container runtime. Do not use
  `sudo`, system package installs, or containers.
- The Pearl harness has its own `.venv` at the repository root. Never use,
  modify, or install into `exp/varena/.venv`; do not change `exp/varena`.
- All downloaded tools, caches, and toolchains live under ignored `.tools/`.
  The pinned Pearl checkout lives under ignored `.pearl/src`.
- Start from `source harness/scripts/env.sh`. `harness/scripts/check_env.sh`
  verifies the active environment, pinned Pearl commit, CUDA toolkit, and Rust.
- The toolchain has no root-only pieces. Keep it that way.

## Running checks

```bash
source harness/scripts/env.sh
harness/scripts/check_env.sh
.venv/bin/python -m pytest harness/tests -v
.venv/bin/python -m pytest harness/tests -v -m gpu
```

The GPU is a single H100 NVL. Do not run timing measurements alongside arena
serving or any other GPU workload.

## Measurement rules

- Keep correctness checks ahead of timing. A shape that fails to compile or run
  is a recorded result, not a reason to drop it silently.
- Keep one-time commitments separate from per-job cost. Steady-state timing
  uses a fixed key and a miss target; forced-hit proof work is reported
  separately.
- Compare only against the same H100, same software build, and a measured
  plain-int8 GEMM peak. Never use a vendor theoretical peak.
- Verifier checks run in a separate process and must reject bad outputs,
  tampered openings, failed targets, and proofs for wrong public inputs.
- Never describe results as serving overhead, arena slack, or verified
  inference. Those require separate experiments.
- Keep raw per-shape records (JSONL/CSV) and the results note. Do not commit
  proof binaries or large raw profiles.

## Current progress

- Work branch: `experiment/pearl-pouw-cost-harness`. `main` remains untouched.
- Completed and committed:
  - Task 1 environment/toolchain bootstrap (`afa677b`).
  - `AGENTS.md` notes (`f2e483e`).
  - Task 2 pinned standalone Pearl build (`cd90401`).
  - Task 3 records, coordinator, config, verifier subprocess boundary (`2b1c3ca`).
  - Task 4 Pearl backend for L0/L1/L2 (`79ca3f6`).
  - Task 5 L3 proof path, standalone verifier worker, labelled fixture verifier
    (`124e3d1`).
  - Task 6 timed runner, resumable JSONL records, and experiment config
    (`1251c6e`).
  - Task 7 report writer, validity checks, and results README (`4ab5cfd`).
- Task 5/6/7 verification: full suite at Task 8 preflight was 81 passed
  (including GPU tests). Proof mode is `zk_v3_dense` using `CERT_VERSION_ZK_V3`;
  generated proofs are separate from the labelled `v2_stark_proof.bin` fixture
  fallback.
- Key implementation constraints:
  - Pearl `IncompleteBlockHeader` is 76 bytes; the backend serializes a valid
    deterministic header and parses it with `IncompleteBlockHeader.from_bytes`.
  - The job commitment pattern must match the opened 16x16 contiguous tile
    (`rows_pattern = 0..15`, `cols_pattern = 0..15`) so the proof-derived
    mining config matches the committed job.
  - The pinned `NoisyGemm` requires `m >= 128`. The steady sweep still records
    `m=64` as unsupported; forced-hit L3 in `harness/configs/experiment.json`
    uses `l3_m_values: [128]` so a generated `zk_v3_dense` proof can be
    measured rather than only the v2 fixture fallback.
  - Calibration/report throughput conversion treats timed values as
    milliseconds (`ms * 1e-3` to seconds).
- Task 8 complete: `harness/scripts/run_experiment.sh`, `pouw_bench.__main__`,
  and CLI tests were added, and the full run is stored under
  `results/2026-12-15-h100-nvl/` with `metadata.json`, `samples.jsonl`,
  `summary.csv`, `summary.md`, `run.log`, and `NOTE.md`. The run completed
  with 7,243 records (0 errors, 80 retained `unsupported` records for
  m = 1…64 at `L1_noise`/`L2`); `validate` returned `VALID`. All eight
  forced-hit L3 proofs were generated (`zk_v3_dense`) and accepted, so no
  fixture fallback was needed. The measured plain-int8 peak was 1,171.2 TOPS;
  supported L2 costs ranged 0.54–285.5 s per GEMM (under 0.001 % of peak),
  and the decision is that a different design is needed before a co-residency
  experiment. See `results/2026-12-15-h100-nvl/NOTE.md` for the full results
  and explicit non-claims.
- Pushing to `origin` is currently blocked: no GitHub write authentication is
  available in this environment (`git push` fails with
  `Could not read from remote repository`). Local commits are on the work
  branch only.
