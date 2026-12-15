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
