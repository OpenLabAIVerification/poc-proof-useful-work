# AGENTS.md

Instructions for coding agents and new contributors. Read this file, then `docs/EXPERIMENT.md`.

## What this project is

A standalone harness that measures the cost of Pearl's proof-of-useful-work prover and verifier on one H100 NVL, and the records of its runs. It does not measure serving overhead or show verified inference.

## Sources of truth

`samples.jsonl` and `metadata.json` in a run folder win over every summary. `docs/EXPERIMENT.md` defines what a measurement means. If prose and records disagree, correct the prose and date the correction.

## Hard rules

1. **Never edit `samples.jsonl`, `metadata.json` or `run.log` of a finished run.** They are the evidence. Regenerate `summary.csv` and `summary.md` with `pouw_bench report`, never by hand.
2. **Do not change `harness/uv.lock` or `harness/configs/` without a new run.** Each run records their hashes.
3. **Every number says what it ran on** (Pearl's CPU reference code or a CUDA kernel), its unit, sample count and source.
4. **Correctness before timing.** A shape that fails or is unsupported is a recorded result, not one to drop.
5. **Keep proof work out of steady-state timings,** and say which setup a timed call leaves out.
6. **Percentages use the peak measured in the same run,** never a vendor's figure.
7. **Never describe results as serving overhead, spare GPU capacity or verified inference.**
8. **No secrets, hosts or home paths,** and no proof binaries or raw profiles in git.

## Commands

```sh
make check      # everything CI runs, in the same order; needs uv, no GPU
make test       # only the tests that need no GPU and no Pearl build
make docs       # build and link-check the site; needs Node 24 and pnpm

# On an H100 NVL, x86-64 Linux, no root:
harness/scripts/bootstrap.sh && harness/scripts/build_pearl.sh && harness/scripts/check_env.sh
.venv/bin/python -m pytest harness/tests -v
```

CI has no GPU and does not build Pearl, so it does not run the backend, proof or verifier tests. Run the full suite on the GPU machine before changing `pearl_backend.py`, `verify_worker.py` or a timed stage.

## Writing style

Plain, dense, active voice, British spelling. No em or en dashes. Claim only what a record or a test shows.

## Layout

| Path | What |
| --- | --- |
| `harness/src/pouw_bench/runner.py` | Stage loop, timing and records |
| `harness/src/pouw_bench/pearl_backend.py` | Calls into Pearl, and the proof verifier |
| `harness/src/pouw_bench/report.py` | Validation and summaries |
| `harness/patches/` | The patch that frees Pearl from its gateway |
| `results/<run-id>/` | One run's evidence |
| `website/src/lib/run.mjs` | The only source of measured numbers on the site: never type one into a page |
