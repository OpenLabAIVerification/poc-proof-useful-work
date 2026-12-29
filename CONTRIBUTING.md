# Contributing

Contributions that make the measurements more correct, more reproducible or easier to check are the most valuable. The most useful one today is a rerun of the L1 and L2 stages on Pearl's CUDA kernels.

## Set up

Install [uv](https://docs.astral.sh/uv/), then run `make check`. It needs no GPU. The [README](README.md#reproduce-the-run) covers the full build on an H100 NVL.

## Before you open a pull request

- `make check` passes. It runs the same steps as CI.
- New behaviour has a test; a bug fix has a test that failed before it.
- Changes to timed code or the verifier: say whether the GPU tests ran, and on what.
- Every number you add says what it ran on, with its unit, sample count and source.
- Large changes and new runs start as an issue, so we can agree on the approach first.

Do not edit the raw records of a finished run. [AGENTS.md](AGENTS.md) lists the other rules.

## Reporting a vulnerability

Not in a public issue. See [SECURITY.md](SECURITY.md).
