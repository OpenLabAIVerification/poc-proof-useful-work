# Proof of useful work: what does Pearl cost?

**A standalone harness that measures the prover and verifier cost of Pearl's proof of useful work on one NVIDIA H100 NVL, with every raw sample published.**

[![CI](https://img.shields.io/github/actions/workflow/status/OpenLabAIVerification/poc-proof-useful-work/ci.yml?branch=main&style=for-the-badge&label=CI&logo=githubactions&logoColor=white)](https://github.com/OpenLabAIVerification/poc-proof-useful-work/actions/workflows/ci.yml)
[![Site](https://img.shields.io/github/actions/workflow/status/OpenLabAIVerification/poc-proof-useful-work/pages.yml?branch=main&style=for-the-badge&label=site&logo=astro&logoColor=white)](https://openlabaiverification.github.io/poc-proof-useful-work/)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-D22128?style=for-the-badge&logo=apache&logoColor=white)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](harness/pyproject.toml)
[![Lint: ruff](https://img.shields.io/badge/lint-ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)

**[Site, with charts and a working toy](https://openlabaiverification.github.io/poc-proof-useful-work/)** · **[Results](#results)** · **[Limits](#limits)** · **[Quickstart](#quickstart)** · **[Reproduce](#reproduce-the-run)** · **[Write-up](results/WRITEUP.md)** · **[Specification](docs/EXPERIMENT.md)**

Proof of useful work lets a party show how much compute it spent through matrix products it needed anyway. That makes it a candidate for checking compute limits on AI data centres. [Pearl](https://github.com/pearl-research-labs/pearl) implements it: the prover adds low-rank noise to a matrix product, hashes the output tiles, and proves a winning tile in zero knowledge. This repository takes Pearl's prover and verifier out of their blockchain, runs them on the layer shapes of Qwen2.5-32B-Instruct, and records what each stage costs.

> [!IMPORTANT]
> **The GPU cost of Pearl's protocol is not measured yet.** In the published run the noise, hashing and noised-product stages ran Pearl's CPU reference code, not its CUDA kernels. Only the plain matrix products are GPU timings. A rerun with the CUDA kernels is pending.

## Results

Run [`2026-12-15-h100-nvl`](results/2026-12-15-h100-nvl/): one H100 NVL host, Pearl at commit `42dcf77`, synthetic int8 inputs, 7,243 records.

| Stage | Ran on | Cost | Conditions |
| --- | --- | --- | --- |
| Plain int8 product, peak | GPU | 1,171.2 TOPS | 12,288 cube, median of 20 |
| Plain int8 product, model shapes | GPU | 0.113 to 1.644 ms | m = 128 to 1,024, medians of 20 |
| Noised product (`L2`) | CPU reference | 0.54 to 285.5 s | same shapes, medians of 20 |
| Noise generation, not in `L2` | CPU reference | 103 to 661 ms | same shapes, medians of 20 |
| Tensor hashing, not in `L2` | CPU reference | 10.6 ms to 2.2 s | same shapes, medians of 20 |
| Proof generation | Host | 27.9 to 71.7 s, 59,724 bytes | m = 128, one proof for each of 8 layer types |
| Proof verification | Separate process | 4.3 to 10.6 s | the same 8 proofs, all accepted |

Here m is the number of tokens in the batch. The noised product needs m of at least 128, the noise rank, so 40 of the 72 configured shapes are recorded as unsupported. On these numbers the experiment's decision is that running this implementation next to model serving on the same GPU needs a different design first. That decision must be revisited after the CUDA rerun.

## Limits

- The CPU-reference timings say nothing about Pearl's CUDA kernels, and the host CPU was not recorded.
- These are isolated stages, not serving overhead: no scheduling, KV cache or concurrent workload.
- The inputs are synthetic. Nothing here shows that a model's inference was verified.
- Whether Pearl's noised product is hard to shortcut is a separate, open question: see the [note on quantised noise](docs/pearl-quantized-noise.tex).

The documents call the intended target "the arena": a vLLM-based inference verification system that is not part of this repository.

## Quickstart

Check the published run on any laptop, with no GPU. You need git, make and [uv](https://docs.astral.sh/uv/); the first run downloads a CPU build of PyTorch.

```sh
git clone https://github.com/OpenLabAIVerification/poc-proof-useful-work.git
cd poc-proof-useful-work
make check
```

It lints the harness, runs the tests that need no GPU, validates the run's records and regenerates its summaries to confirm that they match the raw samples:

```text
52 passed, 2 deselected
VALID
```

## Reproduce the run

You need x86-64 Linux and an H100 NVL with no other GPU job. Root access is not needed: the toolchain (CUDA 13.0, Rust, Python 3.12) and Pearl install inside the repository folder.

```sh
harness/scripts/bootstrap.sh && harness/scripts/build_pearl.sh && harness/scripts/check_env.sh
.venv/bin/python -m pytest harness/tests -v
harness/scripts/run_experiment.sh --out results/my-run
```

The published run took about two days, restarts included. `--resume` continues an interrupted one.

## Repository layout

| Path | What |
| --- | --- |
| [`harness/`](harness/) | The benchmark: configuration, Pearl build scripts, Python package, tests |
| [`results/`](results/README.md) | Raw samples, metadata and summaries of each run, and the long write-up |
| [`website/`](website/) | The site: Astro Starlight, with every measured number read from `results/` |
| [`docs/`](docs/) | The experiment's specification, and an open problem on Pearl's hardness assumption |

## Contributing, citation and licence

See [CONTRIBUTING.md](CONTRIBUTING.md), and [AGENTS.md](AGENTS.md) for coding agents. Report vulnerabilities as [SECURITY.md](SECURITY.md) describes. To cite this work, use [CITATION.cff](CITATION.cff) ("Cite this repository" in the sidebar).

Licensed under [Apache-2.0](LICENSE). Parts adapted from Pearl keep its ISC licence: see [NOTICE](NOTICE).
