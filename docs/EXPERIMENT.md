# Standalone Pearl PoUW cost on one H100

Status: completed on 2026-12-18 with the deviation described under "Cost ladder". Results: [`results/`](../results/README.md).

This experiment measures the intrinsic cost of running Pearl's proof-of-useful-work
machinery on one H100. It does not connect Pearl to a blockchain or to the
verification arena. The theoretical question in `pearl-quantized-noise.tex` is separate: this
document is about the cost of the implementation in the Pearl repository, not about
whether Pearl's noised product is hard to compute.

## Question

If Pearl's prover runs alone on an H100, how much does each part of the protocol
cost, how much memory does it need, and how close is the useful GEMM to the GPU's
peak? The experiment also measures the cost of producing and checking a winning
proof. It does not measure the cost of running PoUW alongside serving inference.

## Scope

In scope:

- extract Pearl's NoisyGEMM, transcript, commitment, and proof paths;
- replace the blockchain with a local coordinator that supplies a key, target, and
  matrix commitments, and a local verifier that checks the result;
- measure the prover and verifier on one H100, with no other GPU workload running.

Not in scope:

- running PoUW concurrently with the arena;
- proving that an arena bf16 inference result is correct;
- changing the arena, its memory layout, or its verifier;
- block production, mining rewards, difficulty adjustment, or consensus;
- the FP8 noised-product hardness question.

The arena currently seals nearly all GPU memory, and any additional workload would
need a declared memory region and would affect challenge timing. A single H100 also
cannot separate serving interference from PoUW's own cost. Those questions need a
second experiment after this one.

## Why the inputs are quantized

Pearl's NoisyGEMM takes int8 operands. The arena's serving GEMMs are bf16 and must
produce exactly the same values as stock inference. Quantizing a copy of the arena's
weights and activations makes those operands usable by Pearl, but it does not
reproduce the bf16 GEMM output. This experiment therefore uses Pearl's arithmetic as
a cost benchmark only. It does not claim that the measured GEMM is the work behind
an arena answer.

If the goal later becomes proving the actual served computation, that requires a
different, bit-exact bf16 proof path; it is not an extension of the measurements here.

## Setup

Use a dedicated environment for the Pearl packages. Pearl's pinned Torch and CUDA
versions differ from the arena's vLLM environment, and mixing the two would make
build and runtime failures ambiguous. Record the Pearl commit, CUDA toolkit, Torch,
driver, GPU model, and clock/power settings with every result.

The target is one H100 NVL. Pearl's kernels are written for Hopper (`sm_90a`), but its
published performance numbers are for H200. Compare only runs on the same H100;
H200 figures are background, not a baseline.

### What is extracted

Start with the smallest set of Pearl packages needed to run a job:

- `miner/pearl-gemm` and `pearl-gemm-build-utils` for NoisyGEMM, noise generation,
  tensor hashing, commitments, and target checking;
- the noise, transcript, Merkle-tree, and opening logic from `miner/miner-base`;
- the ZK proof generation and verification path from `zk-pow`/its bindings, when it
  can be built independently of the gateway.

Do not extract the node, wallet, gateway, or block-submission loop. The vLLM plugin
is useful as a reference for how Pearl calls its kernels, but the arena will not run
that plugin in this experiment.

If the ZK toolchain cannot be separated cleanly, use a checked-in proof fixture to
measure verification first and report proof generation as blocked. The measurements
through the GEMM and target check are still meaningful without a working prover.

### Local replacement for the chain

The coordinator plays the part of the chain and the verifier:

1. choose a fresh key and a target, and provide committed matrix dimensions/contents;
2. ask the prover to compute one NoisyGEMM job;
3. receive the output and the PoW transcript/hash;
4. if the target is met, receive the openings and proof and verify them.

There is no reward or block. Normal timing runs use a target that is not met, so the
steady-state cost excludes proof generation. A separate forced-hit run uses the
easiest target to measure opening and proof cost. The report keeps the two numbers
separate and also states the expected amortized cost for a chosen hit rate.

For timing, keep the key and inputs fixed across repetitions. Run a small randomized
key check separately to confirm the implementation depends on the key and nothing is
precomputed across jobs.

## Workloads

Use matrices with the dimensions of the arena's model, Qwen2.5-32B-Instruct, as the
main shape set. The relevant reductions and output sizes are approximately:

| operation | reduction `k` | output `n` |
|---|---:|---:|
| Q projection | 5120 | 5120 |
| K/V projections | 5120 | 1024 |
| O projection | 5120 | 5120 |
| gate/up projections | 5120 | 27648 |
| down projection | 27648 | 5120 |
| LM head | 5120 | 152064 |

Read the exact values from the model config before running. For each operation, cover
the token counts the arena serves: small decode batches, the arena's larger decode
batches, and representative prefill lengths. Include small `M` values even if Pearl's
kernels reject them. Discovering a minimum `M` or other shape restriction is a
result, not a test failure to hide.

Use synthetic int8 operands for the main timing sweep, in the range Pearl's noise
configuration expects. Their values affect neither the kernel's work nor the memory
traffic, and synthetic inputs avoid conflating the measurement with model quality.
Optionally repeat the largest decode shapes with quantized model weights to check
that real operand distributions do not change the result.

All timing comparisons are between kernels on the same H100. Record the peak
measurement used for any utilization percentage; do not substitute a vendor's
theoretical number for the measured plain-GEMM baseline.

## Cost ladder

**Run-status note (2026-12-29):** the completed `2026-12-15-h100-nvl` run did not satisfy
the CUDA-kernel requirement for L1/L2/commitment: those stages used Pearl's CPU reference
implementations in `miner_base` / `pearl_mining` (`use_cuda=False`) instead of the
`pearl_gemm` CUDA kernels. See the correction in `results/WRITEUP.md`.

Measure each rung separately so the overhead can be attributed:

| rung | what runs |
|---|---|
| L0 | Pearl's plain int8 GEMM at the shape, and a bf16 GEMM for context |
| L1 | commitments, tensor hashing, and noise-factor generation, with no noised GEMM |
| L2 | full NoisyGEMM: noised operands, product, denoising, transcript, target check |
| L3 | one forced target hit: openings, proof generation, and proof verification |

L0 and the main product in L2 must produce the expected GEMM result; check this
before timing. L3 is split into prover-side proof generation and verifier-side proof
checking. Verifier time is a host/proof check, not a rerun of the GEMM.

## Procedure

1. Pin a Pearl commit. Build the extracted kernels in the isolated environment and
   record every version. Confirm that a tiny NoisyGEMM job matches a CPU/exact
   reference after denoising.
2. Implement the local coordinator and verifier around the extracted code. Test a
   valid job, a wrong output, a tampered opening, and a failed target. The verifier
   must reject the bad cases.
3. Benchmark the shape sweep on the H100. Warm up, repeat enough times to report a
   median and spread, and measure with CUDA events for GPU stages and host timers for
   proof stages.
4. Repeat with the forced-hit target to measure L3. Do not include this target in the
   steady-state per-GEMM figures.
5. Record peak GPU memory for persistent weights/commitments separately from
   transient per-job buffers.
6. Write the result table and one short interpretation: where the time and memory go,
   which shapes are supported, and what this implies for a possible co-residency
   experiment.

## Measurements

For every shape record:

- wall-clock time for L0, each L1 step, and L2;
- the ratio of L2 to L0 and the achieved GEMM throughput as a percentage of the
  measured same-box peak;
- contribution of noise generation, noising/denoising, and hashing, where the
  implementation exposes separate timings;
- persistent and transient GPU memory;
- for L3, opening/proof generation time, proof size, verifier time, and verifier
  memory;
- the expected per-token cost using the number of GEMMs in one Qwen2.5-32B layer and
  the number of layers, clearly labelled as an extrapolation from GEMM timings rather
  than a serving measurement.

The main result is a cost curve, not one number. A single ratio hides whether the
cost is in the extra arithmetic, memory traffic, noise generation, or hashing.

## Validity checks

- The denoised result matches the declared GEMM result before any timing is used.
- The location of time in the ladder matches the API calls; a stage that cannot be
  isolated is labelled as part of a combined stage.
- Target and key handling are deterministic for timing runs; a randomized-key run
  still produces a valid transcript and proof.
- The verifier rejects wrong outputs, bad Merkle openings, and proofs for the wrong
  public inputs.
- Proof generation is never included in the steady-state GEMM average.
- All ratios use the same H100 and the same software build as their baseline.
- No number is described as serving overhead, available arena slack, or verified
  inference. Those claims require the separate co-residency or integrated-kernel
  experiment.

## Results to keep

Keep the raw per-shape records (JSON or CSV) and a short results note in this
repository. The note must state the Pearl commit, the exact commands or entry point,
the GPU and software versions, and any shape that failed to compile or run. Raw
profiles and binaries do not need to be committed.

## Decision after the experiment

If the measured cost is small enough to leave room for a useful amount of work, the
next step is to design a same-GPU experiment with a declared memory carve-out and
measure interference with arena serving. That experiment changes the arena
configuration and still does not prove that the inference computation itself is
useful.

If the cost is already large before any interference, or if the supported shapes do
not cover arena decode batches, the result is that adapting this implementation to
the arena needs a different design before a co-residency run is worth doing.
