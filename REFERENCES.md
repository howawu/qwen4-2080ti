# References

## Upstream engine

- **Strata** — https://github.com/Niko1221/Strata (MIT). The engine and
  terminal vendored in `engine/` and `terminal/`.
- **PR #7774** — "[Engine] qwen4exp: Qwen4-35B-A3B (q4_lite) support"
  (head `18d4670a1a0bd08a683dfff98c446feaa86dc739`). The qwen4exp/q4_lite
  geometry this deployment runs.
- The `q4_lite` geometry lives at
  `engine/include/strata/core/geometries/q4_lite.hpp`.

## Model sources (Hugging Face)

- **Base model:** `Qwen/Qwen4-35B-A3B` — the BF16 reference. 35B-parameter
  sparse MoE, 3B active per token, 256 routed experts (top-8) + 1 shared,
  40 layers (30 Gated DeltaNet linear attention + 10 Qwen Sparse Attention),
  1M context, plus a ~20B-parameter n-gram embedding.
- **GSQ-RCO quantizations (used here: IQ3_XXS):**
  `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`. Builds: IQ2_S (2.75 bpw),
  Q2_K_XL (3.00), IQ3_XXS (3.25), IQ3_S (3.50). The n-gram/PLE table ships
  separately under `ngram/` (BF16 40.96 GB, Q8_0 21.76 GB) and is shared by all
  builds. IQ3_XXS reaches ~100.2% of the base model's task average on the
  card's five benchmarks.
- **Unsloth UD quantizations (PLE shard used here: UD-IQ4_XS):**
  `unsloth/Qwen4-35B-A3B-GGUF`. The `UD-IQ4_XS` build's second shard carries
  the `per_layer_token_embd` (PLE/n-gram) table at IQ4_NL (~10.7 GiB); its
  `MTP/` directory carries the Q8_0 MTP sidecar.

## Community benchmarks (2080 Ti / Qwen4-35B-A3B)

Single RTX 2080 Ti 22 GB, Strata engine — decode tok/s (varies with workload):

- ~140–144 tok/s on code with an IQ4_NL-quantized MTP draft (all 10,240 experts
  resident) — the fastest single-card reports.
- ~118–133 tok/s mixed — this repository's measured serving range.
- ~98.8 tok/s (11 GB card, UD-Q4_K_M, engine 0.1.74); ~90.4 tok/s (11 GB,
  Q4_K_M, only 2,299/10,240 experts resident).
- ~55–65 tok/s real serving on a Rust port (RustingStrata) at 512k context —
  the C++ Strata engine here is ~2x faster on the same model/card.

Representative public reports: `pemwong/2080ti-strata-qwen4` (GitHub), the
ai-muninn.com Qwen4-2080Ti benchmark writeup, `RustingStudio/RustingStrata`
issue #251, and Strata community-benchmark PRs #7897 / #7789.

## Local tuning references (carried into `docs/`)

- The deployment's decode-timing instrumentation (`STRATA_DECODE_TIMING=1`)
  and the window breakdown (verify / draft / GPU-reach wait) documented in
  `docs/06-tuning.md`.
- Bottleneck finding: at ~130 tok/s the decode is **verify-GPU-compute bound**
  (GPU-reach wait 0.00, zero expert PCIe/CPU traffic, all experts VRAM
  resident), not bandwidth-bound (~38% of the card's 616 GB/s) and not
  streaming-bound.