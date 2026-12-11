# Notice, Attribution, and Licenses

This repository is a **deployment recipe** for running `Qwen4-35B-A3B` on a
single NVIDIA RTX 2080 Ti (22 GB, Turing sm_75) with the Strata inference
engine. It contains **code, configuration, scripts, and documentation only** —
no model weights. The weights are large (tens of GB) and are downloaded
separately under their own licenses (see below).

## 1. Vendored engine and terminal (`engine/`, `terminal/`)

- **Project:** Strata — a CUDA/HIP/SYCL/Metal inference engine with an
  OpenAI/Anthropic-compatible server, plus a one-click terminal setup.
- **Upstream:** https://github.com/Niko1221/Strata (default branch `main`).
- **License:** MIT, `Copyright (c) 2026 Niko1221 and the Strata contributors`.
- **State vendored here:** the `qwen4exp` / `q4_lite` geometry support for
  Qwen4-35B-A3B (upstream PR #7774, "[Engine] qwen4exp: Qwen4-35B-A3B
  (q4_lite) support", head `18d4670a1a0bd08a683dfff98c446feaa86dc739`),
  **plus** the local sm75/Turing optimizations carried in `patches/`
  (`local-sm75.patch`, `local-sm75-combine.patch`). The `engine/` tree in this
  repo already has those patches applied, so it builds directly; the patch
  files are kept for reference and for re-applying them to a fresh upstream
  checkout.

The patches touch the sm75 CUDA kernels and verification paths:
`tail_hit_masks.hpp`, `native_moe.{hpp,cu}`, `sm75_gdn_qkv.{hpp,cu}`,
`verify.cpp`, the parity/probe tests, and `CMakeLists.txt`.

## 2. Third-party notices

Upstream Strata ships third-party notices under `terminal/` and the engine;
the relevant ones carried from upstream are:

- `DFLASH2-TJM8874-MIT.txt` — DFlash2 drafter (MIT)
- `INKLING-2-MINI-DFLASH2-APACHE-2.0.txt` — Inkling-2-Mini DFlash2 (Apache-2.0)

These are not used by the Qwen4 path documented here (Qwen4 drafting uses MTP;
the engine logs `DFlash2 is for Qwen3.8-Flash-Next only`), but they are part of
the vendored tree and remain under their respective licenses.

## 3. Model weights (NOT in this repository)

The reproduction steps download the following; each is governed by its own
license and repository terms, not by this repo's MIT license:

| Artifact | Source | License / terms |
|---|---|---|
| Qwen4-35B-A3B base model | Alibaba Qwen (Qwen4-35B-A3B) | Per the Qwen model card / license |
| GSQ-RCO GGUF quantizations (IQ3_XXS used here) | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | Per that repository |
| n-gram / PLE table | `ISTA-DASLab/.../ngram/` (BF16, Q8_0) or Unsloth UD table | Per those repositories |
| UD-IQ4_XS GGUF (PLE shard used here) | `unsloth/Qwen4-35B-A3B-GGUF` | Per that repository |
| MTP sidecar (Q8_0 drafter) | `unsloth/Qwen4-35B-A3B-GGUF/MTP/` | Per that repository |

Respect the upstream licenses and any non-commercial / research restrictions
attached to the base model and quantizations.

## 4. Deployment config, scripts, and docs (`config/`, `scripts/`, `docs/`, `README.md`)

- `Copyright (c) 2026 howawu`, MIT (see `LICENSE`).
- These are the deployment-specific configuration, launch/build/download
  scripts, and reproduction documentation produced for this repo.