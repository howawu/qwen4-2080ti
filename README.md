# Qwen4-35B-A3B on a single RTX 2080 Ti (22 GB) with Strata

A reproducible deployment recipe for running **Qwen4-35B-A3B** — a 35B-parameter
sparse Mixture-of-Experts model with ~3B active parameters per token — on a
single **NVIDIA RTX 2080 Ti 22 GB** (Turing, sm_75), using the **Strata**
inference engine with expert streaming and MTP speculative decoding.

This repository contains the **engine source, configuration, scripts, patches,
and documentation** needed to reproduce the deployment. It does **not** contain
model weights (they are tens of GB and are downloaded separately — see
[`docs/02-model-download.md`](docs/02-model-download.md)).

## Measured performance

Real serving with this repository's configuration (single 2080 Ti 22 GB):

| Metric | Value |
|---|---|
| Decode | **~118–133 tok/s** (varies with workload / draft acceptance) |
| Expert residency | all 10,240 routed experts VRAM-resident (zero PCIe/CPU expert traffic) |
| Prefill | ~900–2,000 tok/s (with prefix reuse) |
| Decode window | ~19.4 ms/window (verify ≈ 82%, draft ≈ 16%) |

Decode here is **verify-GPU-compute bound** — not bandwidth-bound (~38% of the
card's 616 GB/s) and not expert-streaming-bound. See
[`docs/06-tuning.md`](docs/06-tuning.md).

## Requirements

- **GPU:** NVIDIA RTX 2080 Ti **22 GB** (modded). An 11 GB card cannot hold all
  experts and will be slower.
- **System RAM:** ~64 GB (the PLE/n-gram table and the expert arena are RAM-resident).
- **Toolchain:** CUDA 12.8, Visual Studio 2022 BuildTools, Python 3.10+ (venv).
- **Disk:** ~50 GB free for the model weights.

## Quickstart

```bat
:: 1. Build the engine  ->  build\strata.exe
scripts\build-engine.cmd

:: 2. Download the weights (sha256-verified)
python scripts\download-model.py

:: 3. Prepare the model (split -> pack -> profile -> MTP -> tokenizer)
::    see docs\04-model-prep.md

:: 4. Launch the service on 127.0.0.1:8087
scripts\start-qwen4.cmd

:: 5. Smoke-test it
python scripts\verify-qwen4.py
```

The service exposes an OpenAI-compatible API at `http://127.0.0.1:8087/v1`.

## Repository layout

```
engine/      Strata C++/CUDA engine (vendored, qwen4exp/q4_lite + sm75 patches applied)
terminal/    Strata Python stack: serve/, tools/ (model prep), strata_control/, data/
config/      qwen4.json — the run configuration (args + STRATA_* tuning)
scripts/     build-engine.cmd, download-model.py, start-qwen4.cmd, toggle-qwen4.*, verify-qwen4.py
patches/     local-sm75.patch, local-sm75-combine.patch — the sm75/Turing engine diffs
docs/        reproduction guide (Chinese): prerequisites, download, build, prep, launch, tuning
model/       (gitignored) — downloaded weights + derived artifacts
build/       (gitignored) — engine build output
run/         (gitignored) — ready.json, logs
```

## Documentation (Chinese)

| Doc | Topic |
|---|---|
| [`docs/01-prerequisites.md`](docs/01-prerequisites.md) | 硬件与软件前提、venv 搭建 |
| [`docs/02-model-download.md`](docs/02-model-download.md) | 模型下载（仓库/大小/SHA256/镜像） |
| [`docs/03-engine-build.md`](docs/03-engine-build.md) | 引擎来源与构建步骤 |
| [`docs/04-model-prep.md`](docs/04-model-prep.md) | 模型准备管线（split/pack/profile/MTP/tokenizer） |
| [`docs/05-launch-verify.md`](docs/05-launch-verify.md) | 启动、配置、验证、API |
| [`docs/06-tuning.md`](docs/06-tuning.md) | STRATA_* 调优、spec、瓶颈分析 |

## References and license

- **Engine:** [Strata](https://github.com/Niko1221/Strata), MIT — vendored in
  `engine/` and `terminal/` at the `qwen4exp`/`q4_lite` state (upstream PR
  #7774) plus the local sm75 patches in `patches/`.
- **Model:** Qwen4-35B-A3B (Alibaba Qwen); GSQ-RCO quantizations from
  [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF);
  UD-IQ4_XS PLE table and MTP sidecar from
  [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Weights are
  governed by their own licenses — see [`NOTICE.md`](NOTICE.md).
- This repository's code, config, scripts, and docs: MIT, (c) 2026 howawu —
  see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).
- Full source list in [`REFERENCES.md`](REFERENCES.md).