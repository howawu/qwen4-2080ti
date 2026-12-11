# 04 · 模型准备

下载得到的是原始分片（`02-model-download.md`）；引擎要用的是转换后的产物。
以下工具都在 `terminal/tools/`，运行前**激活 venv** 并设 `PYTHONPATH=terminal`
（或在 `terminal/` 目录下运行）。

设好环境：

```bat
.venv\Scripts\activate
set PYTHONPATH=terminal
```

## 步骤

### 1. trunk40（主干视图，作 `--native`）

```bat
python terminal\tools\qwen4_split_gguf.py ^
  --gguf model\GSQ-RCO-IQ3_XXS\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
  --out  model\GSQ-RCO-IQ3_XXS\trunk40-GSQ-RCO-IQ3_XXS.gguf
```

把发布的 llama.cpp 布局（`block_count` 41 = 40 主干层 + 文件内 MTP 块 `blk.40`，
含合并张量 `attn_qkv_gate`/`ssm_beta_alpha`/`hc_*_down_inject`）转成 Strata 的
qwen4exp 主干视图：`block_count` 收到 40、合并张量按输出维拆分（字节级切片，非重量化）、
丢掉 `blk.40`（MTP 另作草稿）与 `per_layer_token_embd`（PLE 表由 `--ple-gguf` 从原分片读）。
产物是单分片 GGUF，用作 `--native` 与 `--native-dense-gguf`。

### 2. pack（专家 pack）

```bat
python terminal\tools\iq_pack.py ^
  --gguf model\GSQ-RCO-IQ3_XXS\trunk40-GSQ-RCO-IQ3_XXS.gguf ^
  --out  model\GSQ-RCO-IQ3_XXS\pack --compat-bf16
```

### 3. expert-profile（40 层 × 256 专家）

```bat
python terminal\tools\make_profile.py --no-base --n-layer 40 --n-expert 256 ^
  --out model\expert-profile-40x256.bin
```

### 4. MTP runtime（草稿）

```bat
python terminal\tools\mtp_qwen4_rt.py ^
  --gguf model\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf ^
  --out  model\GSQ-RCO-IQ3_XXS\mtp-rt
```

把发布的 MTP sidecar（Q8_0，41 块 qwen4exp）转成引擎的 drafter runtime（Flash-Next
的 `fc_*` 布局）。配置里 `--mtp` 指向 `model/GSQ-RCO-IQ3_XXS/mtp-rt`。

> **显存优化（可选）**：标准 sidecar 转换产出的 runtime 较大（~1.9 GB）。本部署实测
> 性能对应一个**更小的 IQ4_NL 量化草稿（~542 MiB）**——它腾出显存让全部 10,240 个专家
> 常驻 VRAM（社区报告里这是 2080 Ti 上最快的关键之一）。若你追求同样的"全专家驻留"
> 性能，可把 MTP 草稿量化到 IQ4_NL 再转 runtime；`--mtp` 指向你准备好的目录即可。
> 标准路径同样能跑，只是显存余量小、专家驻留可能不满。

### 5. tokenizer

配置 `--tokenizer` 指向 `model/UD-IQ4_XS/tokenizer-daily`，需要五个文件：
`tokenizer.json`、`vocab.json`、`merges.txt`、`token_type.json`、`chat_template.jinja`。
它们由 terminal 的分词工具从模型 GGUF 生成/抽取：

```bat
python terminal\tools\strata_tokenizer.py --help   :: 查看参数
```

把产物放到 `model/UD-IQ4_XS/tokenizer-daily/`。

## 结果布局

```
model/
├── GSQ-RCO-IQ3_XXS/
│   ├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf   (下载)
│   ├── trunk40-GSQ-RCO-IQ3_XXS.gguf                        (步骤1)
│   ├── pack/                                               (步骤2)
│   └── mtp-rt/                                             (步骤4)
├── UD-IQ4_XS/
│   ├── Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf         (下载，PLE 表)
│   └── tokenizer-daily/                                    (步骤5)
├── MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf                         (下载)
└── expert-profile-40x256.bin                               (步骤3)
```

与 `config/qwen4.json` 里的相对路径一一对应。下一步：`05-launch-verify.md`。