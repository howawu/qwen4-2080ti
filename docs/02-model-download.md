# 02 · 模型下载

本部署需要三个下载件（权重不进 git）。`scripts/download-model.py` 一次性下载并
按 size + sha256 校验；也可用 `hf` CLI 手动下载。

## 下载件清单

| 文件（落地路径） | 来源仓库 | 大小（字节） | SHA256 |
|---|---|---|---|
| `model/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | 15,537,914,144 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| `model/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`（PLE / n-gram 表，IQ4_NL） | `unsloth/Qwen4-35B-A3B-GGUF` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `model/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`（MTP sidecar，~2.0 GB） | `unsloth/Qwen4-35B-A3B-GGUF` | — | —（仓库自带校验） |

> 主权重是 **GSQ-RCO IQ3_XXS**（ISTA-DASLab，3.25 bpw，官方卡上达到基线任务均值的
> ~100.2%）。PLE/n-gram 表用的是 **unsloth UD-IQ4_XS 的第二分片**（IQ4_NL，~10.7 GiB）——
> 引擎的 `--ple-gguf` 指向它。官方也提供 ISTA 的 n-gram 表（BF16 40.96 GB / Q8_0 21.76 GB，
> 见 `ngram/`），二者择一即可；本部署实测用的是 UD-IQ4_XS 分片。

## 方式一：脚本下载（推荐）

```bat
python scripts\download-model.py
```

脚本会：
- 默认经 `hf-mirror.com` 下载（`HF_ENDPOINT`）；
- 落到上表路径；
- 校验 size 与 sha256，不符即报错退出。

直连可用的网络：

```bat
set HF_ENDPOINT=https://huggingface.co
python scripts\download-model.py
```

## 方式二：hf CLI 手动下载

```bat
pip install -U "huggingface_hub[cli]"
:: 直连或先 set HF_ENDPOINT=https://hf-mirror.com

hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ^
  --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" ^
  --local-dir model\GSQ-RCO-IQ3_XXS

hf download unsloth/Qwen4-35B-A3B-GGUF ^
  --include "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" ^
  --local-dir model
```

## 校验（可选）

下载后核对 sha256（前两个文件）：

```bat
certutil -hashfile model\GSQ-RCO-IQ3_XXS\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf SHA256
certutil -hashfile model\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf SHA256
```

与上表一致即正确。下一步见 `04-model-prep.md`（把这些原始分片转成引擎要用的
trunk40 / pack / profile / MTP runtime / tokenizer）。