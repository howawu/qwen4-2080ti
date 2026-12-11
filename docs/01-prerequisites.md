# 01 · 前提条件

## 硬件

| 部件 | 要求 | 说明 |
|---|---|---|
| GPU | NVIDIA RTX 2080 Ti **22 GB**（魔改） | Turing sm_75。**11 GB 版本放不下全部专家，会明显更慢** |
| 内存 | ~64 GB | PLE/n-gram 表与专家 arena 驻留在内存 |
| 磁盘 | ~50 GB 空闲 | 模型权重（不进 git，另行下载） |
| CPU | 无特殊要求 | 专家流式下 CPU 侧瓶颈很小 |

> 本部署在 RTX 2080 Ti 22 GB + 64 GB DDR4 上实测解码 ~118–133 tok/s。

## 软件

| 组件 | 版本 | 用途 |
|---|---|---|
| CUDA Toolkit | **12.8** | 引擎编译（nvcc，arch 75） |
| Visual Studio 2022 BuildTools | 2022 | MSVC 编译器 + 自带 CMake/Ninja |
| Python | 3.10+（建议 3.11） | terminal 服务与准备工具 |
| git | 任意 | 克隆本仓库 |

### Python 虚拟环境

terminal 栈与下载/准备工具需要若干 Python 依赖。建议建一个 venv：

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -r terminal\requirements.txt
pip install -U "huggingface_hub[cli]"
```

- `terminal\requirements.txt`：服务与工具运行依赖。
- `huggingface_hub[cli]`：`scripts/download-model.py` 下载模型用。
- 启动脚本（`start-qwen4.cmd`、`toggle-qwen4.cmd`）默认调用 PATH 中的 `python`，
  所以**运行前请先激活该 venv**（或把脚本里的 `python` 改成你的 venv 解释器路径）。

## 网络（下载模型时）

部分网络无法直连 `huggingface.co`。`scripts/download-model.py` 默认走
`hf-mirror.com` 镜像（`HF_ENDPOINT`）。若你的网络可直连，运行时设
`HF_ENDPOINT=https://huggingface.co` 即可。详见 `02-model-download.md`。

## 目录约定

本仓库假设如下布局（`model/`、`build/`、`run/` 均已 gitignore，本地生成）：

```
qwen4-2080ti/
├── engine/  terminal/        # 随仓库分发（源码）
├── config/qwen4.json         # 运行配置（路径相对仓库根）
├── scripts/                  # 构建/下载/启动/验证
├── patches/                  # sm75 引擎补丁（参考）
├── model/                    # 你下载+准备的权重（gitignore）
├── build/                    # 引擎产物 build/strata.exe（gitignore）
└── run/                      # ready.json、日志（gitignore）
```