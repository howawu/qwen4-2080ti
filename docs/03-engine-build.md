# 03 · 引擎构建

## 来源

`engine/` 是随仓库分发的 Strata 引擎源码（MIT，上游
[Niko1221/Strata](https://github.com/Niko1221/Strata)），处于 **qwen4exp / q4_lite**
几何支持状态（上游 PR #7774，head `18d4670a`），**并已应用本部署的 sm75/Turing
补丁**（`patches/local-sm75.patch`、`patches/local-sm75-combine.patch`）。因此直接
构建即可，无需再打补丁；`patches/` 保留用于对照上游 diff、或在你自己的上游检出上
复现同样的改动。

补丁涉及的文件（sm75 CUDA 核与校验路径）：
`tail_hit_masks.hpp`、`native_moe.{hpp,cu}`、`sm75_gdn_qkv.{hpp,cu}`、`verify.cpp`、
若干 parity/probe 测试、`CMakeLists.txt`。

## 构建

运行：

```bat
scripts\build-engine.cmd
```

它做的事（对应 `scripts/build-engine.cmd` 内容）：

1. 初始化 VS2022 x64 环境（`vcvars64.bat`）；
2. 把 CUDA 12.8 与 VS 自带 Ninja 加入 PATH；
3. CMake 配置（源码 `engine/`，输出 `build/`）：

   ```
   cmake -S engine -B build -G Ninja
     -DCMAKE_BUILD_TYPE=Release
     -DCMAKE_CUDA_ARCHITECTURES=75      # Turing sm_75（2080 Ti）
     -DSTRATA_GEOMETRY=q4_lite          # Qwen4-35B-A3B 几何
     -DSTRATA_ENABLE_CUDA=ON
     -DSTRATA_NATIVE_EXPERTS=ON
     -DSTRATA_BUILD_TESTS=OFF
     -DSTRATA_BUILD_INKLING=OFF
     -DSTRATA_BUILD_INKLING2=OFF
   ```

4. `cmake --build build --target strata`，产物 **`build/strata.exe`**。

构建日志写入 `build/build.log`。

## 按你的安装调整路径

`build-engine.cmd` 顶部默认指向：

- `VSROOT = C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`
- `CUDA_BIN = C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin`

若你的 VS BuildTools 或 CUDA 装在别处（或版本不同），改这两行即可。`config/qwen4.json`
的 `exe` 字段已指向相对路径 `build/strata.exe`，与产物位置一致。

## 验证构建

构建成功后 `build/strata.exe` 应存在。可选：跑引擎自带的 parity/probe 目标
（`q4_tail_fuse_parity`、`q4_direct_combine_parity`、`q4_gdn_qkv_probe`）确认 sm75
核正确——它们由同一 CMake 工程产出，把 `--target strata` 换成这些目标即可单独构建。

下一步：`04-model-prep.md`（准备模型权重）。