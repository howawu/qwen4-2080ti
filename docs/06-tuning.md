# 06 · 调优与瓶颈

## 怎么判断速度（重要）

**用 `ms/window` 和 GPU 阶段行判断，不要用单独的 tok/s**——tok/s 随文本走（专家路由
和草稿接受率随内容变）。配置里 `STRATA_DECODE_TIMING=1` 打开解码计时，日志会打印每窗口分解：

```
strata decode timing: N windows, avg T 3.00, X.XX tokens/window, 19.4 ms/window
  = adapt wait + verify 16.2 (GPU-reach wait 0.00 + per-layer host 0.00 + stage 0.02)
  + commit/emit + draft 3.2 + …;
  per layer-window: CPU experts 0.00, VRAM hits 0.00, PCIe 0.00; 0.0 swaps/window
strata serve: prompt … tok/s, N generated in … ms (XXX tok/s), drafts accepted A of B
```

## 本部署的瓶颈定位（实测结论）

在 ~130 tok/s 时，解码是 **verify 阶段 GPU 算力受限**：

- **不是带宽墙**：96 tok/s 时 DRAM 占用 ~173 GB/s（峰值 616 GB/s 的 28%）；外推到
  130 tok/s 约 38%，离饱和（~342 tok/s）还远。
- **不是流式/延迟墙**：专家流量全零（CPU experts 0、PCIe 0、swaps 0），GPU-reach wait
  0.00——全部 10,240 个专家驻留 VRAM，没有取数停顿。
- **当前的墙** = verify 前向的 GPU 核计算（占窗口 ~82%）+ 草稿（~16%）+ spec 接受率。

窗口构成（~19.4 ms/窗口，avg T 3.0，2.3–2.6 token/窗口）：verify ~16.2 ms、draft ~3.2 ms、
其余可忽略。

## 关键调优项（config/qwen4.json 的 env 与 args）

`env` 里是这套部署实测出来的一整套 `STRATA_*` 开关，大致分几类：

- **sm75/Turing 核路径**：`STRATA_SM75_GDN_QKV`、`STRATA_SM75_Q6K_DOWN`、
  `STRATA_SM75_Q4_EXPERT_MODE8_WIDE`、`STRATA_SM75_IQ4_XS_DOWN`、`STRATA_SM75_ROUTER_TOP8`、
  `STRATA_QSA_V2_SM75_G8` 等——针对 Turing 的核选择。
- **投机解码（MTP）**：`STRATA_SPEC_COUPLED`、`STRATA_SPEC_GUMBEL`、`STRATA_SPEC_COST`；
  args 里 `--spec 3`、`--spec-min-p 0`、`drafting=mtp`。
- **GSQ 预填/下投影**：`STRATA_GSQ_PREFILL_I8_DOWN`、`STRATA_GSQ_PREFILL_I8_MAX_TOKENS`、
  `STRATA_GSQ_IQ3S_*_COMPACT_MASK` 等。
- **解码计时/观测**：`STRATA_DECODE_TIMING=1`（上面的窗口分解）。

完整集合以 `config/qwen4.json` 为准——那是这套部署实测调出来的配置，逐项改动前建议
先复现基线再 A/B。

## 显存与驻留

- `--expert-cache 10240` + `--expert-cache-per-layer`：全部专家入缓存。22 GB 卡 +
  较小的 MTP 草稿（IQ4_NL ~542 MiB，见 `04-model-prep.md`）才能放下全部专家——这是
  "专家零流量、verify 算力受限"的前提。
- `--vram-reserve-mib 1024`：给桌面/系统留显存余量。经验上下限：空闲显存 ~800 MiB 是
  告警线，代表负载后留 ~1.5–2 GiB 较稳。
- `--kv int8` + `--kv-resident 327680`：KV 量化 + 常驻窗口。
- **PLE 表驻留**：residency 策略自动选——10.7 GiB 的 IQ4_NL 表在 RAM 富余时锁进内存
  （`--ple-io ram`，日志 "PLE table locked in RAM"）；RAM 不够时转 SSD 直读
  （`--ple-io direct`，本机 NVMe 上直读健康）。`STRATA_PLE_AUTO_RAM=0` 可强制直读。
  PLE 每 token 只 gather 16 行（~1 KB），开销极小。

## 上下文

`--max-context 1048576`（1M）、`--rope-scaling none`、`--yarn-orig-ctx 1048576`。
长上下文下注意力成本上升属正常（预填 tok/s 会降）。

## 再想更快的方向

带宽和流式都不是墙，所以加带宽/加流式无用。空间在：
1. **更快的解码核**（verify 占 82%）——核级优化；
2. **更高的 spec 接受率 / 合适的草稿**（接受率随内容 64–80%）；
3. 换更新的卡。

社区同类报告（单卡 2080 Ti 22 GB）：代码负载用 IQ4_NL 小草稿可达 ~140–144 tok/s，
与本部署区间重叠——差距主要在负载，不在配置。详见 `REFERENCES.md`。