# 05 · 启动与验证

## 配置（config/qwen4.json）

运行配置里的路径**相对仓库根**（`cwd` 为 `.`，启动脚本会 cd 到仓库根）。关键字段：

| 字段 | 值 | 说明 |
|---|---|---|
| `exe` | `build/strata.exe` | 引擎产物（`03-engine-build.md`） |
| `model_name` | `qwen4-35b-a3b-gsq-rco-iq3_xxs` | 服务上报的模型 id |
| `arch` | `qwen4exp` | 架构 |
| `max_context` | 1048576 | 1M 上下文 |
| `args` | `--pack/--native/--native-dense-gguf/--ple-gguf/--expert-profile/--mtp …` | 指向 `model/` 下各产物 |
| `--ple-gguf` | `model/UD-IQ4_XS/…-00002-of-00002.gguf` | PLE/n-gram 表（IQ4_NL） |
| `--expert-cache` | `10240` | 全部专家（40×256）入缓存 |
| `drafting` / `mtp` | `mtp` / `true` | 用 MTP 草稿投机解码 |
| `env` | 一批 `STRATA_*` | 调优开关，见 `06-tuning.md` |

若你的 strata 构建把配置相对路径解析到别的基准，把上述路径改成绝对路径即可。

## 启动

```bat
.venv\Scripts\activate
scripts\start-qwen4.cmd
```

它 cd 到仓库根、设 `PYTHONPATH=terminal`，运行：

```
python -u -m serve.server --engine strata --config config/qwen4.json ^
  --host 127.0.0.1 --port 8087 --no-api-key --ready-file run/ready.json
```

**首次启动较慢**：要把 PLE 表锁进内存（~10.7 GiB，约 13 秒）并填充专家 arena，
请耐心等待 `run/ready.json` 出现且 `api_state`/`model_state` 为 `ready`。日志在
`run/qwen4.log`。

## 验证

```bat
python scripts\verify-qwen4.py
```

它检查 `/health`、`/v1/models`，跑算术题（17×29−8=485）、分块预填校验码、流式输出，
结果写入 `run/verified-generation.json`。全部通过即部署正确。

## API

服务是 OpenAI 兼容的：`http://127.0.0.1:8087/v1`

```bat
curl -s http://127.0.0.1:8087/v1/chat/completions -H "Content-Type: application/json" ^
  -d "{\"model\":\"qwen4-35b-a3b-gsq-rco-iq3_xxs\",\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}],\"max_tokens\":64}"
```

`model` 用 `run/ready.json` 里的 `model_id`。

## 开关脚本（可选）

`scripts\toggle-qwen4.cmd` 是桌面开关（启动/停止/状态），调用 `toggle-qwen4.py`
（依赖 `psutil`）。它按 `run/ready.json` 与 8087 监听进程判断状态，避免重复启动。

下一步：`06-tuning.md`（调优与瓶颈）。