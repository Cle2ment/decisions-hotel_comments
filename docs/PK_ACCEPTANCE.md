# PK 一键验收（scripts/pk_check.py）

`scripts/pk_check.py` 在本机一次完成 PK 预检与验收演练：预检（不加载模型）→
常驻推理服务 → repeat 次预测 → 一致性/格式/ID 校验 → `summary.json` 与可读摘要。
与 [PK_RUNBOOK.md](PK_RUNBOOK.md) 的手动逐步演练互补：正式 PK 前建议先跑本脚本
确认全链路，正式评测当天再按 RUNBOOK 手动执行留痕。

所有产物保留在 `artifacts/pk_acceptance/<timestamp>/`，任何失败非零退出且不删除日志。

## 1. 启动与使用方式

前提：

- 仓库完整、`code/` 下 `uv sync --locked` 已完成（Python 3.13、torch 2.11.x+cu128、laya 0.4.12）；
- 训练/校准产物已落盘（见下文资产清单），HF 快照在 `artifacts/hf_cache/`；
- 全程离线：服务启动时内部调用 `enable_offline()`，不访问 Hugging Face 网络。

在 `code/` 下执行（PowerShell / bash 均可）：

```bash
uv run python scripts/pk_check.py --input ../data/sample_input.csv --repeat 3 --device cuda --cuda-graph
```

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--input` | 必填 | 输入 CSV，固定 `id,review` 两列；相对当前目录解析 |
| `--repeat` | 3 | 验收预测次数 |
| `--device` | `cuda` | `cuda` / `cpu`；`cuda` 时预检要求 `torch.cuda.is_available()` |
| `--cuda-graph` | 关 | 启动服务时追加 `--cuda-graph`（路线A）；复用已有服务时校验其已启用 |
| `--port` | 8766 | 常驻推理服务端口（协议固定 127.0.0.1） |
| `--service-timeout` | 600 | 等待服务 `/health` 就绪的秒数 |
| `--predict-timeout` | 600 | 单次预测请求超时秒数 |

退出码：`0` 验收通过；`1` 验收未通过（原因写入 summary 与 stderr）；`2` 用法错误。

正式 120 条输入就位后，仅替换 `--input` 路径（同格式 `id,review`），其余口径不变。

## 2. 四个阶段

### 阶段 1：预检（不加载模型）

- 资产存在性 + SHA-256（哈希记录进 `summary.json`，供 PK 日留档比对）：
  - `artifacts/final/laya/head.pt`、`config.json`、`temperature.json`、
    `direction_calibration/direction_isotonic.joblib`；
  - `artifacts/final/baseline/baseline_tfidf_logreg.joblib` 与其 `config.json`；
  - 指定 revision 快照目录
    `artifacts/hf_cache/models--convaiinnovations--laya-multilingual/snapshots/1720e3e3…`（revision 单一来源为 `src/modeling.py`，只查目录与文件数，不哈希大权重）；
  - `code/uv.lock`。
- 运行时：Python / torch / laya 版本与 `torch.cuda.is_available()`（只导入库，不加载权重）。
- 输入 CSV：UTF-8（兼容 BOM）编码、固定 `id,review` 两列、非空、id 唯一、
  **id 按字符串保留**——用与预测管线相同的 pandas 口径复核，纯数字 id 的前导零/
  数字格式漂移（如 `0007` → `7`）直接报错，而不是等到输出比对才发现；同时统计
  空评论条数（与 `predict.is_empty_review` 同一口径）。
- 输出目录 `artifacts/pk_acceptance/<timestamp>/` 可写（写入探测文件验证）。

### 阶段 2：常驻推理服务（127.0.0.1:8766）

- 已有服务：`GET /health` 就绪后，从 `/info` 校验设备、CUDA Graph 开关、
  `batch_size=1` 和封版模型身份，全部匹配才复用。身份缺失、与本机封版资产不符，
  或服务尚未就绪时，验收报错退出，不会终止已有服务。
- 封版身份包括固定 revision、推理配置，以及快照、决策头、温度文件、回退模型和
  校准器的启动时 SHA-256。验收会与当前本地资产比对；运行期间不要替换这些文件。
- 无服务：在指定端口启动 `src/inference_service.py` 子进程，stdout/stderr 写入
  `service.log`。就绪后同样校验身份；等待失败或身份不符时，会回收本脚本启动的子进程。
- 启动耗时单列：脚本侧 `start_elapsed_sec`（进程拉起到 ready），以及服务自报的
  `model_load_sec` / `warmup_sec` / `startup_total_sec` / `cuda_graph_capture_sec`
  与 `accel_mode`（来自 `/info`）。
- 结束时**清理由脚本启动的服务**（terminate + wait）；复用的服务不动。

### 阶段 3：repeat 次验收运行

每次调用 `scripts/predict_remote.py --input <input> --mode sample`，产物从
`artifacts/ui_runs/<run_id>/` 复制为 `run_<i>.csv` 与 `run_<i>.csv.meta.json`。
每次记录：

- `total_wall_sec`：脚本侧总墙钟（进程 + HTTP + 服务端处理），与模型耗时分开；
- `server_total_wall_sec`：服务端单次运行墙钟（含格式校验/落盘）；
- `inference_sec` / `avg_inference_ms`：来自输出 meta 的纯模型推理口径，
  **不含 HTTP 等待、进程启动与 UI 时间**；
- `latency_p50_ms` / `latency_p95_ms`：输出 CSV 逐行 `latency_ms`（batch=1 逐条、
  GPU 同步）的 P50 / P95 分位数；
- `service_start_elapsed_sec`：镜像服务启动耗时（单列，不摊入单条耗时）；
- `input_sha256_match`：worker 保存的 UTF-8 字节与 CLI 实际提交的文本一致
  （CLI 读取时去除 BOM、归一换行）。

### 阶段 4：校验与汇总

- 跨次一致性：各次 `id/pred_label/confidence` 逐行逐字一致（`latency_ms` 为真实测量，
  允许不同）；
- 格式检查：调用 `scripts/evaluate_sample.py --check-only`，每次运行作为一个提交，
  完整报告存入 `format_check.log`；
- ID 逐字一致：输出 id 与输入原始文本逐字比对（顺序敏感）。前导零丢失会明确标记
  `leading_zero_loss` 并判为失败，**不静默通过**；
- 写 `summary.json`（机器可读）与 `summary.txt`（可读摘要）并打印；
  通过 = 无任何 error 且三项校验全部 OK。

## 3. 输出目录

```text
artifacts/pk_acceptance/<timestamp>/
├── summary.json            # 机器可读汇总：passed、资产哈希、运行时、服务计时、逐次耗时、校验结果
├── summary.txt             # 面向人的验收摘要（与终端输出一致）
├── service.log             # 服务 stdout/stderr（启动失败先看这里；复用服务时无此文件）
├── run_1.csv               # 第 1 次预测输出（id,pred_label,confidence,latency_ms）
├── run_1.csv.meta.json     # 对应 meta（固定 7 键 + 服务复用字段）
├── run_1.out               # 第 1 次 predict_remote 的完整 stdout/stderr
├── …（run_2、run_3 同构）
└── format_check.log        # evaluate_sample.py --check-only 报告
```

## 4. 验收口径

`summary.json` 的 `"passed": true` 且退出码 0，要求同时满足：

1. 预检全部通过：资产存在（SHA-256 已记录）、版本正确、CUDA 可用、输入合规、输出目录可写；
2. `repeat` 次 `id/pred_label/confidence` 逐行一致（`checks.repeat_consistency.ok`）；
3. `evaluate_sample.py --check-only` 全部提交 `ok: true`（`checks.format_check.ok`）；
4. 输出 id 与输入逐字一致，无前导零丢失（`checks.ids_verbatim.ok`）。

耗时口径（全部写入 `summary.json`，互相不混算）：

| 字段 | 口径 |
|---|---|
| `inference_sec` / `avg_inference_ms` | 输出 meta：纯模型推理（batch=1，GPU 同步），不含 HTTP/进程/校验等待 |
| `latency_p50_ms` / `latency_p95_ms` | 输出 CSV 逐行 `latency_ms` 的分位数（batch=1 逐条口径） |
| `total_wall_sec` | 脚本侧单次运行总墙钟（含进程启动与 HTTP），单列 |
| 服务启动/预热 | `start_elapsed_sec`（脚本侧）与 `/info` 的 `model_load_sec`/`warmup_sec`/`cuda_graph_capture_sec`，单列 |

## 5. 常见失败排查

| 现象 | 处理 |
|---|---|
| 缺少资产（head.pt / 快照 / uv.lock 等） | 先完成训练/校准产物落盘与快照准备，再重跑 |
| 输入不是 UTF-8 | 用 UTF-8（或 UTF-8-BOM）重新另存输入 |
| id 前导零/数字格式漂移 | 给纯数字 id 加前缀（如 `ID0001`），避免 pandas 解析成整数 |
| 指定端口已有服务但未就绪、配置不一致或模型身份不匹配 | 排查或手动停止旧服务，再重跑验收 |
| 单次预测失败/超时 | 看 `run_<i>.out` 与 `service.log` 尾部；单任务锁下并发请求会返回 409 |
| 输出格式检查失败 | 看 `format_check.log` 的具体 errors 列表 |

## 6. 代码质量检查

预检与汇总逻辑的单元测试不依赖 GPU、不启动服务、不联网：

```bash
uv run pytest tests/test_pk_check.py -q
uv run ruff check .
uv run ty check src tests
```

完整回归见 [PK_RUNBOOK.md](PK_RUNBOOK.md) 第 9 节；服务协议细节见
[VISUALIZATION_PROTOCOL.md](VISUALIZATION_PROTOCOL.md)。

## 7. 本次验收记录（2026-12-12）

命令：

```powershell
Set-Location code
uv run python scripts/pk_check.py --input ../data/sample_input.csv --repeat 3 --device cuda --cuda-graph
```

结果：**验收通过**。输入 10 行，空评论 0；三次 `id/pred_label/confidence` 一致，格式检查通过，输出 ID 与输入逐字一致。

- 服务启动总耗时 9.14s：模型加载 4.462s、预热 1.1372s、CUDA Graph 捕获 0.5671s。
- 三次 `avg_inference_ms`：12.77 / 10.84 / 10.67 ms，均值 11.427 ms。
- 三次总墙钟：0.8212 / 0.8600 / 0.8625s。
- 证据目录：`artifacts/pk_acceptance/20261212-020205/`（含 `summary.json`、`summary.txt`、三次 CSV/meta、服务与格式检查日志）。
- 脚本启动的服务已清理，没有遗留监听进程。

