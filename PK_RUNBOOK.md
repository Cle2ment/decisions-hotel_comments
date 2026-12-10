# PK 演练操作手册

本手册用于在本机 Windows + RTX 5070 Ti 上完成一次课题一离线 PK 演练。正式 120 条输入尚未提供，本手册用 10 条样例验证流程，并用复制生成的 120 条压力输入检查吞吐和格式；压力输入不代表正式成绩。

所有命令均在 **PowerShell 7（pwsh）** 中执行。

## 1. 进入项目并检查环境

在仓库根目录执行：

```powershell
Set-Location code
uv sync --locked
uv run python -c "import platform,torch,laya; print(platform.python_version()); print(torch.__version__, torch.cuda.is_available()); print(laya.__version__)"
```

应看到 Python 3.13.x、PyTorch 2.11.0+cu128、CUDA 为 True、Laya 0.4.12。

## 2. 检查模型和校准器

在仓库根目录执行：

```powershell
$assets = @(
  'artifacts/final/laya/head.pt',
  'artifacts/final/laya/config.json',
  'artifacts/final/laya/temperature.json',
  'artifacts/final/laya/direction_calibration/direction_isotonic.joblib',
  'artifacts/final/baseline/baseline_tfidf_logreg.joblib'
)
$missing = $assets | Where-Object { -not (Test-Path $_ -PathType Leaf) }
if ($missing) { throw "缺少模型文件：$missing" }

$snapshot = 'artifacts/hf_cache/models--convaiinnovations--laya-multilingual/snapshots/1720e3e3357cfe1e281542e223f8273b0890ca34'
if (-not (Test-Path $snapshot -PathType Container)) { throw '缺少指定模型快照' }
'ASSETS_OK'
```

再确认校准器能按当前扁平模块路径加载：

```powershell
Set-Location code
uv run python -c "from calibration import load_isotonic; print(type(load_isotonic('../artifacts/final/laya/direction_calibration/direction_isotonic.joblib')))"
```

注意：扁平化模块后，校准器需要在当前结构下重新拟合保存；不要复用记录旧模块路径的 joblib。

## 3. 准备输入

输入必须是 UTF-8 CSV，固定两列：

```csv
id,review
SAMPLE1_01,房间干净，服务很好。
```

要求：

- `id` 唯一且顺序固定；
- `review` 为非空评论时正常推理；
- 空文件、重复 ID 会直接报错；
- 不需要答案列。

本次演练使用 `data/sample_input.csv`。正式评测时把下面命令中的输入路径换成本次评测的 120 条文件即可。

## 4. 运行离线预测

在 `code/` 下执行：

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
uv run python scripts/predict.py --topic 1 --input ../data/sample_input.csv --output ../artifacts/pk_dry_run/sample_a.csv --batch_size 1 --device cuda
```

重复一次，输出到 `sample_b.csv`。两次都应出现 `PREDICT OK`。

输出文件包含：

```text
id,pred_label,confidence,latency_ms
```

同目录还会生成 `sample_a.csv.meta.json`，记录模型加载时间、纯推理时间、批大小和设备。

## 5. 检查输出格式

```powershell
uv run python scripts/evaluate_sample.py --topic 1 --check-only --input ../data/sample_input.csv --submissions a=../artifacts/pk_dry_run/sample_a.csv b=../artifacts/pk_dry_run/sample_b.csv
```

应看到两个提交均为 `ok: true`，最后输出 `CHECK OK`。

## 6. 检查重复预测一致性

```powershell
@'
import pandas as pd
a = pd.read_csv('../artifacts/pk_dry_run/sample_a.csv', encoding='utf-8-sig')
b = pd.read_csv('../artifacts/pk_dry_run/sample_b.csv', encoding='utf-8-sig')
assert a[['id', 'pred_label', 'confidence']].equals(
    b[['id', 'pred_label', 'confidence']]
)
print('REPEAT CHECK OK')
'@ | uv run python -
```

`latency_ms` 是真实测量，允许两次不同。

## 7. 样例答案自测（可选）

```powershell
uv run python scripts/evaluate_sample.py --topic 1 --answer ../data/sample_answer.csv --submissions final=../artifacts/pk_dry_run/sample_a.csv --out ../artifacts/pk_dry_run/sample_self_eval.json
```

参考答案只用于样例自测，不参与训练或调参。

## 8. 120 条压力演练（可选）

在 `code/` 下生成压力输入：

```powershell
@'
from pathlib import Path
import pandas as pd
root = Path('../artifacts/pk_dry_run')
root.mkdir(parents=True, exist_ok=True)
src = pd.read_csv('../data/sample_input.csv')
rows = [
    {'id': f'DRYRUN_{i+1:03d}', 'review': src.iloc[i % len(src)].review}
    for i in range(120)
]
pd.DataFrame(rows).to_csv(root / 'stress_input_120.csv', index=False)
'@ | uv run python -
```

再按第 4、5 节运行预测和格式检查，只替换输入、输出路径：

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
uv run python scripts/predict.py --topic 1 --input ../artifacts/pk_dry_run/stress_input_120.csv --output ../artifacts/pk_dry_run/stress_120_a.csv --batch_size 1 --device cuda
uv run python scripts/predict.py --topic 1 --input ../artifacts/pk_dry_run/stress_input_120.csv --output ../artifacts/pk_dry_run/stress_120_b.csv --batch_size 1 --device cuda
uv run python scripts/evaluate_sample.py --topic 1 --check-only --input ../artifacts/pk_dry_run/stress_input_120.csv --submissions a=../artifacts/pk_dry_run/stress_120_a.csv b=../artifacts/pk_dry_run/stress_120_b.csv
```

本次实测结果：

| 项目 | 结果 |
|---|---|
| 样例 10 条 | 两次 `PREDICT OK`，格式检查通过，重复预测一致 |
| 压力 120 条，batch=1 | 两次格式检查通过，重复预测一致 |
| 120 条平均耗时 | 17.10／17.42 ms（复跑 18.21／23.65 ms，随机器负载波动） |
| 120 条中位耗时 | 16.76／17.10 ms |
| 120 条 P95 | 19.07／18.79 ms |
| batch=2 | 标签一致率 100%，置信度最大差 0.0；总耗时约 16.57 ms/条 |
| 空评论、空白、NA 字样 | 均能处理；空评论数计入 `empty_review_fallback_count` |
| 重复 ID、空文件 | 按预期返回非零退出码 |

注意：batch=2 的 CSV 中每行记录的是所属批次总耗时，因此中位数看起来约为 batch=1 的两倍；它不代表单条真实耗时减半。正式计时口径未明确前，优先使用 batch=1。

## 9. 代码质量检查

在 `code/` 下执行：

```powershell
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ty check src tests
uv lock --check
```

本次结果为 **408 tests passed**，Ruff、ty 和锁文件检查均通过。

## 10. 正式 PK 前的最后检查

- [ ] 输入文件为 UTF-8 CSV，列名为 `id,review`
- [ ] ID 唯一，行数与输入一致
- [ ] 模型、基线、校准器和依赖均已在本地
- [ ] `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 下预测成功
- [ ] 输出四列和 meta 均通过格式检查
- [ ] 两次预测的 `id/pred_label/confidence` 一致
- [ ] 没有根据 test 或样例答案调参
- [ ] 保留模型、配置、依赖锁文件和本次日志

更完整的训练与复验说明见 [MANUAL_TESTING.md](MANUAL_TESTING.md)。
