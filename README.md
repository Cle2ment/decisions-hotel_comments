# 酒店评论情感判断

基于课程指定的 Laya-Multilingual，对中文酒店评论进行正向／负向二分类，并输出预测类别及置信度。

## 固定约束

- 数据：`vendor/ChineseNlpCorpus` 中的 ChnSentiCorp_htl_all 审核版。
- 环境：Python 3.13，`laya==0.4.12`。
- 模型：`convaiinnovations/laya-multilingual`，revision `1720e3e3357cfe1e281542e223f8273b0890ca34`。
- 训练：冻结编码器，仅训练决策头；输入长度 512，批大小从 1～2 开始。
- 评价：以 Macro-F1 为主，兼顾 Accuracy、两类召回率、15 箱 ECE 和单条耗时。
- 推理：本地离线运行，不调用在线 API。

## 目录

- `code/`：可复现的数据处理、训练、校准、评测和预测代码。
- `artifacts/`：本地数据划分、模型、日志、预测和图表，不纳入 Git。
- `report/`：报告源文件及图表说明。
- `plan/`：本地实施计划，不纳入 Git。
- `vendor/`：数据来源子模块。

## 已验证的运行方式

在本机 Windows + RTX 5070 Ti 环境，从仓库根目录执行：

```bash
cd code
uv sync --locked
uv run python scripts/prepare_data.py --input ../vendor/ChineseNlpCorpus/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv --output-dir ../artifacts/data
uv run python scripts/run_baseline.py --data-dir ../artifacts/data --output-dir ../artifacts/baseline
uv run python scripts/smoke_model.py --device cuda
uv run python scripts/train_laya.py --device cuda
uv run python scripts/evaluate_laya.py --device cuda
uv run python scripts/generate_figures.py
```

模型首次由 `smoke_model.py` 或 `train_laya.py` 从指定 Hugging Face revision 下载，之后评测与预测默认离线。离线预测示例：

```bash
uv run python scripts/predict.py --input ../artifacts/runs/pass1/predict_input_sample.csv --output ../artifacts/runs/pass1/predict_output_sample.csv --device cuda
```

质量检查：

```bash
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ty check src tests
```

完整的手动复验步骤见 [MANUAL_TESTING.md](MANUAL_TESTING.md)。

## Pass 1 基线结果

以下为首次端到端实现，不是最终调优结果。后续实验只用 validation 选择模型，test 用于冻结后的评价。

| 模型 | 划分 | Accuracy | Macro-F1 | ECE15 | 平均单条耗时 |
|---|---|---:|---:|---:|---:|
| TF-IDF + Logistic | validation | 0.8983 | 0.8779 | 0.1095 | 0.316 ms（CPU） |
| Laya 原生决策头 | validation | 0.8790 | 0.8583 | 0.0120 | 15.5 ms（GPU） |
| TF-IDF + Logistic | test | 0.8982 | 0.8756 | 0.1011 | 0.310 ms（CPU） |
| Laya 原生决策头 | test | 0.8763 | 0.8556 | 0.0248 | 14.5 ms（GPU） |

两种模型的运行硬件不同，耗时不作直接高低判断。Pass 1 已通过 35 项测试、Ruff、ty、编码器训练前后指纹一致性检查和离线预测逐字节复跑检查。
