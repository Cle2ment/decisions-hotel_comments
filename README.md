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
- `data/`：10 条样例输入、参考答案、输出模板和元数据；正式评测输入为同格式 120 条。
- `plan/`：本地实施计划，不纳入 Git。
- `vendor/`：数据来源子模块。

## 已验证的运行方式

在本机 Windows + RTX 5070 Ti 环境，从仓库根目录执行：

```bash
cd code
uv sync --locked
uv run python scripts/prepare_data.py --input ../vendor/ChineseNlpCorpus/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv --output-dir ../artifacts/data
uv run python scripts/run_baseline.py --data-dir ../artifacts/data --output-dir ../artifacts/final/baseline --ngram-range 1 3 --C 4.0
uv run python scripts/smoke_model.py --device cuda
uv run python scripts/evaluate_laya.py --run-dir ../artifacts/final/laya --out ../artifacts/final/laya/evaluation --splits validation test --device cuda
uv run python scripts/generate_figures.py --run-dir ../artifacts/final/laya --baseline-dir ../artifacts/final/baseline --output-dir ../artifacts/final/figures --split test
```

上述 `final/` 命令用于记录冻结证据，重复执行会覆盖同名产物；日常复验请按 `docs/MANUAL_TESTING.md` 使用独立输出目录。

模型首次由 `smoke_model.py` 或 `train_laya.py` 从指定 Hugging Face revision 下载，之后评测与预测默认离线。离线预测按课题一提交格式输出（固定 4 列 `id,pred_label,confidence,latency_ms`，同目录写 `<output>.meta.json`）：

```bash
uv run python scripts/predict.py --topic 1 \
  --input ../data/sample_input.csv \
  --output ../artifacts/sample/pred.csv \
  --batch_size 1 --device cuda
```

样例的格式校验与答案自测（Accuracy/Macro-F1/两类召回/ECE-15 与 category/difficulty 分层 Accuracy）：

```bash
uv run python scripts/evaluate_sample.py --topic 1 --check-only \
  --input ../data/sample_input.csv \
  --submissions my_team=../artifacts/sample/pred.csv

uv run python scripts/evaluate_sample.py --topic 1 \
  --answer ../data/sample_answer.csv \
  --submissions my_team=../artifacts/sample/pred.csv
```

`data/` 为 10 条样例（正式评测输入为同格式 120 条）；`sample_answer.csv` 仅用于样例自测，不参与训练或调参。

质量检查：

```bash
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ty check src tests
```

完整的训练与复验步骤见 [docs/MANUAL_TESTING.md](docs/MANUAL_TESTING.md)，正式 PK 演练见 [docs/PK_RUNBOOK.md](docs/PK_RUNBOOK.md)。本机 120 条压力演练的 batch=1 平均耗时为 17.10～17.42 ms，格式与重复预测检查均通过。优化尝试与负结果汇总见 [docs/OPTIMIZATION_REVIEW.md](docs/OPTIMIZATION_REVIEW.md)。本地可视化分析与 PK 工作台的使用方式见 [docs/VISUALIZATION.md](docs/VISUALIZATION.md)。

## 最终冻结结果

最终模型为 `J_rotation6 + confidence_fallback + direction-preserving isotonic`：训练时随机轮换选项顺序，推理时合并为一次 batch=2 前向并平均两种顺序的概率。当 Laya 置信度低于 0.9 时，由已冻结的 TF-IDF Logistic 决策头提供预测；其余样本使用 Laya。决策阈值保持默认 0.5，双顺序联合校准温度为 1.071359。最后只校准预测类别的置信度并强制不低于 0.5，因此预测标签不会被校准改变。模型选择与校准器拟合仅使用 train/validation；内部 test 用于最终评估，正式 PK 前不再以 test 调参。BF16 与 TF32 均未采用。

`artifacts/final/laya/` 来自 `artifacts/runs/deep_optimization/fusion_candidate/`。原 E_extended 和未融合 J 分别保存在 `artifacts/final/laya_previous/` 与 `artifacts/final/laya_j/`。其他 seed 的结果仍有波动，最终按 validation Macro-F1 选择，未采用不稳定的阈值微调。

| 模型 | 划分 | Accuracy | Macro-F1 | ECE15 | 平均单条耗时 |
|---|---|---:|---:|---:|---:|
| TF-IDF(1,3) + Logistic C=4 | validation | 0.9125 | 0.8965 | 0.0721 | 0.437 ms（CPU） |
| Laya + confidence fallback（校准前） | validation | 0.9228 | 0.9089 | 0.0277 | 19.1 ms（GPU） |
| Laya + direction-preserving isotonic（校准折外验证） | validation OOF | 0.9228 | 0.9089 | 0.0227 | — |
| TF-IDF(1,3) + Logistic C=4 | test | 0.9111 | 0.8943 | 0.0656 | 0.450 ms（CPU） |
| Laya + confidence fallback + direction-preserving isotonic | test | 0.9149 | **0.8988** | **0.0162** | 18.9 ms（GPU） |

最终模型的 test Macro-F1 比优化基线高 0.0045，比未融合 J 高 0.0247，比旧 E_extended 高 0.0279；ECE 比基线低 0.0494，并低于目标 0.0191。合并前向使平均耗时由 31.0 ms 降至 18.9 ms，降低约 39%。两种模型的硬件不同，耗时不作直接高低判断。

最终产物位于 `artifacts/final/laya/`、`artifacts/final/baseline/`、`artifacts/final/analysis_validation/` 和 `artifacts/final/figures/`。当前代码已通过 408 项测试、Ruff、ty、编码器训练前后指纹一致性检查和离线预测复跑一致性检查。

离线预测输出为课题一提交格式（`id,pred_label,confidence,latency_ms` + `<output>.meta.json`）。同一输入与配置复跑时 `id/pred_label/confidence` 逐行一致；`latency_ms` 与 meta 中的耗时字段是真实测量（含首条 CUDA 预热），跨复跑不逐字节复现，也不以固定 SHA-256 作为验收口径。
