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

上述 `final/` 命令用于记录冻结证据，重复执行会覆盖同名产物；日常复验请按 `MANUAL_TESTING.md` 使用独立输出目录。

模型首次由 `smoke_model.py` 或 `train_laya.py` 从指定 Hugging Face revision 下载，之后评测与预测默认离线。离线预测按课题一教师格式输出（固定 4 列 `id,pred_label,confidence,latency_ms`，同目录写 `<output>.meta.json`）：

```bash
uv run python scripts/predict.py --topic 1 \
  --input ../data/topic1/sample_input.csv \
  --output ../artifacts/topic1_sample/pred.csv \
  --batch_size 1 --device cuda
```

教师样例的格式校验与答案自测（Accuracy/Macro-F1/两类召回/ECE-15 与 category/difficulty 分层 Accuracy）：

```bash
uv run python scripts/evaluate_topic1_sample.py --topic 1 --check-only \
  --input ../data/topic1/sample_input.csv \
  --submissions my_team=../artifacts/topic1_sample/pred.csv

uv run python scripts/evaluate_topic1_sample.py --topic 1 \
  --answer ../data/topic1/sample_answer.csv \
  --submissions my_team=../artifacts/topic1_sample/pred.csv
```

`data/topic1/` 为教师样例（正式 PK 为同格式 120 条）；`sample_answer.csv` 仅用于样例自测，不参与训练或调参。

质量检查：

```bash
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ty check src tests
```

完整的手动复验步骤见 [MANUAL_TESTING.md](MANUAL_TESTING.md)。

## 最终冻结结果

最佳 Laya 为 `E_extended`：`head_lr=0.0005`、6 epochs、best epoch 6、negative loss weight 1.0、FP32、温度 1.235614。所有选择只使用 validation；test 在冻结后运行一次。C 候选的 BF16 对照没有稳定精度收益且更慢，因此未启用。

`artifacts/final/laya/` 是 `artifacts/runs/laya_targeted_candidates/E_extended/` 的逐字节副本；`MANUAL_TESTING.md` 中的训练命令用于在独立目录复现同配置，最终目录的来源以候选 runner 的 manifest 为准。

| 模型 | 划分 | Accuracy | Macro-F1 | ECE15 | 平均单条耗时 |
|---|---|---:|---:|---:|---:|
| TF-IDF(1,3) + Logistic C=4 | validation | 0.9125 | 0.8965 | 0.0721 | 0.437 ms（CPU） |
| Laya E_extended | validation | 0.9048 | 0.8902 | 0.0184 | 15.9 ms（GPU） |
| TF-IDF(1,3) + Logistic C=4 | test | 0.9111 | **0.8943** | 0.0656 | 0.450 ms（CPU） |
| Laya E_extended | test | 0.8892 | **0.8709** | **0.0188** | 14.8 ms（GPU） |

Laya 的 test Macro-F1 比优化基线低 0.0234，但 ECE 低 0.0468，概率校准明显更好；不得将其表述为主指标超过基线。这里比较的是已校准 Laya 与未额外校准的 TF-IDF，ECE 优势应结合这一口径理解。两种模型的硬件不同，耗时不作直接高低判断。

最终产物位于 `artifacts/final/laya/`、`artifacts/final/baseline/`、`artifacts/final/analysis_validation/` 和 `artifacts/final/figures/`。当前代码已通过 178 项测试、Ruff、ty、编码器训练前后指纹一致性检查和离线预测复跑一致性检查。

离线预测输出为课题一教师格式（`id,pred_label,confidence,latency_ms` + `<output>.meta.json`）。同一输入与配置复跑时 `id/pred_label/confidence` 逐行一致；`latency_ms` 与 meta 中的耗时字段是真实测量（含首条 CUDA 预热），跨复跑不逐字节复现，也不以固定 SHA-256 作为验收口径。
