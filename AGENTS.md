# AGENTS.md — 酒店评论情感判断

## 项目目标

完成中文酒店评论正向／负向二分类，输出预测类别及其概率。优化顺序固定为：**验证集 Macro-F1 → ECE → 单条耗时 → 工程证据**。现阶段只完成代码、训练、评测和离线预测；报告与 PPT 暂不开展。

## 固定约束

- 数据：`vendor/ChineseNlpCorpus/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv`，该文件即审核版。
- 环境：Python 3.13，`laya==0.4.12`；使用 uv 管理 `code/.venv`。
- 模型：`convaiinnovations/laya-multilingual`，revision 固定为 `1720e3e3357cfe1e281542e223f8273b0890ca34`。
- 训练：冻结编码器，只训练决策头；输入长度从 512 tokens、批大小从 1～2 开始，不自行调整。
- 推理：准备阶段可从 Hugging Face 下载；最终预测必须完全离线，不调用在线 API。
- 本机目标：Windows 11、RTX 5070 Ti Laptop 12 GB。先验证 FP32，再以同口径实验决定 BF16 是否启用。

实现模型功能时，以固定 revision 和 Laya 0.4.12 的实际接口为准，不套用更新版本的文档。

## 目录职责

- `code/src/hotel_sentiment/`：数据、基线、模型、校准、指标、预测和图表模块。
- `code/scripts/`：可复现的命令行入口；核心流程不得只存在于 Notebook。
- `code/tests/`：数据、指标、校准和模型的关键测试。
- `artifacts/`：划分、权重、日志、预测和图表等本地产物，不提交 Git。
- `data/topic1/`：教师发布的10条样例输入、答案、输出模板和元数据；正式PK输入为同格式120条。
- `plan/`：本地实施计划；需求或决策变化时同步更新。
- `references/`：课程要求原文，保持只读。
- `vendor/`：外部数据子模块，不直接修改其内容。

## 实验规则

- 原始数据保持只读；划分使用固定随机种子，保存样本 ID、审计结果和源文件 SHA-256。
- train 仅用于训练，validation 用于模型选择和概率校准，test 仅用于最终评价。
- 任何模型、阈值、校准器或语言分析规则都不得根据 test 或教师 Test_Set 调整。
- 基线与主模型共用划分和指标实现；统一报告 Accuracy、Macro-F1、两类召回率、15 等宽箱 ECE 和单条耗时。
- 每次实验保存配置、随机种子、训练损失、最佳检查点、逐条预测和运行环境。
- 单条耗时使用 batch=1，保留逐条明细；模型加载时间单列，GPU 计时包含同步。
- 教师输入 CSV 为 `id,review`，程序输出固定为 `id,pred_label,confidence,latency_ms`，并同时写出 `<output>.meta.json`；样例和自测入口见 `data/topic1/`。
- 否定、转折分析同时保留量化结果和真实失败案例，不用关键词计数代替结论。
- 图表必须由最终实验产物生成，禁止手工填写未经验证的指标。

## 开发方式

- 先完成真实端到端闭环，再做小范围对照实验；每个优化必须有验证集证据。
- 优先简单、可复现的实现。核心必做项验收前，不开展评价属性细分、ONNX、TensorRT、分布式或 Web 服务。
- 修改指标、校准或数据逻辑时，先补充能暴露该问题的测试，再修复。
- 依赖只加入当前流程实际使用的包；版本经本机冒烟测试后锁定。
- README 只记录已实际运行成功的安装和运行命令。

## 验证与提交

在 `code/` 下按改动范围运行：

```bash
uv run pytest -q
uv run ruff check .
uv run ty check src tests
```

模型改动还需验证：指定 revision 加载、编码器冻结、训练保存／加载、校准和断网预测。输出文件需检查行数、ID、标签集合及概率范围。

采用小步 atomic commit，每个提交只包含一类目的；提交前检查实际文件清单和 `git diff --check`。权重、数据缓存、虚拟环境和临时产物留在 `artifacts/` 或已忽略目录，不提交凭据。
