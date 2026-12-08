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

具体安装与运行命令将在端到端流程验证后补充，避免提供未经验证的步骤。
