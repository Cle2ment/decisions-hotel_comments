# 性能优化与重构结果

本阶段按 `docs/PERFORMANCE_PROTOCOL.md` 完成路线 A、前端增量及路线 B 限时验证。最终只采纳路线 A，路线 B 未通过验收，不整合。

## 路线 A：CUDA Graph 分桶（采纳）

实现：`code/src/cuda_graph.py`、`predict.py` 的可选 replay 入口、常驻服务的 `--cuda-graph` 启动参数。默认冷启动行为不变；捕获失败、N≠2 或超出桶范围时回退 eager。

验收（120 条、3 轮同进程配对）：

- `max|Δp| = 0.0`，120 行标签与 confidence 逐位一致；eager 回退批次为 0。
- forward 中位耗时：**23.93 → 9.30 ms（-61.2%）**；P95：**36.15 → 10.46 ms（-71.1%）**。
- row_total（batch=2 墙钟）：eager 1.42/1.06/1.19s → graph 0.65/0.62/0.62s，约 **-45%～-56%**。
- 启动捕获：0.53–0.72s，逐桶记录；首次请求不触发捕获。
- 全量回归：**527 passed**；Ruff 与 ty 全部通过。

实现过程中修复了短批次 pad 区未整块覆写的问题，并加入回归测试，防止上一批 token 残留导致静默错误。

## 路线 B：TileLang fast path（不采纳）

在独立实验环境验证，未修改生产依赖或代码。Windows + sm_120 的内核编译与运行成功，FP16 加速明显：

- validation：P95 29.78 → 9.53 ms（-68.0%）；
- 内部留出集：P95 29.56 → 9.05 ms（-69.4%）；
- 三个数据集的 pred_label 与 Macro-F1 均未改变。

但最终融合概率差超过协议阈值：

- validation `max|Δp| = 0.0190`（要求 ≤0.01）；
- test `max|Δp| = 0.0107`（要求 ≤0.01）。

诊断显示：fast path 原始概率差均 ≤0.01，放大来自 direction_isotonic 的阶梯边界，而非 fast path 数值错误。按协议任一指标不达标即停止，**回退路线 A，不整合 TileLang**。实验环境与临时缓存已清理，仅保留结果 JSON 作为证据（`artifacts/performance/tilelang_no_go.json`、`tilelang_diag_summary.json`）。

## 前端增量（完成）

- 风险—覆盖：随机拒答基线、曲线下阴影、工作点缺失说明、悬停保留/拒答数；
- FN/FP 置信度分布、语言机制分组、长度分箱、可靠性 gap 着色；
- 混淆矩阵与切片点击后联动预测表筛选；
- 运行历史与最近三次成功运行的耗时对比；
- SVG 导出 2× PNG、打印/PDF 样式；
- 修复 `external_diagnostic` 的真实结构映射与可靠性分箱字段别名。

TypeScript 严格检查、归一化自检和 esbuild 构建均通过，预构建产物约 200 KB，正式运行不需要 npm 或联网。

## 封版决定

- 正式推理采用 **路线 A（CUDA Graph 分桶）**，保留封版模型与全部预测口径；
- 不整合 TileLang，不重开模型训练或新数据路线；
- 后续只进行运行稳定性、报告和答辩材料维护，不根据微小指标波动继续调参。
