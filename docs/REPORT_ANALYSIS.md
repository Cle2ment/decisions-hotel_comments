# 报告统计与图表分析（REPORT_ANALYSIS）

本文概括最终报告所依据的全部统计数字，并说明报告图表的 nature-figure QA 流程。
所有数字均由脚本直接生成，与 `artifacts/report_assets/stats/report_stats.json`、
`artifacts/report_assets/stats/*.csv` 及
`artifacts/report_assets/mechanism/mechanism_summary.json` 完全一致；
本文不手工填写任何未经验证的指标。

- 数据与口径：test n = 776（正类 532 / 负类 244），只读最终保存的预测文件，
  不训练、不修改模型；test 输入不参与任何阈值、校准或语言规则调整。
- 随机性：bootstrap 与 OOF 校准固定 seed = 42，n_boot = 2000；
  重跑 `build_report_stats.py` 后 `report_stats.json` 与既有产物逐字节一致（确定性已验证）。
- 模型：`fusion` = 最终融合版（Laya + baseline 特征融合 + direction 校准）、
  `laya_j` = 纯 Laya、`baseline` = TF-IDF + Logistic。

## 1. 配对统计与显著性

三模型共用同一批 2000 次重采样索引（配对设计）；Accuracy 与两类召回用 Wilson 95% CI，
Macro-F1 为配对 bootstrap 百分位区间。

| 模型 | Accuracy [Wilson 95% CI] | Macro-F1 [bootstrap 95% CI] | 负类召回 [CI] | 正类召回 [CI] |
|---|---|---|---|---|
| fusion | 0.9149 [0.8932, 0.9326] | 0.8988 [0.8753, 0.9211] | 0.8197 [0.7666, 0.8628]（n=244） | 0.9586 [0.9382, 0.9725]（n=532） |
| laya_j | 0.8930 [0.8693, 0.9129] | 0.8741 [0.8482, 0.8977] | 0.8033 [0.7489, 0.8483]（n=244） | 0.9342 [0.9099, 0.9523]（n=532） |
| baseline | 0.9111 [0.8890, 0.9291] | 0.8943 [0.8703, 0.9178] | 0.8156 [0.7622, 0.8592]（n=244） | 0.9549 [0.9338, 0.9695]（n=532） |

Macro-F1 两两差值（同一批重采样索引的配对差）：

| 比较 | Δ 点估计 | 95% CI | 含 0？ | P(Δ>0) / P(Δ<0) |
|---|---|---|---|---|
| fusion − laya_j | +0.0247 | [0.0011, 0.0475] | 否（显著为正） | 0.9785 / 0.0215 |
| fusion − baseline | +0.0045 | [−0.0050, 0.0138] | 是 | 0.8075 / 0.1800 |
| laya_j − baseline | −0.0202 | [−0.0454, 0.0047] | 是 | 0.0525 / 0.9465 |

结论口径（与 `significance_note` 一致）：仅 fusion − laya_j 的配对 bootstrap 95% CI
不含 0；其余两两比较均包含 0。**除 fusion 相对纯 Laya 的 Macro-F1 差异外，
报告不得写任何"显著优势"。**

## 2. ECE 口径（15 等宽箱，置信度 = max(p, 1−p)）

| 口径 | n | ECE |
|---|---|---|
| validation 原始融合 p_fixed | 777 | 0.0277 |
| validation 折外（5 折分层 OOF，seed=42）direction 校准 | 777 | 0.0227（零翻转保持） |
| final 模型 validation（in-sample，校准器拟合集自身） | 777 | 6.6e-07 |
| final 模型 test | 776 | 0.0162 |

关键点：final 的 direction isotonic 校准器以 validation 自身为拟合数据，
in-sample ECE ≈ 6.6e-07 是拟合值，**不能作为泛化证据**；折外 OOF（0.0227）与
test（0.0162）才是对未见数据校准水平的诚实估计。

test 概率指标（15 箱 ECE）：

| 模型 | Brier | NLL | ECE |
|---|---|---|---|
| fusion | 0.0675 | 0.2545 | 0.0162 |
| laya_j | 0.0779 | 0.2519 | 0.0191 |
| baseline | 0.0742 | 0.2576 | 0.0656 |

## 3. 风险—覆盖（final test，按 confidence 降序）

随机拒答常数基线 = 全量 Accuracy = 0.9149（错误率 0.0851）。

| 覆盖 | k | Accuracy [bootstrap 95% CI] | 错误率 | FP / FN |
|---|---|---|---|---|
| 1.00（全量） | 776 | 0.9149 [0.8956, 0.9356] | 0.0851 | 44 / 22 |
| 0.90 | 698 | 0.9341 [0.9155, 0.9527] | 0.0659 | 37 / 9 |
| 0.80 | 621 | 0.9597 [0.9436, 0.9742] | 0.0403 | 16 / 9 |
| 0.70 | 543 | 0.9742 [0.9595, 0.9871] | 0.0258 | 10 / 4 |
| 0.60 | 466 | 0.9893 [0.9785, 0.9979] | 0.0107 | 5 / 0 |

- 置信度降序覆盖在每一档都优于随机拒答基线；coverage 0.65 起正类召回达到 1.0。
- 错误率恒等于 1 − Accuracy（同一定义），因此风险—覆盖图不再用第二根 y 轴
  重复编码该曲线，关键数值并入图例（见第 7 节 QA）。
- 全量 ECE 0.0162，同规模随机子集的期望 ECE（Monte Carlo 均值）为
  0.0205–0.0230（coverage 1.00→0.60），详见 `risk_coverage.csv`。

## 4. 类别先验情景（test 混淆矩阵重加权，非重新预测）

经验正类先验 = 0.6856（532/776）。召回率只依赖真实类内比例，不随先验改变；
Accuracy 与 Macro-F1 随先验变化如下（经验先验处为原始未重加权值）：

| 目标正类先验 | fusion Acc / F1 | laya_j Acc / F1 | baseline Acc / F1 |
|---|---|---|---|
| 0.50（50:50） | 0.8892 / 0.8886 | 0.8687 / 0.8682 | 0.8852 / 0.8847 |
| 0.60（60:40） | 0.9031 / 0.8967 | 0.8818 / 0.8747 | 0.8992 / 0.8926 |
| 0.6856（经验先验） | 0.9149 / 0.8988 | 0.8930 / 0.8741 | 0.9111 / 0.8943 |
| 0.70（70:30） | 0.9170 / 0.8986 | 0.8949 / 0.8733 | 0.9131 / 0.8941 |

- 三模型排序在 50/50–70/30 全部情景下保持 fusion > baseline > laya_j
  （先验 0.7 时 fusion 与 baseline 的 Accuracy 差距收窄到 0.0039）。
- 两类召回在所有情景恒定：fusion 负类 0.8197、正类 0.9586。

## 5. 120 条评测的样本量敏感性分析

从 776 条 test 有放回抽 120 条 × 2000 次（三模型共用同一批索引，配对）：

| 量 | 点估计 | 120 条模拟的中央 95% 区间 | 含 0？ |
|---|---|---|---|
| fusion Macro-F1 | 0.8988 | [0.8351, 0.9528] | — |
| laya_j Macro-F1 | 0.8741 | [0.8018, 0.9311] | — |
| baseline Macro-F1 | 0.8943 | [0.8264, 0.9500] | — |
| Δ fusion − laya_j | +0.0247 | [−0.0326, 0.0823] | 是（P(Δ>0)=0.7815，P(Δ=0)=0.0225） |
| Δ fusion − baseline | +0.0045 | [−0.0207, 0.0316] | 是（P(Δ>0)=0.4670，P(Δ=0)=0.3050） |

在这批内部留出数据的重采样模拟中，两组配对差值的中央 95% 区间均跨过 0。
这些区间描述 120 条评测时结果可能有多大波动；没有设定目标统计功效，
也未计算最小可检测差异。不能据此判断正式评测的成绩或模型优劣。

## 6. 假阳性错误机制（描述性 clause occlusion，只读分析）

对象：final 融合模型 test 上全部 44 个假阳性（label=0 且 prediction=1），
逐条构造确定性文本变体并以生产同口径推理复测（CUDA、FP32、双顺序
`average_current_reversed`、batch=1、阈值 0.5）。复现复核：44/44 条复测
prediction 与记录一致，最大 |Δprob| = 0.0（容差 1e-4）。

变体覆盖率：28/44 可构造最强正向分句，19/44 存在转折后末段
（两者皆有 14，皆无 11）；N/A 案例不进入对应指标的分子与分母。

| 关键指标 | 数值 | 命中 | 适用 | N/A | 平均 Δprob |
|---|---|---|---|---|---|
| 删肯定句翻负率 | 28.6% | 8 | 28 | 16 | −0.1465 |
| 仅留肯定句仍正率 | 100.0% | 28 | 28 | 16 | +0.1331 |
| 删转折末段翻负率 | 26.3% | 5 | 19 | 25 | −0.1064 |
| 仅留末段翻负率 | 10.5% | 2 | 19 | 25 | +0.0104 |

- 删除最强正向分句后 28.6% 的适用案例翻为正确负类；只保留该分句时
  100% 仍被判正——说明正向分句是该批假阳性的主导线索。
- 删除转折后末段使 26.3% 翻负，而只留末段仅 10.5% 翻负——转折结构
  有贡献但弱于正向分句线索。
- 边界：线索词与分句规则是透明启发式（非人工金标），结论仅描述这批
  44 个假阳性在这些变体下的行为，不构成因果结论，不外推为普遍规律，
  也不用于调整模型或阈值。

## 7. 报告图表与 nature-figure QA

绘图后端固定为 Python/matplotlib（backend 偏好已持久化为 python），
不使用 React/ECharts/R。样式集中在 `code/src/visualization.py` 的
"报告图统一样式"区块（白底、低饱和调色板、统一字号层级、PNG 600 dpi +
PDF（fonttype 42 可编辑文本）双格式导出、面板标签与 1.5 pt 对齐 gate），
`build_report_stats.py` 与 `analyze_error_mechanism.py` 经导入生效。

图与证据角色：

| 图 | 面板 | 回答的问题 | 关键证据 |
|---|---|---|---|
| `fig_reliability` | a final test 融合可靠性（15 箱，n=776） | test 概率校准水平如何？ | ECE 0.0162，缺口条 = \|acc−conf\| |
| | b validation 原始 vs 折外校准 | in-sample ECE≈0 能否当泛化证据？ | raw 0.0277 → OOF 0.0227，in-sample 6.6e-07 为拟合值（图例标题警示） |
| `fig_risk_coverage` | 单面板 | 置信度拒答是否优于随机拒答？ | 全部覆盖档 Accuracy ≥ 基线 0.9149；0.60 覆盖时 0.9893（CI 带 = bootstrap 95%） |
| `fig_prior_sensitivity` | a 加权 Accuracy；b 加权 Macro-F1 | 模型排序对先验是否稳健？ | 50/50–70/30 排序不变；虚线 = 经验先验 0.686 |
| `mechanism_summary` | a 四个关键比率；b/c 逐案例哑铃图 | 假阳性由什么驱动？ | 仅留正向分句仍正率 100%；删正向分句翻负 28.6%；0.5 判定阈值虚线 |

本次按 nature-figure 原则做的呈现修正（统计定义、数据与指标均未改动）：

1. 风险—覆盖图移除了第二 y 轴的"错误率"曲线——它恒等于 1 − Accuracy，
   与 Accuracy 曲线互为镜像、无新增信息；错误率关键数值并入面板下方图例。
2. 两根 y 轴量程原先（0.5–1.0 / 0–0.5）远大于数据范围，已改为贴合数据的
   刻度（Accuracy 0.885–1.005 等），消除大面积空白。
3. 所有图例与 ECE 注释移出坐标区（面板下方共享图例 / 图例标题）：
   轴内无边框文字会被浅色网格线几何穿过（collision audit 的 text-stroke FAIL）。
4. 可靠性图对角线只绘制到可见范围 [0.45, 1.02]：数据坐标 (0,0)→(1,1) 的
   未裁剪 PDF 几何越出坐标区，会与面板下方图例包围盒相交（text-stroke 误报）。
5. 先验敏感性图改为共享图例（含"test 经验先验 0.686"虚线条目），删除轴内
   旋转标注；情景说明并入图例标题（constrained layout 下 suptitle 与
   outside 图例重叠）。
6. 机制汇总图：四个关键比率条按变体配色（与哑铃图一致），注释单行化并
   保留分母；逐案例标签从 5 pt 提到 6.5 pt 且只在左面板显示；两面板共用
   底部图例（5 个变体条目 + 判定阈值）；同一面板内变体用圆/方标记双重编码，
   避免红/绿成为唯一区分通道；压缩了原先的大块空白。

QA 管线结果（全部产物在 `artifacts/report_assets/qa/`）：

| 检查 | 工具 | 结果 |
|---|---|---|
| 源码静态预检 | `validate_figure.py`（visualization.py / build_report_stats.py / analyze_error_mechanism.py） | 0 FAIL，verdict READY FOR VISUAL QA |
| 多面板对齐 gate（渲染时，1.5 pt 容差） | `audit_panel_alignment.require_matplotlib_panel_alignment`（导出前强制执行，strict） | fig_reliability PASS、fig_prior_sensitivity PASS、mechanism_summary PASS；fig_risk_coverage 单面板 NOT APPLICABLE；JSON+overlay SVG 已存档 |
| PDF 字形下限（≥5 pt） | `audit_pdf_text.py --min-pt 5` | 4/4 PASS，0 间距问题 |
| 渲染碰撞审计（PyMuPDF 几何） | `audit_figure_collisions.py` | 4/4 PASS，0 FAIL / 0 WARN |
| 最终尺寸逐面板目检 | 人工（本轮代理） | 通过：层级、图例无遮挡、无标签越界/重叠 |

WARN 复核记录（validate_figure.py，均已确认可接受）：

- `EXPORT-RASTER`（无 TIFF）：本仓库图表为课程报告资产，交付 PNG+PDF，
  TIFF 属期刊投稿栅格要求，不需要。
- `FINAL-WIDTH`（243.8 mm / 325.1 mm ≠ 89/183 mm）：图表面向报告文档
  全宽排版，非期刊单/双栏尺寸。
- `DEMO-DATA`（build_report_stats.py 检出 `np.random.default_rng`）：
  这是固定 seed 的配对 bootstrap 本体，非模拟演示数据。
- `LEGEND-LABEL-CASE` / `FONT-SIZE`：CJK 开头的图例（如"完美校准 y=x"）
  无法满足西文首字母大写启发式；显式字号集中在共享样式常量中，
  实际渲染字号 ≥6.5 pt 并经 PDF 字形审计与目检确认。

审计文件说明：`*.alignment.json/.svg` 为渲染时对齐审计及 overlay；
`*.collision-audit.json` 为最终 PDF 的碰撞审计。碰撞审计仅在存在发现时
才写 `*.collision-audit.pdf` overlay，全部 PASS 故无 overlay PDF（工具行为，
非缺漏）。

## 8. 复现命令

```bash
# 统计 JSON/CSV + 三张图（PNG 600 dpi + PDF；确定性：seed=42）
uv run python scripts/build_report_stats.py

# 机制汇总图重绘（不加载模型，只重绘 PNG+PDF；数字来自既有 JSON）
uv run python scripts/analyze_error_mechanism.py --figure-only

# 机制分析全量重跑（需要 GPU 与本地模型快照）
uv run python scripts/analyze_error_mechanism.py --device cuda
```

验证（在 `code/` 下）：

```bash
uv run pytest -q          # 621 passed, 2 skipped
uv run ruff check .       # All checks passed
uv run ty check src tests # All checks passed
```

产物清单：`artifacts/report_assets/stats/`（JSON + 7 张 CSV + 3×PNG/PDF）、
`artifacts/report_assets/mechanism/`（summary JSON + cases JSON/CSV +
PNG/PDF + README）、`artifacts/report_assets/qa/`（4 份对齐 JSON + 3 份
overlay SVG + 4 份碰撞审计 JSON）。以上均为本地产物，不提交 Git。
