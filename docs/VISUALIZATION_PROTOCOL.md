# 可视化工作台实施协议

## 范围

交付一个本地浏览器工作台，兼具结果分析与正式预测操作。正式 PK 仍使用当前封版模型，不改变任何模型、校准、阈值或预测逻辑。

- 浅色中文数据报告风格：核心指标、预测明细、错误案例、混淆矩阵、可靠性图、风险—覆盖、数据与实验血缘。
- 支持拖入或选择 CSV、样例演练与正式运行、单任务锁、独立运行目录、真实计时、CSV 与 meta 下载。
- 主结果使用内部留出集；官方样例和 MAiDE 只作独立域外诊断。

## 架构

- `visualization/server.py`：FastAPI 界面与代理服务，仅监听 `127.0.0.1:8765`，不加载模型。
- `code/src/inference_service.py`：独立常驻推理服务，仅监听 `127.0.0.1:8766`，启动时加载并预热一次模型，单任务锁。
- `code/scripts/predict_remote.py`：CLI 客户端，与 UI 调用同一推理服务。
- `code/scripts/predict.py`：现有单次冷启动入口，保留用于对照。
- 预测核心允许传入预加载 agent；默认 CLI 行为必须逐位不变。
- 前端使用 TypeScript 源码与 esbuild 提前构建，FastAPI 只托管生成的静态 JavaScript；构建与类型检查均在开发/PK 前完成，正式运行不执行 npm、不联网。
- 浏览器用 FileReader 读取 CSV，JSON 上传；每次运行写入 `artifacts/ui_runs/<run_id>/`，保存输入副本及 SHA-256，不覆盖原文件。

## 计时

- **服务启动耗时**：常驻服务启动到模型加载与预热完成，单独记录。
- **运行耗时**：每次输入的推理、格式校验与总墙钟，单独记录；常驻复用必须明确 `model_reused=true`，不得用未解释的 `model_load_sec=0` 制造提速。
- 页面只使用 worker 实测的 latency/meta 作为模型耗时，浏览器经过时间只作状态展示。
- 运行期间禁止第二个任务，结果图表在完成后再渲染。

## 界面 API 约定

- `GET /api/overview`：最终指标与 meta。
- `GET /api/predictions`：逐条预测，支持筛选、搜索和排序。
- `GET /api/analysis`：混淆矩阵、可靠性、风险—覆盖与切片分析。
- `GET /api/provenance`：数据、模型、配置与哈希血缘。
- `POST /api/runs`：上传 `{filename, content, mode}`，返回 run_id；`mode` 为 `sample` 或 `formal`。
- `GET /api/runs/{run_id}`：状态、计时、摘要、错误日志与产物路径。
- `GET /api/runs/{run_id}/download?kind=csv|meta|input`：下载原始产物。

## 验收

- 前端 TypeScript 严格类型检查与 esbuild 构建通过；构建产物已生成并纳入封版，正式 PK 不再执行构建。
- UI 与 CLI 同一输入各运行 3 次，`id/pred_label/confidence` 逐行一致，输出四列和 meta 结构一致。
- 三次 median `avg_inference_ms` 差异不超过 10%，并报告 P95，不据此调整模型。
- 输出目录自动创建；错误输入有明确失败信息；下载文件与 worker 原始产物一致。
- 调试只用样例或 120 条压力输入，不用正式测试集调界面或模型。
