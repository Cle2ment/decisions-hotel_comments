# 可视化工作台使用说明

本页面用于结果分析、错误诊断与离线 PK 预测。正式模型、校准和阈值保持封版不变；UI 只是现有预测入口的展示与操作层。

## 启动

在仓库根目录分别打开两个 PowerShell 窗口：

```powershell
# 窗口 1：启动常驻推理服务（只监听本机回环）
Set-Location code
uv run python src/inference_service.py --device cuda --cuda-graph

# 窗口 2：启动界面与代理 API
Set-Location code
uv run python ../visualization/server.py
```

也可以使用一键启动脚本（会分别打开两个服务窗口，并在服务就绪后打开浏览器）：

```powershell
pwsh -NoProfile -File code/scripts/start_visualization.ps1
```

浏览器打开 `http://127.0.0.1:8765`。推理服务默认监听 `127.0.0.1:8766`，界面服务监听 `127.0.0.1:8765`。两个服务都不应对外网开放。

首次启动时，推理服务完成一次模型加载与预热；之后 UI 和 CLI 复用同一个模型实例。`--cuda-graph` 启用已验收的分桶捕获加速，不加该参数时保持 eager 行为。性能验收与不采用路线见 [PERFORMANCE_RESULTS.md](PERFORMANCE_RESULTS.md)。

## 页面操作

- **核心指标**：查看 Accuracy、Macro-F1、两类召回、ECE 和耗时。
- **预测明细**：搜索、筛选、排序、分页，点击行查看完整评论和概率。
- **诊断图表**：混淆矩阵、可靠性图、风险—覆盖曲线。
- **域外诊断**：MAiDE 等独立诊断结果，不与主结果混排。
- **PK 运行**：拖入或选择 CSV，选择样例演练或正式运行；正式运行需二次确认。
- **数据血缘**：模型 revision、冻结状态、数据哈希、运行配置与实验记录。

每次运行都会创建 `artifacts/ui_runs/<run_id>/`，保存输入副本、预测 CSV、meta 和运行记录，不覆盖原文件。页面可下载这些原始产物。

## CLI 客户端

在推理服务启动后，可绕过浏览器，直接调用同一个常驻服务：

```powershell
Set-Location code
uv run python scripts/predict_remote.py --input ../data/sample_input.csv --mode sample
```

`mode` 可选 `sample` 或 `formal`。CLI 与 UI 使用相同的服务、预测逻辑和输出结构。

现有单次冷启动入口仍保留，用于对照：

```powershell
uv run python scripts/predict.py --topic 1 --input ../data/sample_input.csv --output ../artifacts/ui_acceptance/cold.csv --batch_size 1 --device cuda
```

## 计时口径

- **服务启动耗时**：常驻服务启动到模型加载与预热完成，单独记录。
- **运行耗时**：每次输入的推理、格式校验和总墙钟，单独记录。
- **模型复用**：meta 明确写入 `model_reused=true`，不使用未解释的 `model_load_sec=0` 伪装提速。
- 页面中的浏览器等待时间只作状态显示，模型耗时以 worker 实测值为准。

## 前端构建（仅开发/PK 前需要）

```powershell
Set-Location visualization
npm install
npm run typecheck
npm run check
npm run build
```

- TypeScript 严格模式检查；
- `npm run check` 执行真实 worker 结构与旧字段形状的归一化自检；
- `npm run build` 用 esbuild 生成 `visualization/static/app.js`。

正式运行时只使用预构建产物，**不执行 npm、不联网、不构建**。TypeScript 源码在 `visualization/src/`，构建产物不要手工编辑。

## 已完成的验收

- 全量测试：**505 passed**；`ruff check .` 与 `ty check src tests` 均通过。
- UI 与 CLI 同输入各运行 3 次，`id/pred_label/confidence` 逐行一致。
- median `avg_inference_ms`：UI 20.26 ms、CLI 19.49 ms，差异 **3.95%**（低于 10% 验收线）。
- UI 代理上传、轮询、状态返回和三种产物下载均通过。
- 浏览器实际渲染与样例运行通过，页面正确显示 `model_reused=是（常驻服务已加载模型）`。
- TypeScript `typecheck`、归一化自检和 esbuild 构建均通过。

调试只用样例或压力输入，不用正式测试集调整界面或模型。
