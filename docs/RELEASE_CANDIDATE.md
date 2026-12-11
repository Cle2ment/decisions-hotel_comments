# v0.1.0-rc1 发布候选

本候选将可视化工作台、常驻推理服务和 CUDA Graph 加速整合到 master。封版模型、校准、阈值和数据划分不变。后续候选版本统一采用 `v<MAJOR>.<MINOR>.<PATCH>-rc<N>` 命名。

## 包含内容

- 常驻推理服务与 CLI 客户端，启动时加载并预热一次模型；
- 中文结果分析与 PK 工作台，支持上传、运行、筛选、图表、历史与导出；
- CUDA Graph 分桶加速，输出与 eager 逐位一致；
- TypeScript + esbuild 预构建前端，正式运行不需要 npm 或联网；
- 完整启动、验收和性能结果文档。

## 整合验收

- Python 全量测试：**527 passed**；
- `ruff check .`、`ty check src tests`、`uv lock --check` 全部通过；
- TypeScript `typecheck`、归一化自检和 esbuild 构建通过；
- 文档本地链接检查通过，`git diff --check` 通过。

## 后续阶段

- 本机正式 PK 验收与 `pk_acceptance` 证据目录；
- 报告分析包与演示封版。

本标签为本地发布候选，不表示已推送或正式发布。
