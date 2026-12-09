# 课题一：酒店评论情感判断 —— 测试数据示例说明

> 本目录为教师下发的课题一样例数据（内容保持来源不变），文件名与教师包中的
> `topic1_sample_*.csv` 对应关系为：`sample_input.csv` ← `topic1_sample_input.csv`，
> `sample_output.csv` ← `topic1_sample_output.csv`，`sample_answer.csv` ← `topic1_sample_answer.csv`。

## 1. 本目录文件清单
- `sample_input.csv`：**正式测试输入样式示例**（10 条；正式 PK 时教师下发同格式文件，共 **120 条**）
- `sample_output.csv` + `sample_output.csv.meta.json`：**你的程序必须生成的标准输出示例**
- `sample_answer.csv`：对应参考标准答案（仅用于本示例赛前自测，不参与训练或调参）

## 2. 输入与输出格式预览

**教师测试输入（`sample_input.csv`，UTF-8 CSV，固定 2 列：`id,review`）**：
```csv
id,review
SAMPLE1_01,离地铁站走路不到三分钟，前台小姑娘笑脸相迎还免费升了高楼层，房间干爽整洁，出差住得很省心。
SAMPLE1_05,"傍晚办入住时赶上会议团排了十多分钟队确实有点烦，不过进房间后发现湖景开阔、床垫极舒服，第二天现煮的早餐也很惊喜，总体非常满意。"
```
> 提示：测试集涵盖常规评价、**单重/双重否定**、**长句先扬后抑/先抑后扬转折**以及**反讽/隐含对比**，请务必使用 `csv.DictReader` 或 `pandas.read_csv(..., encoding="utf-8-sig")` 读取。

**程序批量输出（`sample_output.csv`，固定列：`id,pred_label,confidence,latency_ms`）**：
```csv
id,pred_label,confidence,latency_ms
SAMPLE1_01,1,0.9620,15.80
SAMPLE1_02,0,0.9510,16.10
```
- `pred_label`：`1` 表示正向，`0` 表示负向；
- `confidence`：对 `pred_label` 的校准后概率，范围 `[0.0, 1.0]`（用于 15 等宽分箱 ECE 计算）；
- `latency_ms`：该行真实推理耗时（毫秒）；同一输入复跑时 `id/pred_label/confidence` 必须一致，耗时字段不逐字节复现；
- 同目录同时写出 `<output>.meta.json`（见示例文件），键固定为 `topic,num_samples,batch_size,device,model_load_sec,inference_sec,avg_inference_ms`，记录模型加载与纯推理耗时。

## 3. 统一命令行与赛前自检命令（在本仓库 `code/` 目录运行）
```bash
# 1. 统一调用格式（教师示例为 python3 predict.py --topic 1 --input ... --output ... --batch_size 1 --device cuda）
uv run python scripts/predict.py --topic 1 \
    --input ../data/topic1/sample_input.csv \
    --output ../artifacts/topic1_sample/pred.csv --batch_size 1 --device cuda

# 2. 一键校验输出格式是否 100% 合规（含 meta 字段一致性）
uv run python scripts/evaluate_topic1_sample.py --topic 1 --check-only \
    --input ../data/topic1/sample_input.csv \
    --submissions my_team=../artifacts/topic1_sample/pred.csv

# 3. 用示例答案本地试算 Accuracy / Macro-F1 / 两类召回 / ECE-15 与 category/difficulty 分层准确率
uv run python scripts/evaluate_topic1_sample.py --topic 1 \
    --answer ../data/topic1/sample_answer.csv \
    --submissions my_team=../artifacts/topic1_sample/pred.csv
```
