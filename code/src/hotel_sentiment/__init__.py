"""酒店评论情感判断：数据准备、指标与基线模型。

包结构:
- data:     ChnSentiCorp_htl_all 加载与确定性分层划分。
- metrics:  Accuracy / Macro-F1 / 分类别召回率 / 15 等宽箱 ECE / 逐条耗时汇总。
- baseline: 字符 n-gram TF-IDF + LogisticRegression 基线。
"""

__version__ = "0.1.0"

__all__ = ["data", "metrics", "baseline"]
