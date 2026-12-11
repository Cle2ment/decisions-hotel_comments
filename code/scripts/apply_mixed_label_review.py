"""记录对 674 条混合评论候选的人工复核结论（AI 逐条阅读，非全量覆盖）。

复核范围（124 条）：
- 全部 39 条源标签为正的候选；
- 85 条“源标签为负、但当前模型以 >=0.9 置信度判正”的高分歧候选。

未复核的 550 条（135 条低置信分歧 + 415 条模型一致）保持 ``unreviewed``，
不得当作已审核数据使用。判定口径与项目 config.json 一致：
正向=整体满意/表扬/推荐；负向=整体不满意/批评/抱怨；``uncertain`` 表示
双向表达权重接近，建议从训练中剔除而不是强行二值化。

用法（在 code/ 下执行）::

    uv run python scripts/apply_mixed_label_review.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "artifacts/external_audit"

#: 源标签应被翻转的样本（复核后确认整体情感与源标签相反）。
FLIPS: dict[str, str] = {
    "shop-hotel-00020": "通篇为投诉清单（泳池/上网/早餐/指示牌），应为负向",
    "shop-hotel-00301": "位置/停车/卫生均好并明确“感觉很好”，陈旧仅为背景",
    "shop-hotel-00387": "位置硬件装修皆好，明确“值得入住”",
    "shop-hotel-00416": "态度好、居住尚可，结尾“值得推荐”",
    "shop-hotel-00076": "环境房间服务均为正面，五星期待属改进建议",
    "shop-hotel-00633": "明确“酒店总体还不错”，仅交通不便",
    "shop-hotel-00450": "位置与接送司机均赞，飞机噪音为背景",
    "shop-hotel-00541": "整体不错且“推荐入住”",
    "shop-hotel-00074": "明确“以后出行还会选择这家酒店”",
    "shop-hotel-00043": "设施齐全、早餐丰盛，属正面评价",
    "shop-hotel-00049": "位置干净价格优，明确以后公司都安排这家",
    "shop-hotel-00068": "适合中转过夜，陈旧卫生为改进建议",
    "shop-hotel-00647": "出差可住，预订差错已由携程妥善解决",
    "shop-hotel-00519": "连续多年入住且“其他都非常好”",
    "shop-hotel-00638": "结尾“物有所值”，陈旧早餐为次要问题",
    "shop-hotel-00590": "位置/泳池/服务均赞，硬件期待改善",
    "shop-hotel-00295": "环境班车均正面，仅网络不好",
    "shop-hotel-00320": "位置性价比与硬件均正面，仅网络与 Mini Bar 问题",
    "shop-hotel-00429": "尽管地毯脏仍“每次早航班都来住这边”",
    "shop-hotel-00203": "明确建议赶飞机者入住，设施限制被理解",
    "shop-hotel-00383": "二次入住且行政房“物有所值”，仅控烟建议",
    "shop-hotel-00399": "环境位置设施早餐均正面，服务态度为唯一不满",
    "shop-hotel-00427": "转机可用，床型差错因疲劳未追究",
}

#: 双向权重接近、建议剔除而非保留原标签的样本。
UNCERTAIN: dict[str, str] = {
    "shop-hotel-00001": "设计房间位置均赞，但结尾因几元收费“很气愤/很讨厌”",
    "shop-hotel-00028": "前台与房间床好，但烟味重且隔音差，权重接近",
    "shop-hotel-00037": "价格/位置/孔雀噪音不满与泳池便利并存",
    "shop-hotel-00198": "接送与行李员获赞，但设施陈旧且打车困难",
    "shop-hotel-00464": "卫生问题严重但“其余地方比较满意”",
    "shop-hotel-00439": "预订接送便利，但飞机噪音致基本不能睡",
    "shop-hotel-00316": "房间服务位置均好，但价格明显偏高",
    "shop-hotel-00559": "位置接送便利，但周边环境与价格一般",
    "shop-hotel-00357": "“也就那么回事”与赠送饮料致谢并存",
    "shop-hotel-00188": "装修卫生可，但前台不友好且偏贵",
    "shop-hotel-00182": "作者自评“中评”，不宜强行二值化",
    "shop-hotel-00262": "位置交通便利，但设施服务期待提升",
    "shop-hotel-00180": "异味明显，但自称“没什么问题/对得起价格”",
    "shop-hotel-00134": "班车“非常好”却又被形容为无避震越野车",
    "shop-hotel-00116": "设施环境“可以接受”与卫生一般并存",
    "shop-hotel-00386": "适合赶飞机，但卫生与 Wi-Fi 待改进",
    "shop-hotel-00174": "自称“性价比还算高”，但服务连续失误",
}


def main() -> int:
    candidates = pd.read_csv(AUDIT / "online_shopping_hotel_mixed_candidates.csv")
    predictions = pd.read_csv(AUDIT / "mixed_eval/mixed_candidates_predictions.csv")
    frame = candidates.merge(
        predictions[["id", "prob_positive", "prediction", "confidence"]], on="id"
    )
    frame = frame.rename(columns={"label": "source_label"})

    reviewed = (frame.source_label == 1) | (
        (frame.source_label == 0) & (frame.prediction == 1) & (frame.confidence >= 0.9)
    )
    frame["review_status"] = reviewed.map({True: "reviewed_by_ai", False: "unreviewed"})

    def decision(row: pd.Series) -> str:
        if row.review_status != "reviewed_by_ai":
            return "unreviewed"
        if row.id in FLIPS:
            return "flip"
        if row.id in UNCERTAIN:
            return "uncertain"
        return "keep"

    frame["ai_decision"] = frame.apply(decision, axis=1)
    frame["ai_label"] = frame.apply(
        lambda r: (
            1 - int(r.source_label)
            if r.ai_decision == "flip"
            else (int(r.source_label) if r.ai_decision == "keep" else None)
        ),
        axis=1,
    )
    frame["review_note"] = frame.id.map(
        lambda i: FLIPS.get(i) or UNCERTAIN.get(i) or ""
    )

    out = frame[
        [
            "id",
            "source_index",
            "text",
            "source_label",
            "prediction",
            "confidence",
            "review_status",
            "ai_decision",
            "ai_label",
            "review_note",
        ]
    ].rename(
        columns={"prediction": "model_prediction", "confidence": "model_confidence"}
    )
    out.to_csv(AUDIT / "online_shopping_hotel_mixed_label_review.csv", index=False)

    reviewed_frame = frame[frame.review_status == "reviewed_by_ai"]
    summary = {
        "total_candidates": len(frame),
        "reviewed": len(reviewed_frame),
        "unreviewed": int((~reviewed).sum()),
        "reviewed_positive_census": int((reviewed_frame.source_label == 1).sum()),
        "reviewed_high_conf_disagreement": int(
            (
                (reviewed_frame.source_label == 0) & (reviewed_frame.prediction == 1)
            ).sum()
        ),
        "decisions": {k: int(v) for k, v in frame.ai_decision.value_counts().items()},
        "flips_by_source_label": {
            str(k): int(v)
            for k, v in frame[frame.ai_decision == "flip"]
            .source_label.value_counts()
            .items()
        },
        "usable_after_review": {
            "keep": int((frame.ai_decision == "keep").sum()),
            "flip_relabeled": int((frame.ai_decision == "flip").sum()),
            "uncertain_excluded": int((frame.ai_decision == "uncertain").sum()),
        },
        "note": (
            "复核子集按模型分歧富集，翻转率不能外推到全部 674 条；"
            "未复核的 550 条在人工复核前不应进入训练"
        ),
    }
    (AUDIT / "online_shopping_hotel_mixed_label_review_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("LABEL REVIEW OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
