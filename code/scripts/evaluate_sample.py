"""课题一样例校验/自测脚本：格式 100% 合规检查 + 用参考答案试算指标。

用法（在 code/ 下运行）:
    # 1. 仅校验输出格式（需要 --input）
    uv run python scripts/evaluate_sample.py --topic 1 --check-only \
        --input ../data/sample_input.csv \
        --submissions my_team=out.csv

    # 2. 用参考答案试算 Accuracy/Macro-F1/两类召回/ECE-15 与分层 Accuracy
    uv run python scripts/evaluate_sample.py --topic 1 \
        --answer ../data/sample_answer.csv \
        --submissions my_team=out.csv --out report.json

--submissions 接受一个或多个 ``name=path``；单提交即可。
指标一律来自 hotel_sentiment.metrics，本脚本不复制公式。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def parse_submissions(items: list[str]) -> dict[str, str]:
    """解析 name=path 列表；无名条目用文件主名代替。"""
    out: dict[str, str] = {}
    for item in items:
        if "=" in item:
            name, _, path = item.partition("=")
        else:
            name, path = Path(item).stem, item
        if not name or not path:
            raise ValueError(f"--submissions 条目格式错误: {item!r}（应为 name=path）")
        out[name] = path
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", type=int, default=1, choices=[1])
    parser.add_argument("--input", default=None, help="测试输入 CSV（check-only 必填）")
    parser.add_argument("--answer", default=None, help="答案 CSV（评分必填）")
    parser.add_argument(
        "--submissions",
        nargs="+",
        required=True,
        metavar="name=path",
        help="一个或多个提交，格式 name=path",
    )
    parser.add_argument(
        "--check-only", action="store_true", help="只校验格式，不计算指标"
    )
    parser.add_argument("--out", default=None, help="可选：把结果 JSON 写到该文件")
    args = parser.parse_args()

    from hotel_sentiment import submission_io

    try:
        submissions = parse_submissions(args.submissions)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    report: dict = {"topic": args.topic, "check_only": args.check_only, "results": {}}
    all_ok = True

    if args.check_only:
        if not args.input:
            print("--check-only 需要 --input", file=sys.stderr)
            return 2
        for name, path in submissions.items():
            result = submission_io.validate_submission(
                args.input, path, topic=args.topic
            )
            report["results"][name] = {"submission": path, **result}
            all_ok &= result["ok"]
    else:
        if not args.answer:
            print(
                "评分模式需要 --answer（或用 --check-only 只校验格式）", file=sys.stderr
            )
            return 2
        # 若同时给了 --input，先做格式校验，不合规则不评分
        for name, path in submissions.items():
            entry: dict = {"submission": path}
            if args.input:
                check = submission_io.validate_submission(
                    args.input, path, topic=args.topic
                )
                entry["format_check"] = check
                if not check["ok"]:
                    entry["ok"] = False
                    report["results"][name] = entry
                    all_ok = False
                    continue
            try:
                entry["metrics"] = submission_io.score_submission(args.answer, path)
                entry["ok"] = True
            except Exception as exc:  # noqa: BLE001 - 评分失败要落进报告而不是崩栈
                entry["ok"] = False
                entry["error"] = str(exc)
                all_ok = False
            report["results"][name] = entry

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"报告已写入: {out_path}")
    print("CHECK OK" if all_ok else "CHECK FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
