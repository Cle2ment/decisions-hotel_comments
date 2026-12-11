"""常驻推理服务的 CLI 客户端：标准库 urllib 调用 127.0.0.1:8766。

与 UI（visualization/server.py）调用同一推理服务，共享输出格式：
服务返回的 run 目录、输出 CSV、meta 与 /predict 响应结构完全一致。

用法:
    uv run python src/inference_service.py            # 先启动常驻服务
    uv run python scripts/predict_remote.py --input data/sample_input.csv --mode sample
    uv run python scripts/predict_remote.py --input formal.csv --mode formal

输出: 与 scripts/predict.py 类似的 JSON（run_id、产物路径、summary 计时）
+ ``PREDICT REMOTE OK``。退出码: 0 成功；2 连接/服务未就绪/输入文件问题；
3 服务端 4xx（请求或输入错误）；4 服务端 5xx。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766

#: 正式 120 条等输入的默认等待上限（秒）；冷启动预热不在请求路径上。
DEFAULT_TIMEOUT = 600.0


def _request_json(
    url: str, payload: dict | None = None, timeout: float = DEFAULT_TIMEOUT
) -> dict:
    """GET/POST JSON；POST 使用 UTF-8 编码的 JSON 请求体。"""
    if payload is None:
        request = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def get_health(host: str, port: int) -> dict:
    return _request_json(f"http://{host}:{port}/health", timeout=30.0)


def post_predict(
    host: str,
    port: int,
    filename: str,
    content: str,
    mode: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict:
    """POST /predict；HTTPError 原样抛出，由调用方转为可读错误信息。"""
    return _request_json(
        f"http://{host}:{port}/predict",
        payload={"filename": filename, "content": content, "mode": mode},
        timeout=timeout,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="调用常驻推理服务（127.0.0.1:8766）做离线预测"
    )
    parser.add_argument("--input", required=True, help="输入 CSV（id,review 两列）")
    parser.add_argument(
        "--mode", default="sample", choices=["sample", "formal"], help="运行模式"
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, help="请求超时（秒）"
    )
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"输入文件不存在: {input_path}", file=sys.stderr)
        return 2
    # utf-8-sig 兼容 BOM：发送前剥掉，服务端保存的输入副本为无 BOM UTF-8
    content = input_path.read_text(encoding="utf-8-sig")
    base = f"http://{args.host}:{args.port}"

    try:
        health = get_health(args.host, args.port)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        print(
            f"无法连接推理服务 {base}（{reason}）。请先启动服务："
            "uv run python src/inference_service.py",
            file=sys.stderr,
        )
        return 2
    if not health.get("ready"):
        print(
            f"推理服务未就绪: {json.dumps(health, ensure_ascii=False)}",
            file=sys.stderr,
        )
        return 2

    try:
        result = post_predict(
            args.host,
            args.port,
            input_path.name,
            content,
            args.mode,
            timeout=args.timeout,
        )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body).get("detail", body)
        except json.JSONDecodeError:
            detail = body
        print(f"服务返回 HTTP {exc.code}: {detail}", file=sys.stderr)
        return 3 if 400 <= exc.code < 500 else 4
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        print(f"请求失败: {reason}", file=sys.stderr)
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("PREDICT REMOTE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
