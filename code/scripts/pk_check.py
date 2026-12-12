"""本机 PK 预检与一键验收脚本（口径见 docs/PK_ACCEPTANCE.md）。

四个阶段：预检（不加载模型）→ 常驻服务 → repeat 次预测 → 校验与汇总。
任何失败非零退出，日志与产物全部保留在 artifacts/pk_acceptance/<timestamp>/。

用法（在 code/ 下）:

    uv run python scripts/pk_check.py --input ../data/sample_input.csv \
        --repeat 3 --device cuda --cuda-graph

阶段 1 预检（不加载模型）:
- 资产存在性 + SHA-256：final/laya 决策头/config/温度/方向校准器、
  final/baseline 模型、指定 revision 快照目录、code/uv.lock；
- Python/torch/laya 版本与 torch.cuda.is_available()；
- 输入 CSV：UTF-8 编码、固定 id,review 两列、非空、id 唯一且按字符串保留
  （pandas 解析漂移＝前导零丢失，直接报错）、空评论计数；
- 输出目录 artifacts/pk_acceptance/<timestamp>/ 可写。

阶段 2 服务：已有就绪服务则复用；复用与冷启动均校验启动身份、封版资产和运行配置。
否则子进程启动 ``src/inference_service.py``
[--device cuda] [--cuda-graph] 并轮询 /health；启动与预热耗时单列；
结束后清理由本脚本启动的服务（复用的服务不动）。

阶段 3 验收运行：调用 ``scripts/predict_remote.py --mode sample`` 重复
repeat 次，产物复制为 run_<i>.csv 与 run_<i>.csv.meta.json；每次记录脚本侧
总墙钟、服务端 total_wall、meta 的 inference_sec/avg_inference_ms 与逐行
latency_ms 的 P50/P95。模型耗时一律取 meta/逐行口径，HTTP 与进程等待只
计入总墙钟，不冒充模型耗时。

阶段 4 校验与汇总：各次 id/pred_label/confidence 逐行一致；调用
``evaluate_sample.py --check-only`` 做格式检查；输出 id 与输入逐字一致
（前导零丢失明确报告，不静默通过）。写 summary.json 与 summary.txt。

退出码：0 验收通过；1 验收未通过（原因与日志保留）；2 用法错误。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

SCRIPTS_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPTS_DIR.parent
REPO_ROOT = CODE_DIR.parent

# 扁平布局：预检复用 src/ 的口径实现（is_empty_review、固定 revision）。
# insert(0) 保证 src/ 优先于 scripts/（scripts/ 内有同名 predict.py）。
sys.path.insert(0, str(CODE_DIR / "src"))

from worker_identity import sha256_file

SERVICE_HOST = "127.0.0.1"
SERVICE_PORT = 8766

#: 指定 revision 快照所在缓存目录（相对仓库根；revision 来自 src/modeling.py）。
SNAPSHOT_DIR_REL = (
    "artifacts/hf_cache/models--convaiinnovations--laya-multilingual/snapshots"
)

#: 预检必须存在并记录 SHA-256 的文件资产（相对仓库根）。
ASSET_FILES: tuple[str, ...] = (
    "artifacts/final/laya/head.pt",
    "artifacts/final/laya/config.json",
    "artifacts/final/laya/temperature.json",
    "artifacts/final/laya/direction_calibration/direction_isotonic.joblib",
    "artifacts/final/baseline/baseline_tfidf_logreg.joblib",
    "artifacts/final/baseline/config.json",
    "code/uv.lock",
)

INPUT_COLUMNS = ["id", "review"]
OUTPUT_COLUMNS = ["id", "pred_label", "confidence", "latency_ms"]

#: 验收产物根目录（相对仓库根）。
ACCEPTANCE_ROOT_REL = "artifacts/pk_acceptance"


class PkCheckError(RuntimeError):
    """预检/校验失败：消息面向操作者，直接可读。"""


# ---------------------------------------------------------------- 通用小工具


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: dict) -> None:
    """写 UTF-8 JSON（indent=2 + 尾随换行，与项目其他产物同格式）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def fixed_revision() -> str:
    """固定模型 revision（单一来源：src/modeling.py）。"""
    from modeling import REVISION

    return REVISION


def _new_acceptance_dir() -> Path:
    """artifacts/pk_acceptance/<时间戳>；同秒冲突时追加 _2/_3 后缀。"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = REPO_ROOT / ACCEPTANCE_ROOT_REL / stamp
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = REPO_ROOT / ACCEPTANCE_ROOT_REL / f"{stamp}_{suffix}"
    return candidate


def _dir_writable(directory: Path) -> bool:
    probe = directory / ".write_probe"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _child_env() -> dict[str, str]:
    """子进程环境：默认强制 UTF-8 输出，保证日志与 JSON 解析跨终端一致。"""
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    return env


# ---------------------------------------------------------------- 输入预检


def _read_text(path: Path) -> str:
    """UTF-8（兼容 BOM）读文本；编码错误给出可直接操作的提示。"""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PkCheckError(
            f"{path} 不是 UTF-8 编码（常见于 GBK/ANSI 另存），"
            "请用 UTF-8 重新保存输入后重试"
        ) from exc


def read_raw_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """原始 CSV 文本层面读取（不经过 pandas 类型推断，id 逐字保留）。"""
    reader = csv.DictReader(io.StringIO(_read_text(path)))
    return list(reader.fieldnames or []), list(reader)


def read_input_ids(path: Path) -> list[str]:
    """输入 id 的逐字列表（前导零等原样保留，用于与输出逐字比对）。"""
    fieldnames, rows = read_raw_rows(path)
    if fieldnames != INPUT_COLUMNS:
        raise PkCheckError(f"{path} 列必须固定为 {INPUT_COLUMNS}，实际: {fieldnames}")
    return [row["id"] for row in rows]


def check_input_csv(path: Path) -> dict:
    """输入 CSV 预检；失败抛 PkCheckError，通过返回报告 dict。

    检查项：编码、固定 id,review 两列、非空行、id 唯一、id 按字符串保留
    （与预测管线同一 pandas 口径比对，前导零/数字格式漂移直接报错）、
    空评论计数（与 predict.is_empty_review 同一口径）。
    """
    import pandas as pd

    if not path.is_file():
        raise PkCheckError(f"输入文件不存在: {path}")
    fieldnames, rows = read_raw_rows(path)
    if fieldnames != INPUT_COLUMNS:
        raise PkCheckError(f"{path} 列必须固定为 {INPUT_COLUMNS}，实际: {fieldnames}")
    if not rows:
        raise PkCheckError(f"{path} 没有任何数据行（空文件）")

    ids = [row["id"] for row in rows]
    seen: set[str] = set()
    duplicated: list[str] = []
    for value in ids:
        if value in seen and value not in duplicated:
            duplicated.append(value)
        seen.add(value)
    if duplicated:
        raise PkCheckError(f"{path} 存在重复 id: {duplicated[:5]}")

    # 与预测管线同一读取口径（read_prediction_input：pandas + utf-8-sig）：
    # 解析后 id 与原始文本不一致时，输出必然无法与输入逐字一致，直接失败。
    try:
        df = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    except Exception as exc:  # 任何解析失败都转为可读错误
        raise PkCheckError(
            f"{path} CSV 解析失败（列数不一致或格式损坏）: {exc}"
        ) from exc
    drifted = [
        (raw, parsed)
        for raw, parsed in zip(ids, df["id"].astype(str).tolist())
        if raw != parsed
    ]
    if drifted:
        examples = "、".join(f"{raw!r} → {parsed!r}" for raw, parsed in drifted[:5])
        raise PkCheckError(
            f"{path} 的 id 无法按字符串保留（pandas 解析漂移，前导零/数字格式会丢失）: "
            f"{examples}。请给纯数字 id 加前缀（如 ID0001）或改写输入"
        )

    from predict import is_empty_review  # 与预测管线同一空评论口径

    empty = sum(1 for row in rows if is_empty_review(row["review"] or ""))
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": len(rows),
        "empty_reviews": empty,
        "ids_unique": True,
    }


# ---------------------------------------------------------------- 资产/运行时预检


def check_assets(repo_root: Path) -> list[dict]:
    """资产预检（不加载模型）：存在性 + SHA-256；快照按固定 revision。

    大模型快照只检查目录与文件数并记录，不哈希数 GB 权重（预检保持秒级）。
    任何缺失直接抛 PkCheckError。
    """
    revision = fixed_revision()
    reports: list[dict] = []
    missing: list[str] = []
    for rel in ASSET_FILES:
        path = repo_root / rel
        if path.is_file():
            reports.append(
                {"name": rel, "path": str(path), "sha256": sha256_file(path)}
            )
        else:
            missing.append(rel)
    snapshot = repo_root / SNAPSHOT_DIR_REL / revision
    snapshot_rel = str(snapshot.relative_to(repo_root))
    if snapshot.is_dir():
        file_count = sum(1 for p in snapshot.rglob("*") if p.is_file())
        reports.append(
            {
                "name": f"revision 快照 {revision}",
                "path": str(snapshot),
                "files": file_count,
            }
        )
        if file_count == 0:
            missing.append(f"{snapshot_rel}（目录为空）")
    else:
        missing.append(snapshot_rel)
    if missing:
        detail = "\n".join(f"  - {item}" for item in missing)
        raise PkCheckError(f"缺少以下资产（请先准备产物/快照后再验收）:\n{detail}")
    return reports


def check_runtime(device: str) -> dict:
    """Python/torch/laya 版本与 CUDA 可用性（导入库但不加载模型权重）。"""
    import platform

    import torch

    try:
        import laya
    except Exception as exc:  # 环境问题必须可读
        raise PkCheckError(f"laya 导入失败: {type(exc).__name__}: {exc}") from exc

    report = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "laya": str(getattr(laya, "__version__", "unknown")),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if device.startswith("cuda") and not report["cuda_available"]:
        raise PkCheckError(
            f"torch.cuda.is_available() 为 False，无法按 --device {device} 验收；"
            "请检查显卡驱动与 torch CUDA wheel（期望 2.11.x+cu128）"
        )
    if report["cuda_available"]:
        report["cuda_device"] = torch.cuda.get_device_name(0)
    return report


# ---------------------------------------------------------------- 服务管理


def http_get_json(url: str, timeout: float) -> dict | None:
    """GET JSON；任何连接/解析失败返回 None（用于轮询，不抛异常）。"""
    try:
        with urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def probe_service(port: int) -> dict | None:
    """探测常驻推理服务 /health；未运行返回 None。"""
    return http_get_json(f"http://{SERVICE_HOST}:{port}/health", timeout=5.0)


def fetch_service_info(port: int) -> dict:
    """读取 /info（启动耗时、accel_mode 等）；失败返回空 dict。"""
    return http_get_json(f"http://{SERVICE_HOST}:{port}/info", timeout=10.0) or {}


def start_service(
    device: str, cuda_graph: bool, port: int, log_path: Path, launch_id: str
) -> subprocess.Popen:
    """子进程启动常驻推理服务；stdout/stderr 全量写入日志文件。"""
    command = [
        sys.executable,
        "src/inference_service.py",
        "--device",
        device,
        "--port",
        str(port),
        "--launch-id",
        launch_id,
    ]
    if cuda_graph:
        command.append("--cuda-graph")
    with open(log_path, "ab") as log_file:
        return subprocess.Popen(
            command,
            cwd=CODE_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=_child_env(),
        )


def _log_tail(log_path: Path, lines: int = 40) -> str:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(日志不可读)"
    kept = text.splitlines()[-lines:]
    return "\n".join(kept) if kept else "(日志为空)"


def wait_service_ready(
    port: int, proc: subprocess.Popen, timeout: float, log_path: Path
) -> None:
    """轮询 /health 直到 ready；进程退出/启动失败/超时均报可读错误+日志尾部。"""
    deadline = time.monotonic() + timeout
    while True:
        if proc.poll() is not None:
            raise PkCheckError(
                f"推理服务进程提前退出（exit={proc.returncode}）。日志尾部:\n"
                f"{_log_tail(log_path)}"
            )
        health = probe_service(port)
        if health is not None:
            if health.get("ready"):
                return
            if health.get("startup_error"):
                raise PkCheckError(
                    f"推理服务启动失败: {health['startup_error']}。日志尾部:\n"
                    f"{_log_tail(log_path)}"
                )
        if time.monotonic() >= deadline:
            raise PkCheckError(
                f"等待 /health 就绪超时（{timeout:.0f}s）。日志尾部:\n"
                f"{_log_tail(log_path)}"
            )
        time.sleep(1.0)


def stop_service(proc: subprocess.Popen) -> None:
    """只回收本脚本启动的进程；Windows 从仍存活的 launcher 清理整棵树。"""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        taskkill = (
            Path(os.environ.get("SystemRoot", r"C:\Windows"))
            / "System32"
            / "taskkill.exe"
        )
        result = subprocess.run(
            [str(taskkill), "/PID", str(proc.pid), "/T", "/F"],
            check=False,
            capture_output=True,
            timeout=15,
        )
        if result.returncode != 0:
            raise PkCheckError(
                f"无法回收自有 launcher PID {proc.pid} 的进程树（taskkill exit={result.returncode}）"
            )
        proc.wait(timeout=15)
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def reuse_mismatches(
    info: dict, device: str, cuda_graph: bool, expected: dict
) -> list[str]:
    """同时用于复用和冷启动；空列表表示符合封版验收口径。"""
    mismatches: list[str] = []
    if info.get("service") != "inference" or info.get("ready") is not True:
        mismatches.append("/info 未报告就绪的 inference worker")
    actual_device = str(info.get("device") or "")
    if actual_device != device and not (
        device == "cuda" and actual_device.startswith("cuda:")
    ):
        mismatches.append(f"device={actual_device!r}（要求 {device}）")
    # 仅匹配请求的 Graph 模式；实际 accel_mode=eager 可以是捕获失败回退。
    if info.get("cuda_graph_enabled") is not cuda_graph:
        mismatches.append(
            f"cuda_graph_enabled={info.get('cuda_graph_enabled')}（要求 {cuda_graph}）"
        )
    if info.get("batch_size") != 1:
        mismatches.append(f"batch_size={info.get('batch_size')}（验收口径要求 1）")
    if info.get("tf32") is not False or info.get("warmup_at_startup") is not True:
        mismatches.append("PK 要求预热开启且不启用 CLI TF32")
    identity = info.get("worker_identity")
    if not isinstance(identity, dict) or identity.get("schema") != expected["schema"]:
        mismatches.append("缺少兼容的 worker_identity（请使用当前版本重启）")
        return mismatches
    for key in ("revision", "run_revision", "model_dir", "run_dir", "config"):
        if identity.get(key) != expected[key]:
            mismatches.append(f"worker_identity.{key} 与本地封版不一致")
    digests = identity.get("asset_sha256")
    if not isinstance(digests, dict):
        mismatches.append("worker_identity 缺少启动资产 SHA-256")
    else:
        expected_digests = expected["asset_sha256"]
        changed = [
            key
            for key in sorted(digests.keys() | expected_digests.keys())
            if digests.get(key) != expected_digests.get(key)
        ]
        if changed:
            mismatches.append("启动资产 SHA-256 不一致: " + ", ".join(changed))
    return mismatches


def expected_worker_identity(repo_root: Path) -> dict:
    from calibration import load_temperature
    from modeling import REVISION, snapshot_dir
    from worker_identity import build_identity, identity_assets, read_run_config

    model = snapshot_dir(repo_root / "artifacts" / "hf_cache")
    run = repo_root / "artifacts" / "final" / "laya"
    try:
        cfg = read_run_config(run)
        if cfg.get("revision") != REVISION or cfg.get("allow_tf32", False) is not False:
            raise ValueError("封版 config.json 必须使用固定 revision 且禁用 TF32")
        identity_files = identity_assets(model, run, repo_root, cfg)
        return build_identity(
            model,
            run,
            identity_files,
            cfg,
            load_temperature(run / "temperature.json"),
            REVISION,
        )
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        raise PkCheckError(
            f"无法读取本地封版身份，请检查资产配置与文件: {exc}"
        ) from exc


def _port_listening(port: int) -> bool:
    try:
        with socket.create_connection((SERVICE_HOST, port), timeout=3):
            return True
    except ConnectionRefusedError:
        return False
    except OSError as exc:
        raise PkCheckError(
            f"无法确认端口 {port} 可用，请检查占用后重试: {exc}"
        ) from exc


def _verify_worker(
    device: str, cuda_graph: bool, port: int, launch_id: str | None = None
) -> dict:
    info = fetch_service_info(port)
    if launch_id is not None and info.get("launch_id") != launch_id:
        raise PkCheckError(
            f"端口 {port} 的 /info 启动标记未匹配本次启动；请检查端口占用"
        )
    if not info:
        raise PkCheckError(
            f"端口 {port} 无有效 /info，请检查端口占用并启动当前版本 worker"
        )
    if not isinstance(info.get("worker_identity"), dict):
        raise PkCheckError(
            f"端口 {port} 的 worker 缺少 worker_identity；请手动重启为当前版本"
        )
    mismatches = reuse_mismatches(
        info, device, cuda_graph, expected_worker_identity(REPO_ROOT)
    )
    if mismatches:
        raise PkCheckError(
            f"端口 {port} 的 worker 与封版不一致；请检查本地资产并手动重启正确 worker: "
            + "; ".join(mismatches)
        )
    return info


def ensure_service(
    device: str,
    cuda_graph: bool,
    port: int,
    service_timeout: float,
    log_path: Path,
) -> tuple[subprocess.Popen | None, dict]:
    """确保端口上有符合配置的就绪服务：已有则复用，否则子进程启动。

    返回 (proc, info)：proc 为 None 表示复用已有服务（本脚本不清理）；
    否则为脚本启动的进程（调用方负责 stop_service）。失败抛 PkCheckError。
    """
    existing = probe_service(port)
    if existing is not None or _port_listening(port):
        if (
            not existing
            or existing.get("ready") is not True
            or existing.get("startup_error")
        ):
            raise PkCheckError(
                f"端口 {port} 已占用，但没有就绪的推理服务"
                f"（/health={existing}）；请手动检查或修复该服务后重试"
            )
        return None, _verify_worker(device, cuda_graph, port)

    launch_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    proc = start_service(device, cuda_graph, port, log_path, launch_id)
    try:
        wait_service_ready(port, proc, service_timeout, log_path)
        start_elapsed_sec = round(time.perf_counter() - t0, 2)
        info = _verify_worker(device, cuda_graph, port, launch_id=launch_id)
        info["start_elapsed_sec"] = start_elapsed_sec
    except BaseException as exc:
        try:
            stop_service(proc)
        except (OSError, subprocess.TimeoutExpired, PkCheckError) as cleanup:
            raise PkCheckError(f"{exc}；另外，回收自有 worker 失败: {cleanup}") from exc
        raise
    return proc, info


def service_summary(
    info: dict, reused: bool, launcher_pid: int | None, log_path: Path | None
) -> dict:
    """服务段汇总：启动与预热耗时单列（复用服务取 /info 中的启动记录）。"""
    timings = info.get("startup_timings") or {}
    record: dict = {
        "reused": reused,
        "pid": info.get("pid"),
        "launcher_pid": launcher_pid,
        "device": info.get("device"),
        "cuda_graph": bool(info.get("cuda_graph_enabled")),
        "accel_mode": info.get("accel_mode"),
        "worker_identity": info.get("worker_identity"),
        "batch_size": info.get("batch_size"),
        "start_elapsed_sec": info.get("start_elapsed_sec"),
        "model_load_sec": timings.get("model_load_sec"),
        "warmup_sec": timings.get("warmup_sec"),
        "startup_total_sec": timings.get("startup_total_sec"),
        "cuda_graph_capture_sec": timings.get("cuda_graph_capture_sec"),
    }
    if log_path is not None:
        record["log"] = log_path.name
    return record


# ---------------------------------------------------------------- 验收运行


def parse_predict_stdout(text: str) -> dict:
    """解析 predict_remote 的 stdout（JSON 块 + 结尾标记 PREDICT REMOTE OK）。"""
    stripped = text.strip()
    marker = "PREDICT REMOTE OK"
    if stripped.endswith(marker):
        stripped = stripped[: -len(marker)].strip()
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end <= start:
        raise PkCheckError(
            f"predict_remote 输出中未找到 JSON 结果:\n{stripped[-2000:]}"
        )
    try:
        return json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise PkCheckError(
            f"predict_remote 输出 JSON 解析失败: {exc}\n{stripped[-2000:]}"
        ) from exc


def _latency_values(csv_path: Path) -> list[float]:
    """输出 CSV 的逐行 latency_ms（batch=1 逐条口径，P50/P95 的原始数据）。"""
    import pandas as pd

    df = pd.read_csv(csv_path, encoding="utf-8-sig", keep_default_na=False)
    return pd.to_numeric(df["latency_ms"], errors="coerce").dropna().tolist()


def _percentile(values: list[float], q: float) -> float | None:
    import numpy as np

    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=float), q)), 3)


def run_predict_once(
    index: int,
    input_path: Path,
    content_sha256: str,
    out_dir: Path,
    port: int,
    timeout: float,
) -> dict:
    """调用 scripts/predict_remote.py --mode sample 一次并归档产物。

    返回该次运行记录：总墙钟（脚本侧，含进程+HTTP）、服务端 total_wall、
    meta 的 inference_sec/avg_inference_ms（纯模型口径）与逐行 P50/P95；
    失败抛 PkCheckError（stderr 尾部附在消息中）。
    """
    command = [
        sys.executable,
        "scripts/predict_remote.py",
        "--input",
        str(input_path),
        "--mode",
        "sample",
        "--port",
        str(port),
        "--timeout",
        str(timeout),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            command,
            check=False,
            cwd=CODE_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout + 60.0,
            env=_child_env(),
        )
    except subprocess.TimeoutExpired as exc:
        raise PkCheckError(f"第 {index} 次预测超时（上限 {timeout:.0f}s）") from exc
    wall = round(time.perf_counter() - t0, 4)
    log_path = out_dir / f"run_{index}.out"
    log_path.write_text(
        proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8"
    )
    if proc.returncode != 0:
        raise PkCheckError(
            f"第 {index} 次预测失败（exit={proc.returncode}）。stderr 尾部:\n"
            f"{proc.stderr[-2000:]}"
        )
    result = parse_predict_stdout(proc.stdout)
    paths = result.get("paths") or {}
    meta = (result.get("summary") or {}).get("meta_content") or {}
    csv_src, meta_src = paths.get("csv"), paths.get("meta")
    if not csv_src or not meta_src or not Path(csv_src).is_file():
        raise PkCheckError(f"第 {index} 次预测缺少产物路径: {paths}")

    csv_dst = out_dir / f"run_{index}.csv"
    meta_dst = out_dir / f"run_{index}.csv.meta.json"
    shutil.copyfile(csv_src, csv_dst)
    shutil.copyfile(meta_src, meta_dst)
    latencies = _latency_values(csv_dst)
    return {
        "index": index,
        "run_id": result.get("run_id"),
        "csv": csv_dst.name,
        "meta": meta_dst.name,
        "rows": result.get("rows"),
        "input_sha256_match": result.get("input_sha256") == content_sha256,
        "total_wall_sec": wall,
        "server_total_wall_sec": (result.get("timing") or {}).get("total_wall_sec"),
        "inference_sec": meta.get("inference_sec"),
        "avg_inference_ms": meta.get("avg_inference_ms"),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "batch_size": meta.get("batch_size"),
        "device": meta.get("device"),
        "accel_mode": meta.get("accel_mode"),
    }


# ---------------------------------------------------------------- 校验与汇总


def read_output_rows(path: Path) -> list[dict[str, str]]:
    """输出 CSV 的逐字行（utf-8-sig 兼容 BOM；列固定为提交格式 4 列）。"""
    fieldnames, rows = read_raw_rows(path)
    if fieldnames != OUTPUT_COLUMNS:
        raise PkCheckError(f"{path} 输出列必须为 {OUTPUT_COLUMNS}，实际: {fieldnames}")
    return rows


def compare_runs(input_csv: Path, run_csvs: list[Path]) -> dict:
    """跨次一致 + 输出 id 与输入逐字一致（顺序敏感，前导零丢失明确标记）。"""
    input_ids = read_input_ids(input_csv)
    per_run_rows = [read_output_rows(path) for path in run_csvs]

    problems: list[str] = []
    leading_zero_loss = False
    for path, rows in zip(run_csvs, per_run_rows):
        output_ids = [row["id"] for row in rows]
        if output_ids == input_ids:
            continue
        if len(output_ids) != len(input_ids):
            problems.append(
                f"{path.name}: 行数 {len(output_ids)} 与输入 {len(input_ids)} 不一致"
            )
        for position, (raw, got) in enumerate(zip(input_ids, output_ids), start=1):
            if raw == got:
                continue
            problems.append(
                f"{path.name} 第 {position} 行: 输入 {raw!r} → 输出 {got!r}"
            )
            if raw.isdigit() and got == str(int(raw)):
                leading_zero_loss = True

    signatures = [
        [(row["id"], row["pred_label"], row["confidence"]) for row in rows]
        for rows in per_run_rows
    ]
    consistent = all(sig == signatures[0] for sig in signatures[1:])
    drift: list[str] = []
    if not consistent:
        base = signatures[0]
        for offset, signature in enumerate(signatures[1:], start=2):
            if len(signature) != len(base):
                drift.append(
                    f"run_{offset}: 行数 {len(signature)} 与 run_1 {len(base)} 不一致"
                )
            for position, (first, other) in enumerate(zip(base, signature), start=1):
                if first != other:
                    drift.append(
                        f"第 {position} 行: run_1 {first} → run_{offset} {other}"
                    )
                    break
    return {
        "consistent": consistent,
        "ids_verbatim_ok": not problems,
        "leading_zero_loss": leading_zero_loss,
        "problems": problems[:10] + drift[:10],
    }


def check_format(input_csv: Path, run_csvs: list[Path], out_dir: Path) -> dict:
    """调用 evaluate_sample.py --check-only 做提交格式合规检查（每次运行一个提交）。"""
    submissions = [f"run{index}={path}" for index, path in enumerate(run_csvs, start=1)]
    command = [
        sys.executable,
        "scripts/evaluate_sample.py",
        "--topic",
        "1",
        "--check-only",
        "--input",
        str(input_csv),
        "--submissions",
        *submissions,
    ]
    try:
        proc = subprocess.run(
            command,
            check=False,
            cwd=CODE_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300.0,
            env=_child_env(),
        )
    except subprocess.TimeoutExpired as exc:
        return {"ok": False, "error": f"evaluate_sample 超时: {exc}"}
    (out_dir / "format_check.log").write_text(
        proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8"
    )
    report = None
    stdout = proc.stdout
    end = stdout.rfind("}")
    if end > 0:
        try:
            report = json.loads(stdout[: end + 1])
        except json.JSONDecodeError:
            report = None
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "report": report}


def aggregate_runs(runs: list[dict]) -> dict:
    """逐次运行记录的耗时汇总（纯函数）：只统计成功 run 的 mean/max。"""
    ok_runs = [run for run in runs if "error" not in run]
    aggregate: dict = {"runs_total": len(runs), "runs_ok": len(ok_runs)}
    if not ok_runs:
        return aggregate
    for key in (
        "total_wall_sec",
        "inference_sec",
        "avg_inference_ms",
        "latency_p50_ms",
        "latency_p95_ms",
    ):
        values = [float(run[key]) for run in ok_runs if run.get(key) is not None]
        if values:
            aggregate[f"{key}_mean"] = round(sum(values) / len(values), 3)
            aggregate[f"{key}_max"] = round(max(values), 3)
    return aggregate


def build_readable_summary(summary: dict) -> str:
    """把 summary dict 渲染为面向人的验收摘要（同时写入 summary.txt）。"""
    lines: list[str] = ["=" * 36, "PK 一键验收摘要", "=" * 36]
    runtime = summary.get("runtime") or {}
    if runtime:
        lines.append(
            f"运行时: Python {runtime.get('python')} / torch {runtime.get('torch')} / "
            f"laya {runtime.get('laya')} / CUDA 可用 {runtime.get('cuda_available')}"
        )
    service = summary.get("service") or {}
    if service:
        how = "复用已有服务" if service.get("reused") else "脚本启动"
        lines.append(
            f"服务: {how}, device={service.get('device')}, "
            f"cuda_graph={service.get('cuda_graph')}, "
            f"accel_mode={service.get('accel_mode')}"
        )
        lines.append(
            f"服务启动: 总 {service.get('start_elapsed_sec')}s "
            f"(加载 {service.get('model_load_sec')}s / 预热 "
            f"{service.get('warmup_sec')}s / graph 捕获 "
            f"{service.get('cuda_graph_capture_sec')}s)"
        )
    input_info = summary.get("input") or {}
    lines.append(
        f"输入: {input_info.get('path')} ({input_info.get('rows')} 行, "
        f"空评论 {input_info.get('empty_reviews')})"
    )
    for run in summary.get("runs") or []:
        if "error" in run:
            lines.append(f"运行 {run['index']}: 失败 — {run['error']}")
            continue
        lines.append(
            f"运行 {run['index']}: 总墙钟 {run['total_wall_sec']}s, "
            f"推理 {run['inference_sec']}s (avg {run['avg_inference_ms']}ms, "
            f"P50 {run['latency_p50_ms']}ms, P95 {run['latency_p95_ms']}ms)"
        )
    aggregate = summary.get("aggregate") or {}
    if aggregate.get("runs_ok"):
        lines.append(
            f"汇总: {aggregate['runs_ok']}/{aggregate['runs_total']} 次成功, "
            f"avg_inference_ms 均值 {aggregate.get('avg_inference_ms_mean')}ms, "
            f"P50 均值 {aggregate.get('latency_p50_ms_mean')}ms, "
            f"P95 均值 {aggregate.get('latency_p95_ms_mean')}ms"
        )
    checks = summary.get("checks") or {}
    consistency = checks.get("repeat_consistency") or {}
    lines.append(
        "重复一致性(id/pred_label/confidence): "
        f"{'通过' if consistency.get('ok') else '未通过'}"
    )
    format_check = checks.get("format_check") or {}
    lines.append(
        "格式检查(evaluate_sample --check-only): "
        f"{'通过' if format_check.get('ok') else '未通过'}"
    )
    verbatim = checks.get("ids_verbatim") or {}
    verbatim_text = "通过" if verbatim.get("ok") else "未通过"
    if verbatim.get("leading_zero_loss"):
        verbatim_text += "（前导零丢失）"
    lines.append(f"输出 ID 与输入逐字一致: {verbatim_text}")
    for problem in (consistency.get("problems") or [])[:5]:
        lines.append(f"  ! {problem}")
    lines.append(f"结论: {'验收通过' if summary.get('passed') else '验收未通过'}")
    for error in (summary.get("errors") or [])[:10]:
        lines.append(f"  - {error}")
    lines.append(f"产物: {summary.get('out_dir')}")
    return "\n".join(lines)


def _finalize(summary: dict, exit_code: int) -> int:
    """写 summary.json / summary.txt，打印可读摘要，返回退出码。"""
    summary["passed"] = exit_code == 0
    summary["aggregate"] = aggregate_runs(summary["runs"])
    out_dir = Path(summary["out_dir"])
    _write_json(out_dir / "summary.json", summary)
    readable = build_readable_summary(summary)
    (out_dir / "summary.txt").write_text(readable + "\n", encoding="utf-8")
    print(readable)
    if summary["errors"]:
        print("失败原因:\n- " + "\n- ".join(summary["errors"]), file=sys.stderr)
    return exit_code


# ---------------------------------------------------------------- 入口


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="本机 PK 预检与一键验收（口径见 docs/PK_ACCEPTANCE.md）"
    )
    parser.add_argument("--input", help="输入 CSV（id,review 两列；验收必填）")
    parser.add_argument(
        "--probe-worker",
        action="store_true",
        help="仅校验本机 worker：0 符合封版，1 已占用但不符合，3 没有监听",
    )
    parser.add_argument("--repeat", type=int, default=3, help="预测次数（默认 3）")
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="推理设备（默认 cuda）",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="启动服务时追加 --cuda-graph（路线A；复用服务时校验其已启用）",
    )
    parser.add_argument(
        "--port", type=int, default=SERVICE_PORT, help="常驻推理服务端口（默认 8766）"
    )
    parser.add_argument(
        "--service-timeout",
        type=float,
        default=600.0,
        help="等待服务 /health 就绪的秒数（默认 600）",
    )
    parser.add_argument(
        "--predict-timeout",
        type=float,
        default=600.0,
        help="单次预测请求超时秒数（默认 600）",
    )
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat 必须 >= 1")
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须在 1..65535 之间")
    if not args.probe_worker and args.input is None:
        parser.error("验收必填 --input")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.probe_worker:
        try:
            if not _port_listening(args.port):
                return 3
            info = _verify_worker(args.device, args.cuda_graph, args.port)
        except PkCheckError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"worker 封版校验通过（accel_mode={info.get('accel_mode')}）")
        return 0
    input_path = Path(args.input).resolve()
    out_dir = _new_acceptance_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "schema": "pk_acceptance_summary_v1",
        "created_at_utc": _utc_now_iso(),
        "out_dir": str(out_dir),
        "repeat": args.repeat,
        "device": args.device,
        "cuda_graph": args.cuda_graph,
        "input": {"path": str(input_path)},
        "assets": [],
        "runtime": {},
        "service": None,
        "runs": [],
        "aggregate": {},
        "checks": {},
        "errors": [],
        "passed": False,
    }
    proc: subprocess.Popen | None = None
    started_by_script = False
    exit_code = 1
    try:
        # ---- 阶段 1：预检（不加载模型）----
        if not _dir_writable(out_dir):
            raise PkCheckError(f"输出目录不可写: {out_dir}")
        summary["input"].update(check_input_csv(input_path))
        summary["assets"] = check_assets(REPO_ROOT)
        summary["runtime"] = check_runtime(args.device)
        print(
            f"[1/4] 预检通过: 输入 {summary['input']['rows']} 行"
            f"（空评论 {summary['input']['empty_reviews']}），"
            f"资产 {len(summary['assets'])} 项，运行时 OK"
        )

        # ---- 阶段 2：常驻推理服务（复用或子进程启动）----
        service_log = out_dir / "service.log"
        proc, info = ensure_service(
            args.device, args.cuda_graph, args.port, args.service_timeout, service_log
        )
        started_by_script = proc is not None
        summary["service"] = service_summary(
            info,
            reused=proc is None,
            launcher_pid=proc.pid if proc is not None else None,
            log_path=service_log if started_by_script else None,
        )
        start_text = summary["service"].get("start_elapsed_sec")
        print(
            f"[2/4] 服务就绪: {'复用已有服务' if proc is None else f'脚本启动(pid={proc.pid})'}, "
            f"device={info.get('device')}, accel_mode={info.get('accel_mode')}"
            + (f", 启动 {start_text}s" if start_text is not None else "")
        )

        # ---- 阶段 3：repeat 次预测 ----
        content_sha256 = hashlib.sha256(
            input_path.read_text(encoding="utf-8-sig").encode("utf-8")
        ).hexdigest()
        run_csvs: list[Path] = []
        for index in range(1, args.repeat + 1):
            try:
                record = run_predict_once(
                    index,
                    input_path,
                    content_sha256,
                    out_dir,
                    args.port,
                    args.predict_timeout,
                )
                record["service_start_elapsed_sec"] = summary["service"].get(
                    "start_elapsed_sec"
                )
                summary["runs"].append(record)
                run_csvs.append(out_dir / record["csv"])
                print(
                    f"[3/4] run {index}/{args.repeat}: 墙钟 {record['total_wall_sec']}s, "
                    f"推理 {record['inference_sec']}s "
                    f"(avg {record['avg_inference_ms']}ms, "
                    f"P50 {record['latency_p50_ms']}ms, P95 {record['latency_p95_ms']}ms)"
                )
            except PkCheckError as exc:
                summary["runs"].append({"index": index, "error": str(exc)})
                raise PkCheckError(
                    f"第 {index}/{args.repeat} 次预测失败: {exc}"
                ) from exc
        if not run_csvs:
            raise PkCheckError("没有任何成功的预测运行")

        # ---- 阶段 4：一致性/格式/ID 校验 ----
        comparison = compare_runs(input_path, run_csvs)
        summary["checks"]["repeat_consistency"] = {
            "ok": comparison["consistent"] and len(run_csvs) == args.repeat,
            "compared_runs": len(run_csvs),
            "columns": ["id", "pred_label", "confidence"],
            "problems": comparison["problems"],
        }
        summary["checks"]["ids_verbatim"] = {
            "ok": comparison["ids_verbatim_ok"],
            "leading_zero_loss": comparison["leading_zero_loss"],
            "problems": comparison["problems"],
        }
        if not comparison["consistent"]:
            summary["errors"].append("各次预测的 id/pred_label/confidence 不一致")
        if not comparison["ids_verbatim_ok"]:
            message = "输出 id 与输入无法逐字一致"
            if comparison["leading_zero_loss"]:
                message += "（前导零丢失）"
            summary["errors"].append(message)
        format_result = check_format(input_path, run_csvs, out_dir)
        summary["checks"]["format_check"] = format_result
        if not format_result["ok"]:
            summary["errors"].append("格式检查未通过（evaluate_sample --check-only）")
        print(
            f"[4/4] 校验: 一致性 {summary['checks']['repeat_consistency']['ok']}, "
            f"格式 {format_result['ok']}, "
            f"ID 逐字 {summary['checks']['ids_verbatim']['ok']}"
        )
        exit_code = 0 if not summary["errors"] else 1
    except PkCheckError as exc:
        summary["errors"].append(str(exc))
        exit_code = 1
    except Exception as exc:  # noqa: BLE001 — 意外异常也要留 summary 与日志
        summary["errors"].append(f"未预期异常 {type(exc).__name__}: {exc}")
        exit_code = 1
    finally:
        if started_by_script and proc is not None:
            try:
                stop_service(proc)
            except (OSError, subprocess.TimeoutExpired, PkCheckError) as exc:
                summary["errors"].append(f"回收自有 worker 失败: {exc}")
                exit_code = 1
            else:
                service_record = summary.get("service")
                if isinstance(service_record, dict):
                    service_record["stopped_by_script"] = True
    return _finalize(summary, exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
