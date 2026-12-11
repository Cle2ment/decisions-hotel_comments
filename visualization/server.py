"""可视化界面服务：FastAPI 静态托管 + 只读分析 API + 常驻推理服务代理。

边界（docs/VISUALIZATION_PROTOCOL.md）：

- 仅监听 ``127.0.0.1:8765``；**不加载模型、不修改任何预测逻辑、不生成指标**。
- 分析数据全部来自 ``ui_data``（最终 artifacts，禁止手填）；服务层只做路由、
  参数校验与错误转译，非法参数 → 400、产物缺失 → 500、运行不存在 → 404，
  统一返回 ``{"error": "<可读中文信息>"}``。
- 运行历史 ``GET /api/runs``：只读扫描 ``artifacts/ui_runs/*/run_state.json``
  返回摘要列表（按创建时间倒序；``limit`` 默认 20、最大 100；目录或状态缺失
  返回空列表，单个损坏记录跳过并记日志，不让接口失败，不改写任何运行产物）。
- 预测运行代理到常驻推理服务 ``http://127.0.0.1:8766/predict``（单任务锁）；
  每次运行写入 ``artifacts/ui_runs/<run_id>/``：``input.csv`` 副本（含 SHA-256）、
  worker 产物（``output.csv`` / ``output.csv.meta.json``）、``run_state.json``
  状态与计时、``worker_response.json`` 原始响应（便于排障）。
- FastAPI / uvicorn 延迟导入：未安装时本模块纯函数仍可导入与测试；
  真实启动由主代理统一验收。

worker 契约（``POST {WORKER_URL}``，与 predict_remote CLI 同一服务）：

- 请求 JSON：``{filename, content, mode, run_id, input_path, output_dir}``；
  其中 ``{filename, content, mode}`` 与浏览器上传形状一致，``run_id``、
  ``input_path``、``output_dir`` 为附加上下文（worker 可忽略或直接使用）。
- 响应（``apply_worker_result`` 自动识别四种形态，服务不改写任何产物）：
  1. 结构化路径（inference_service 真实形状）：``{"status": "ok", "paths":
     {"csv": ..., "meta": ...}, "timing": {...}, "summary": {...}}``；
     ``output.csv`` / ``output.csv.meta.json`` 分别按字节复制自
     ``paths.csv`` / ``paths.meta``（meta 不做 ``<csv>.meta.json`` 后缀猜测），
     ``run_id``/``mode``/``rows``/``timing``/``summary``（含 meta_content、
     model_reused）verbatim 存入 run_state 的 ``summary.worker``；
  2. 内联：``{"output_csv": "<csv 文本>", "meta": {...} | "<json 文本>"}``；
  3. 扁平磁盘路径：``{"output_path": "...", "meta_path": "..."}``（按字节复制）；
  4. worker 已直接写入 ``output_dir``：返回 ``{"ok": true, ...}`` 即可。
- 失败：``{"ok": false, "error": "..."}``、``status != "ok"`` 或 HTTP ≥ 400；
  错误信息透传给前端。

运行状态机：``pending → running → success | failed``；服务重启时把遗留的
``pending/running``（不同进程号）标记为 ``interrupted``，避免永久卡在运行中。
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

# --- 路径与模块导入（全部基于 __file__，不依赖当前工作目录） ----------------------

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_ARTIFACTS_ROOT = _REPO_ROOT / "artifacts"
_RUNS_ROOT = _ARTIFACTS_ROOT / "ui_runs"
_SRC_DIR = _REPO_ROOT / "code" / "src"


def _ensure_src_on_path() -> None:
    """把 code/src 加入 sys.path（扁平模块布局），保证 ui_data 可导入。"""
    if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))


_ensure_src_on_path()
try:
    import ui_data
except ImportError as exc:  # pragma: no cover - 仅在仓库结构被破坏时触发
    raise ImportError(f"无法导入 ui_data（期望位于 {_SRC_DIR}）：{exc}") from exc

# HTTP Request 类型必须在模块顶层可解析：FastAPI 用 get_type_hints 按函数
# __globals__ 解析注解字符串（本模块启用 from __future__ import annotations），
# 局部作用域导入的 Request 会被误判为必填 query 参数（422 missing query request）。
# starlette 随 fastapi 安装；缺失时置 None（纯函数/测试环境），create_app 内
# 会先因 fastapi 缺失给出可读错误，不会走到路由定义。
try:
    from starlette.requests import Request as StarletteRequest
except ImportError:  # pragma: no cover - fastapi 未安装的纯函数/测试环境
    StarletteRequest = None

# --- 常量 --------------------------------------------------------------------------

HOST = "127.0.0.1"
PORT = 8765
WORKER_URL = "http://127.0.0.1:8766/predict"
#: worker 调用超时（秒）：需覆盖冷启动模型加载（~10s）与 120 条推理（数秒）。
WORKER_TIMEOUT_S = 900.0
#: 上传 CSV 内容大小上限（字节）。
MAX_CONTENT_BYTES = 5 * 1024 * 1024
ALLOWED_MODES = ("sample", "formal")
RUN_STATE_SCHEMA = "hotel-ui/run-state/v1"
#: 运行历史列表（GET /api/runs）默认与最大返回条数。
RUNS_LIST_DEFAULT_LIMIT = 20
RUNS_LIST_MAX_LIMIT = 100

#: 只读扫描遇到损坏运行记录等问题的告警日志（记录但不中断列表接口）。
logger = logging.getLogger(__name__)

#: 下载类型 → (产物文件名, MIME)。
DOWNLOAD_SPEC: dict[str, tuple[str, str]] = {
    "csv": ("output.csv", "text/csv"),
    "meta": ("output.csv.meta.json", "application/json"),
    "input": ("input.csv", "text/csv"),
}

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")

#: 单任务锁状态（进程内；worker 侧另有自己的单任务锁）。
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_RUN: dict = {"run_id": None}


# --- 小工具 ------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def new_run_id() -> str:
    """生成 run_id：``run-YYYYmmdd-HHMMSS-<8位hex>``，可读且天然按时间排序。"""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"run-{stamp}-{uuid.uuid4().hex[:8]}"


def safe_run_dir(runs_root: str | Path, run_id: str) -> Path:
    """校验 run_id 并返回运行目录（拒绝路径穿越）。"""
    if not _RUN_ID_RE.fullmatch(run_id or "") or ".." in run_id:
        raise ValueError(f"run_id 不合法：{run_id!r}")
    return Path(runs_root) / run_id


# --- 上传校验 ----------------------------------------------------------------------


def sanitize_filename(name) -> str:
    """校验上传文件名：非空、不含路径分隔符与 ``..``、长度受限。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("filename 必须是非空字符串")
    cleaned = name.strip()
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or cleaned in (".", ".."):
        raise ValueError(f"filename 不允许包含路径分隔符或 '..'：{name!r}")
    if len(cleaned) > 200:
        raise ValueError("filename 过长（>200 字符）")
    return cleaned


def parse_csv_text(content: str) -> tuple[list[str], int]:
    """校验 CSV 文本结构（表头需含 id/review 且有数据行），返回 (表头, 数据行数)。"""
    parsed = [r for r in csv.reader(io.StringIO(content)) if any(c.strip() for c in r)]
    if not parsed:
        raise ValueError("CSV 内容为空：没有表头也没有数据行")
    header = [cell.strip().lstrip("\ufeff").lower() for cell in parsed[0]]
    missing = [c for c in ("id", "review") if c not in header]
    if missing:
        raise ValueError(
            f"CSV 表头缺少必需列 {missing}，实际表头：{parsed[0]!r}（需要 id,review 两列）"
        )
    n_rows = len(parsed) - 1
    if n_rows <= 0:
        raise ValueError("CSV 只有表头，没有数据行")
    return header, n_rows


def parse_upload_payload(payload) -> dict:
    """校验 ``POST /api/runs`` 请求体 ``{filename, content, mode}``。

    返回 ``{"filename", "content", "mode"}``；非法输入抛 ``ValueError``（可读中文）。
    """
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象（{filename, content, mode}）")
    missing = [k for k in ("filename", "content", "mode") if k not in payload]
    if missing:
        raise ValueError(f"缺少字段 {missing}，需要 {{filename, content, mode}}")
    filename = sanitize_filename(payload["filename"])
    content = payload["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("content 必须是非空 CSV 文本")
    if len(content.encode("utf-8")) > MAX_CONTENT_BYTES:
        raise ValueError(
            f"CSV 内容超过 {MAX_CONTENT_BYTES // (1024 * 1024)} MB 上限，请分批提交"
        )
    mode = payload["mode"]
    if mode not in ALLOWED_MODES:
        raise ValueError(f"mode 只允许 {ALLOWED_MODES}，得到 {mode!r}")
    parse_csv_text(content)
    return {"filename": filename, "content": content, "mode": mode}


# --- 运行目录与状态 ----------------------------------------------------------------


def read_run_state(run_dir: str | Path) -> dict | None:
    """读取 ``run_state.json``；目录或状态文件不存在返回 None。"""
    path = Path(run_dir) / "run_state.json"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_run_state(run_dir: str | Path, state: dict) -> None:
    """原子写 ``run_state.json``（tmp + os.replace）。"""
    run_dir = Path(run_dir)
    tmp = run_dir / "run_state.json.tmp"
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, run_dir / "run_state.json")


def update_run_state(run_dir: str | Path, **fields) -> dict:
    """合并更新运行状态并返回最新状态。"""
    run_dir = Path(run_dir)
    state = read_run_state(run_dir)
    if state is None:
        raise FileNotFoundError(f"运行目录缺少 run_state.json：{run_dir}")
    state.update(fields)
    write_run_state(run_dir, state)
    return state


def create_run(
    runs_root: str | Path,
    filename: str,
    content: str,
    mode: str,
    run_id: str | None = None,
) -> dict:
    """创建运行目录并保存输入副本与初始状态（``status=pending``）。

    写入 ``<runs_root>/<run_id>/input.csv``（字节级原样保存，不覆盖原文件）与
    ``run_state.json``（含 input SHA-256、行数、时间戳、进程号）。
    """
    run_id = run_id or new_run_id()
    run_dir = safe_run_dir(runs_root, run_id)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "input.csv").write_text(content, encoding="utf-8", newline="")
    _header, n_rows = parse_csv_text(content)
    state = {
        "schema": RUN_STATE_SCHEMA,
        "run_id": run_id,
        "mode": mode,
        "filename": filename,
        "status": "pending",
        "created_at": _now_iso(),
        "server_pid": os.getpid(),
        "n_rows": n_rows,
        "input_sha256": sha256_text(content),
        "input_bytes": len(content.encode("utf-8")),
        "summary": None,
        "error": None,
        "started_at": None,
        "finished_at": None,
        "run_dir": str(run_dir),
    }
    write_run_state(run_dir, state)
    return state


def reconcile_stale_runs(runs_root: str | Path) -> list[str]:
    """服务启动时清理遗留运行：不同进程号的 pending/running 标记为 interrupted。"""
    root = Path(runs_root)
    if not root.is_dir():
        return []
    marked: list[str] = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        state = read_run_state(run_dir)
        if (
            state
            and state.get("status") in ("pending", "running")
            and state.get("server_pid") != os.getpid()
        ):
            update_run_state(
                run_dir,
                status="interrupted",
                error="界面服务已重启：该任务在重启前未完成，结果状态未知，请重新提交。",
                finished_at=_now_iso(),
            )
            marked.append(state.get("run_id") or run_dir.name)
    return marked


# --- worker 代理 -------------------------------------------------------------------


class WorkerCallError(RuntimeError):
    """worker HTTP 调用失败（message 已是人类可读中文，直接透传前端）。"""


def worker_error_message(reason, timeout_s: float = WORKER_TIMEOUT_S) -> str:
    """把底层连接异常转成可读中文错误信息。"""
    if isinstance(reason, ConnectionRefusedError):
        return (
            f"推理服务未启动：无法连接 {WORKER_URL}（连接被拒绝）。"
            "请先启动常驻推理服务 code/src/inference_service.py，再重新提交任务。"
        )
    if isinstance(reason, TimeoutError):
        return (
            f"推理服务响应超时（>{timeout_s:.0f}s）：任务已中止。"
            "请确认推理服务进程仍在运行（120 条约需数秒，冷启动加载约需 10s），再重试。"
        )
    return f"推理服务连接失败：{reason!r}（目标 {WORKER_URL}）"


def call_worker(
    payload: dict, url: str = WORKER_URL, timeout: float = WORKER_TIMEOUT_S
) -> dict:
    """同步调用常驻推理服务 ``POST /predict``，返回解析后的 JSON 响应。

    失败统一抛 ``WorkerCallError``（可读中文），调用方直接写入运行状态。
    """
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read()[:500].decode("utf-8", "replace")
        except Exception:
            detail = ""
        raise WorkerCallError(
            f"推理服务返回 HTTP {exc.code}：{detail or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise WorkerCallError(worker_error_message(exc.reason, timeout)) from exc
    except TimeoutError as exc:
        raise WorkerCallError(worker_error_message(exc, timeout)) from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WorkerCallError(
            f"推理服务返回非 JSON 响应（前 200 字节：{raw[:200]!r}）"
        ) from exc


def _count_csv_rows(path: Path) -> tuple[int, list[str]]:
    """统计 CSV 数据行数并返回表头（空行跳过）。"""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    if not rows:
        return 0, []
    return len(rows) - 1, rows[0]


def _copy_worker_artifact(src: str | Path, dst: Path) -> None:
    """按字节复制 worker 产物到运行目录；src 与 dst 为同一文件时跳过（不重写）。"""
    src_path = Path(src)
    if src_path.resolve() != dst.resolve():
        shutil.copyfile(src_path, dst)


def _worker_info_from_response(response: dict) -> dict:
    """提取 worker 响应中的真实关键信息（verbatim，不加工），供 run_state.summary.worker。"""
    keys = (
        "run_id",
        "mode",
        "status",
        "input_filename",
        "input_sha256",
        "rows",
        "paths",
        "timing",
        "summary",
    )
    return {key: response[key] for key in keys if key in response}


def apply_worker_result(
    run_dir: str | Path, response
) -> tuple[str, dict | None, str | None]:
    """识别 worker 响应形态并把产物落进运行目录（字节级保存，不改写内容）。

    支持四种形态（见模块 docstring）：结构化 ``paths.csv``/``paths.meta``
    （inference_service 真实形状，meta 一律取自 ``paths.meta``）、内联
    ``output_csv``、扁平路径 ``output_path``、worker 已写入 run 目录。
    同时把原始响应存为 ``worker_response.json`` 便于排障；成功时把
    ``run_id``/``mode``/``rows``/``timing``/``summary`` 等真实信息 verbatim
    放入 ``summary.worker``（``/api/runs/{id}`` 透传）。
    返回 ``(status, summary, error)``：status ∈ {"success", "failed"}。
    """
    run_dir = Path(run_dir)
    if isinstance(response, dict):
        (run_dir / "worker_response.json").write_text(
            json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    out_path = run_dir / "output.csv"
    meta_path = run_dir / "output.csv.meta.json"
    source: str | None = None

    if isinstance(response, dict):
        inline_csv = response.get("output_csv", response.get("csv"))
        if isinstance(inline_csv, str) and inline_csv.strip():
            out_path.write_text(inline_csv, encoding="utf-8", newline="")
            source = "inline"
            inline_meta = response.get("meta", response.get("meta_json"))
            if isinstance(inline_meta, dict):
                meta_path.write_text(
                    json.dumps(inline_meta, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            elif isinstance(inline_meta, str) and inline_meta.strip():
                meta_path.write_text(inline_meta, encoding="utf-8")
        if source is None:
            # 形态 1：inference_service 真实形状 {"status": "ok", "paths": {...}}；
            # meta 一律来自 paths.meta，不做 <csv>.meta.json 后缀猜测。
            paths = response.get("paths")
            if isinstance(paths, dict):
                csv_src = paths.get("csv")
                if isinstance(csv_src, str) and Path(csv_src).is_file():
                    _copy_worker_artifact(csv_src, out_path)
                    source = "paths"
                    meta_src = paths.get("meta")
                    if isinstance(meta_src, str) and Path(meta_src).is_file():
                        _copy_worker_artifact(meta_src, meta_path)
        if source is None:
            src = response.get("output_path") or response.get("csv_path")
            if isinstance(src, str) and Path(src).is_file():
                _copy_worker_artifact(src, out_path)
                source = "copy"
                meta_src = response.get("meta_path") or (src + ".meta.json")
                if Path(meta_src).is_file():
                    _copy_worker_artifact(meta_src, meta_path)
        if source is None and out_path.is_file():
            source = "worker_files"

    if source is None:
        if isinstance(response, dict) and (
            response.get("ok") is False or response.get("error")
        ):
            message = str(response.get("error") or response)
            return "failed", None, f"推理服务报告失败：{message[:1000]}"
        status_field = response.get("status") if isinstance(response, dict) else None
        if isinstance(status_field, str) and status_field != "ok":
            shown = json.dumps(response, ensure_ascii=False)[:500]
            return (
                "failed",
                None,
                f"推理服务报告失败：status={status_field}，原始响应：{shown}",
            )
        shown = (
            json.dumps(response, ensure_ascii=False)[:500]
            if isinstance(response, dict)
            else repr(response)[:500]
        )
        return (
            "failed",
            None,
            f"推理服务响应缺少预测产物（output.csv 未生成），原始响应：{shown}",
        )

    n_out, header = _count_csv_rows(out_path)
    summary: dict = {
        "n_rows": n_out,
        "header": header,
        "has_meta": meta_path.is_file(),
        "source": source,
    }
    if isinstance(response, dict):
        worker_info = _worker_info_from_response(response)
        if worker_info:
            summary["worker"] = worker_info
    return "success", summary, None


def execute_run(
    run_dir: str | Path, url: str = WORKER_URL, timeout: float = WORKER_TIMEOUT_S
) -> dict:
    """执行一次预测运行：调用 worker、落产物、更新状态与计时（可在线程中运行）。

    状态流转 ``pending → running → success|failed``；耗时字段全部来自
    worker 实测（meta 随产物保存，worker 的 timing/summary 原文存入
    ``summary.worker``），服务端只记录墙钟时间戳，不伪造模型耗时。
    """
    run_dir = Path(run_dir)
    state = read_run_state(run_dir)
    if state is None:
        raise FileNotFoundError(f"运行目录缺少 run_state.json：{run_dir}")
    update_run_state(run_dir, status="running", started_at=_now_iso())
    try:
        # newline="" 保留上传内容的原始换行（SHA-256 与转发的 content 均按原字节口径）
        with (run_dir / "input.csv").open("r", encoding="utf-8", newline="") as f:
            content = f.read()
        payload = {
            "filename": state["filename"],
            "content": content,
            "mode": state["mode"],
            "run_id": state["run_id"],
            "input_path": str(run_dir / "input.csv"),
            "output_dir": str(run_dir),
        }
        response = call_worker(payload, url=url, timeout=timeout)
        if not isinstance(response, dict):
            status, summary, error = (
                "failed",
                None,
                f"推理服务响应必须是 JSON 对象，得到 {type(response).__name__}",
            )
        else:
            status, summary, error = apply_worker_result(run_dir, response)
        update_run_state(
            run_dir, status=status, summary=summary, error=error, finished_at=_now_iso()
        )
    except WorkerCallError as exc:
        update_run_state(
            run_dir, status="failed", error=str(exc), finished_at=_now_iso()
        )
    except Exception as exc:
        update_run_state(
            run_dir,
            status="failed",
            error=f"界面服务内部错误：{type(exc).__name__}: {exc}",
            finished_at=_now_iso(),
        )
    return read_run_state(run_dir) or {}


def status_payload(run_dir: str | Path) -> dict | None:
    """组装 ``GET /api/runs/{run_id}`` 响应；运行不存在返回 None。

    返回：run_state 全量字段 + ``files``（产物存在性与字节数）+ ``downloads``
    （三种产物下载链接）+ 运行中时的 ``elapsed_sec``（墙钟，仅状态展示）。
    """
    run_dir = Path(run_dir)
    state = read_run_state(run_dir)
    if state is None:
        return None
    files = {}
    for name in ("input.csv", "output.csv", "output.csv.meta.json"):
        path = run_dir / name
        files[name] = {
            "exists": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else None,
        }
    run_id = state.get("run_id") or run_dir.name
    payload = dict(state)
    payload["files"] = files
    payload["downloads"] = {
        kind: f"/api/runs/{run_id}/download?kind={kind}" for kind in DOWNLOAD_SPEC
    }
    payload["status_url"] = f"/api/runs/{run_id}"
    if state.get("status") == "running" and state.get("started_at"):
        started = datetime.fromisoformat(state["started_at"])
        payload["elapsed_sec"] = round(
            (datetime.now().astimezone() - started).total_seconds(), 3
        )
    return payload


def resolve_download(run_dir: str | Path, kind: str) -> tuple[Path, str, str]:
    """解析下载请求 → (文件路径, 下载文件名, MIME)；非法 kind / 缺产物报可读错误。"""
    if kind not in DOWNLOAD_SPEC:
        raise ValueError(f"kind 只允许 {sorted(DOWNLOAD_SPEC)}，得到 {kind!r}")
    name, media = DOWNLOAD_SPEC[kind]
    path = Path(run_dir) / name
    if not path.is_file():
        raise FileNotFoundError(
            f"下载产物不存在：{name}（任务可能尚未完成或已失败，请先查询运行状态）"
        )
    return path, f"{Path(run_dir).name}_{name}", media


# --- 运行历史列表（GET /api/runs，只读） --------------------------------------------


def _run_history_item(state: dict, run_dir: Path) -> dict:
    """单条运行历史摘要（前端运行历史视图）。

    字段全部取自 ``run_state.json`` 实际内容，不加工：``filename`` 取
    ``state.filename``；``created_at`` 优先 ``state.created_at``，缺失时回退
    ``state.started_at``；``timing``/``summary`` 原样透传（尤其保留完整
    ``summary.worker`` 结构——前端比较耗时走 ``summary.worker.timing``、
    模型复用走 ``summary.worker.summary.model_reused``）。run_state 顶层
    ``timing`` 字段当前版本不写入，存在时原样返回。
    """
    return {
        "run_id": state.get("run_id") or run_dir.name,
        "mode": state.get("mode"),
        "filename": state.get("filename"),
        "status": state.get("status"),
        "created_at": state.get("created_at") or state.get("started_at"),
        "timing": state.get("timing"),
        "summary": state.get("summary"),
    }


def _run_history_sort_key(item: dict) -> tuple[str, str]:
    """运行历史倒序排序键：``created_at`` 缺失或非字符串的记录排最后。

    ``created_at`` 由 ``_now_iso()`` 生成（本机同格式 ISO 时间戳，毫秒 +
    同一时区偏移），字符串倒序即时间倒序；并列时再按 ``run_id`` 排序
    （run_id 本身含创建时间戳，同样保持时间序）。
    """
    created = item.get("created_at")
    return (
        created if isinstance(created, str) else "",
        str(item.get("run_id") or ""),
    )


def list_runs(runs_root: str | Path, limit: int | None = None) -> dict:
    """组装 ``GET /api/runs`` 运行历史列表：``{"items": [...]}``。

    只读扫描 ``runs_root`` 下每个子目录的 ``run_state.json`` 并按创建时间
    倒序返回；不加载模型、不改写任何运行产物。容错规则：

    - ``runs_root`` 缺失或不是目录 → ``{"items": []}``；
    - 子目录缺少 ``run_state.json`` → 跳过该目录；
    - 单个损坏记录（JSON 解析失败 / 非 JSON 对象 / 不可读）→ 跳过并记录
      warning 日志，不影响其余记录；
    - ``limit`` 默认 ``RUNS_LIST_DEFAULT_LIMIT``（20），超过
      ``RUNS_LIST_MAX_LIMIT``（100）时截断到 100，非正整数抛 ``ValueError``
      （路由层转 400）。
    """
    if limit is None:
        limit = RUNS_LIST_DEFAULT_LIMIT
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(
            f"limit 必须是正整数（默认 {RUNS_LIST_DEFAULT_LIMIT}，"
            f"最大 {RUNS_LIST_MAX_LIMIT}），得到 {limit!r}"
        )
    limit = min(limit, RUNS_LIST_MAX_LIMIT)
    root = Path(runs_root)
    if not root.is_dir():
        return {"items": []}
    try:
        run_dirs = [p for p in root.iterdir() if p.is_dir()]
    except OSError as exc:
        logger.warning("扫描运行目录失败，返回空列表：%s（%r）", root, exc)
        return {"items": []}
    items: list[dict] = []
    for run_dir in run_dirs:
        state_path = run_dir / "run_state.json"
        if not state_path.is_file():
            continue  # 目录缺少状态文件：跳过（未损坏，不记告警）
        try:
            state = read_run_state(run_dir)
        except (ValueError, OSError) as exc:
            logger.warning("跳过损坏的运行记录 %s：%r", run_dir, exc)
            continue
        if not isinstance(state, dict):
            logger.warning(
                "跳过损坏的运行记录 %s：run_state.json 不是 JSON 对象", run_dir
            )
            continue
        items.append(_run_history_item(state, run_dir))
    items.sort(key=_run_history_sort_key, reverse=True)
    return {"items": items[:limit]}


def _run_and_release(run_dir: Path) -> None:
    """后台线程入口：执行运行并释放单任务锁。"""
    try:
        execute_run(run_dir)
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_RUN["run_id"] = None


# --- FastAPI 应用（延迟导入，纯函数测试不依赖） ------------------------------------


def create_app():
    """构建 FastAPI 应用；FastAPI/uvicorn 未安装时报可读错误。"""
    try:
        from fastapi import FastAPI
        from fastapi.responses import FileResponse, JSONResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI 未安装：请在 code/ 虚拟环境执行 uv pip install fastapi uvicorn "
            "后重启界面服务（本模块纯函数不依赖 FastAPI，可先行单测）"
        ) from exc

    @asynccontextmanager
    async def lifespan(_app):
        reconcile_stale_runs(_RUNS_ROOT)
        yield

    app = FastAPI(
        title="酒店评论情感判断 · 可视化工作台",
        version="0.1.0",
        lifespan=lifespan,
    )

    def err(status: int, message: str):
        return JSONResponse({"error": message}, status_code=status)

    @app.get("/")
    def index():
        index_html = _STATIC_DIR / "index.html"
        if index_html.is_file():
            return FileResponse(index_html, media_type="text/html")
        return err(503, "前端页面尚未就绪：visualization/static/index.html 不存在")

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/api/overview")
    def api_overview():
        try:
            return ui_data.build_overview(_ARTIFACTS_ROOT)
        except FileNotFoundError as exc:
            return err(500, str(exc))

    @app.get("/api/predictions")
    def api_predictions(
        label: str | None = None,
        prediction: str | None = None,
        result: str | None = None,
        slice: str | None = None,
        search: str | None = None,
        sort_by: str = "id",
        order: str = "asc",
        limit: int | None = None,
    ):
        try:
            return ui_data.build_predictions(
                _ARTIFACTS_ROOT,
                label=label,
                prediction=prediction,
                result=result,
                slice_name=slice,
                search=search,
                sort_by=sort_by,
                order=order,
                limit=limit,
            )
        except ValueError as exc:
            return err(400, str(exc))
        except FileNotFoundError as exc:
            return err(500, str(exc))

    @app.get("/api/analysis")
    def api_analysis():
        try:
            return ui_data.build_analysis(_ARTIFACTS_ROOT)
        except FileNotFoundError as exc:
            return err(500, str(exc))

    @app.get("/api/provenance")
    def api_provenance():
        try:
            return ui_data.build_provenance(_ARTIFACTS_ROOT)
        except FileNotFoundError as exc:
            return err(500, str(exc))

    @app.post("/api/runs")
    async def api_create_run(request: StarletteRequest):
        try:
            payload = await request.json()
        except Exception:
            return err(400, "请求体必须是合法 JSON：{filename, content, mode}")
        try:
            upload = parse_upload_payload(payload)
        except ValueError as exc:
            return err(400, str(exc))
        with _ACTIVE_LOCK:
            current = _ACTIVE_RUN["run_id"]
            if current is not None:
                current_dir = _RUNS_ROOT / current
                current_state = (
                    read_run_state(current_dir) if current_dir.is_dir() else None
                )
                if current_state and current_state.get("status") in (
                    "pending",
                    "running",
                ):
                    return err(
                        409,
                        f"已有任务正在运行（单任务锁）：{current}。"
                        f"请等待其完成（GET /api/runs/{current}）后再提交。",
                    )
                _ACTIVE_RUN["run_id"] = None
            run_id = new_run_id()
            try:
                state = create_run(
                    _RUNS_ROOT,
                    upload["filename"],
                    upload["content"],
                    upload["mode"],
                    run_id,
                )
            except FileExistsError:
                return err(500, "运行目录冲突（run_id 重复），请重试")
            except OSError as exc:
                return err(500, f"写入运行目录失败：{exc}")
            _ACTIVE_RUN["run_id"] = run_id
        threading.Thread(
            target=_run_and_release,
            args=(Path(state["run_dir"]),),
            daemon=True,
            name=f"ui-run-{run_id}",
        ).start()
        return JSONResponse(
            {
                "run_id": run_id,
                "status": "pending",
                "n_rows": state["n_rows"],
                "input_sha256": state["input_sha256"],
                "status_url": f"/api/runs/{run_id}",
            },
            status_code=202,
        )

    @app.get("/api/runs")
    def api_runs_list(limit: int | None = None):
        """运行历史列表：只读扫描 run_state.json，按创建时间倒序。

        ``limit`` 可选（默认 20、最大 100）；非法值 400；目录缺失 200 空列表。
        """
        try:
            return list_runs(_RUNS_ROOT, limit=limit)
        except ValueError as exc:
            return err(400, str(exc))

    @app.get("/api/runs/{run_id}")
    def api_run_status(run_id: str):
        try:
            run_dir = safe_run_dir(_RUNS_ROOT, run_id)
        except ValueError as exc:
            return err(400, str(exc))
        payload = status_payload(run_dir)
        if payload is None:
            return err(404, f"运行不存在：{run_id}")
        return payload

    @app.get("/api/runs/{run_id}/download")
    def api_run_download(run_id: str, kind: str = "csv"):
        try:
            run_dir = safe_run_dir(_RUNS_ROOT, run_id)
        except ValueError as exc:
            return err(400, str(exc))
        try:
            path, filename, media = resolve_download(run_dir, kind)
        except ValueError as exc:
            return err(400, str(exc))
        except FileNotFoundError as exc:
            return err(404, str(exc))
        return FileResponse(path, media_type=media, filename=filename)

    return app


def main() -> None:
    """启动界面服务：``python visualization/server.py``（仅本机回环地址）。"""
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "uvicorn 未安装：请在 code/ 虚拟环境执行 uv pip install fastapi uvicorn 后重试"
        ) from exc
    uvicorn.run(create_app(), host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
