"""独立常驻推理服务（127.0.0.1:8766）：启动加载并预热一次，单任务锁。

可视化工作台（visualization/server.py，端口 8765）与 CLI 客户端
（scripts/predict_remote.py）共用的推理后端，见 docs/VISUALIZATION_PROTOCOL.md：

- 只监听 127.0.0.1:8766；模型、校准、阈值与预测逻辑完全复用 ``predict``
  模块的预加载扩展，不实现第二套推理；
- 启动时 ``load_run`` + ``warmup_agent`` 各一次，服务启动的模型加载/预热
  耗时记录在 /info 与每次运行写出的 meta（``service_warmup_sec`` 等）；
- 可选路线A加速（``cuda_graph=True``，默认关闭）：启动时（load_head +
  model.eval + 预热之后）构建 ``cuda_graph.CudaGraphRunner`` 并一次性捕获
  N=2 长度桶，捕获耗时单列 ``cuda_graph_capture_sec``；捕获失败整体回退
  eager（accel_mode/fallback_reason 记录在 /info、meta 与 run_meta），
  服务不因此降级；
- POST /predict（body: ``{filename, content, mode}``，mode=sample/formal）：
  每次运行创建 ``artifacts/ui_runs/<run_id>/``，保存输入副本与 SHA-256，
  调用 ``predict_csv``（预加载复用）生成与单次 CLI 完全同格式的输出 CSV
  与 meta；meta 保留原 7 个固定键并追加 ``model_reused=true``、运行模式
  与服务启动耗时，``run_meta.json`` 记录输入哈希、分项计时与产物路径；
- 单任务锁：同一时刻只跑一个预测，冲突请求返回 409；
- GET /health、GET /info 用于探活与服务信息；错误输入返回清晰 4xx，
  未预期异常返回 ``类型: 消息`` 的可诊断 500。

启动（模型加载在 uvicorn lifespan 中进行，完成前端口不接受请求）：

    uv run python src/inference_service.py                # 默认 artifacts/final/laya
    uv run python src/inference_service.py --device cuda
    uv run python src/inference_service.py --model <本地快照目录>

测试与程序化使用：``create_app(...)`` 返回 FastAPI app，loader/warmer 可注入
假实现（不加载真实模型，见 tests/test_inference_service.py）。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from cuda_graph import CudaGraphRunner
from modeling import snapshot_dir
from predict import (
    enable_offline,
    enable_tf32,
    load_run,
    predict_csv,
    read_prediction_input,
    warmup_agent,
)
from worker_identity import (
    asset_stamps,
    build_identity,
    identity_assets,
    read_run_config,
)

#: 服务固定监听地址与端口（协议约定，不对外网开放）。
SERVICE_HOST = "127.0.0.1"
SERVICE_PORT = 8766

#: POST /predict 允许的运行模式。
PREDICT_MODES = ("sample", "formal")

#: meta 追加字段的固定说明（解释 model_load_sec 的预加载口径，见协议计时节）。
MODEL_REUSED_NOTE = (
    "常驻服务复用：模型已于服务启动时加载并预热，本次运行未重新加载；"
    "model_load_sec 记录服务启动时的加载耗时（含预加载口径），"
    "不重复计入本次运行墙钟"
)

# 默认路径一律由本文件位置推导，不依赖当前工作目录。
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = _REPO_ROOT / "artifacts" / "final" / "laya"
DEFAULT_CACHE_DIR = _REPO_ROOT / "artifacts" / "hf_cache"
DEFAULT_RUNS_ROOT = _REPO_ROOT / "artifacts" / "ui_runs"

Loader = Callable[[Any, Any, str | None], tuple[Any, dict, float, float]]
Warmer = Callable[[Any, dict, float], float]


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """写 UTF-8 JSON（indent=2 + 尾随换行，与 submission_io.write_meta 同格式）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


class PredictRequest(BaseModel):
    """POST /predict 请求体：``{filename, content, mode}``。"""

    filename: str
    content: str
    mode: Literal["sample", "formal"]

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("filename 不能为空")
        if "/" in value or "\\" in value or ".." in value:
            raise ValueError(f"filename 必须是纯文件名，不能含路径分隔符: {value!r}")
        if not value.lower().endswith(".csv"):
            raise ValueError(f"filename 必须以 .csv 结尾（输入为 CSV 文本）: {value!r}")
        if not value[:-4].strip():
            raise ValueError(f"filename 缺少主名: {value!r}")
        if len(value.encode("utf-8")) > 200:
            raise ValueError("filename 过长（UTF-8 编码后超过 200 字节）")
        return value


class PredictResponse(BaseModel):
    """POST /predict 响应：UI 与 CLI 共用的稳定结构。

    ``summary`` 为 ``predict_csv`` 的运行摘要（含 ``model_reused=True`` 与
    ``meta_content``）；``paths``/``timing`` 为产物绝对路径与分项计时。
    """

    run_id: str
    mode: str
    status: str
    input_filename: str
    input_sha256: str
    rows: int
    paths: dict[str, str]
    timing: dict[str, float]
    summary: dict[str, Any]


class InferenceService:
    """常驻推理服务的共享状态：一次性加载 + 单任务锁 + 运行目录管理。

    ``loader``/``warmer`` 可注入假实现用于测试（签名与 ``predict.load_run`` /
    ``predict.warmup_agent`` 一致）；缺省使用真实实现。
    """

    def __init__(
        self,
        model_dir: str | Path,
        run_dir: str | Path,
        device: str | None = None,
        repo_root: str | Path | None = None,
        batch_size: int = 1,
        tf32: bool = False,
        warmup: bool = True,
        cuda_graph: bool = False,
        runs_root: str | Path | None = None,
        loader: Loader | None = None,
        warmer: Warmer | None = None,
        port: int = SERVICE_PORT,
    ) -> None:
        if batch_size not in (1, 2):
            raise ValueError(f"batch_size 只允许 1 或 2，得到 {batch_size}")
        self.model_dir = Path(model_dir)
        self.run_dir = Path(run_dir)
        self.device = device
        self.port = port
        self.repo_root = Path(repo_root) if repo_root is not None else _REPO_ROOT
        self.batch_size = batch_size
        self.tf32 = tf32
        self.warmup = warmup
        self.cuda_graph = cuda_graph
        self.runs_root = Path(runs_root) if runs_root is not None else DEFAULT_RUNS_ROOT
        self._loader = loader
        self._warmer = warmer
        self._lock = threading.Lock()
        self._counter_lock = threading.Lock()
        self._run_counter = 0
        self.started_at = time.time()
        self.ready = False
        self.startup_error: str | None = None
        self.agent: Any = None
        self.run_config: dict[str, Any] = {}
        self.temperature: float | None = None
        self.worker_identity: dict | None = None
        self.graph_runner: CudaGraphRunner | None = None
        self._startup_load_seconds = 0.0
        self.timings: dict[str, float] = {}
        self.runs_completed = 0
        self.runs_failed = 0

    # ------------------------------------------------------------- 生命周期

    def startup(self) -> None:
        """加载模型并预热一次；失败时记录 startup_error 并保持降级服务。

        故意不向 lifespan 抛出异常：加载失败时服务仍监听端口，/health 返回
        status=error、/predict 返回 503，便于 UI 与 CLI 显示可诊断信息。
        """
        if self.ready:
            return
        t0 = time.perf_counter()
        enable_offline()
        try:
            identity = None
            self.model_dir = self.model_dir.resolve()
            self.run_dir = self.run_dir.resolve()
            if self._loader is None:
                initial_config = read_run_config(self.run_dir)
                assets = identity_assets(
                    self.model_dir, self.run_dir, self.repo_root, initial_config
                )
                stamps = asset_stamps(assets)
            loader = self._loader if self._loader is not None else load_run
            agent, run_config, temperature, load_seconds = loader(
                self.model_dir, self.run_dir, self.device
            )
            if self._loader is None:
                identity = build_identity(
                    self.model_dir,
                    self.run_dir,
                    assets,
                    run_config,
                    temperature,
                    getattr(agent, "revision", None),
                )
                if run_config != initial_config or asset_stamps(assets) != stamps:
                    raise RuntimeError(
                        "封版资产在加载期间发生变化；请停止更新资产后重启 worker"
                    )
            if self.tf32:
                enable_tf32()
            warmer = self._warmer if self._warmer is not None else warmup_agent
            warmup_seconds = (
                warmer(agent, run_config, temperature) if self.warmup else 0.0
            )
            # 路线A（可选）：load_head + model.eval + 预热完成后一次性捕获，
            # 捕获耗时单列；失败由 runner 内部回退 eager，服务照常就绪。
            graph_capture_sec = 0.0
            if self.cuda_graph:
                t_capture = time.perf_counter()
                try:
                    runner = CudaGraphRunner(
                        agent.model,
                        agent.tok,
                        agent.device,
                        max_len=int(run_config["max_len"]),
                        head_max_len=int(run_config["head_max_len"]),
                    )
                    runner.capture()
                    self.graph_runner = runner
                except Exception as exc:  # noqa: BLE001 — 加速失败保持 eager
                    print(
                        f"CUDA Graph 初始化失败（保持 eager）: "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                graph_capture_sec = time.perf_counter() - t_capture
            self.agent = agent
            self.run_config = run_config
            self.temperature = float(temperature)
            self.worker_identity = identity
            self._startup_load_seconds = float(load_seconds)
            self.timings = {
                "model_load_sec": round(float(load_seconds), 3),
                "warmup_sec": round(float(warmup_seconds), 4),
                "startup_total_sec": round(time.perf_counter() - t0, 4),
            }
            if self.cuda_graph:
                self.timings["cuda_graph_capture_sec"] = round(graph_capture_sec, 4)
            self.ready = True
            accel_note = (
                f", cuda_graph={self.graph_runner.accel_mode}"
                if self.graph_runner is not None
                else ""
            )
            print(
                f"推理服务就绪: http://{SERVICE_HOST}:{self.port} "
                f"(加载 {self.timings['model_load_sec']}s, "
                f"预热 {self.timings['warmup_sec']}s{accel_note})",
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - 降级服务需要保留诊断信息
            self.startup_error = f"{type(exc).__name__}: {exc}"
            print(
                f"推理服务启动失败: {self.startup_error}", file=sys.stderr, flush=True
            )

    @property
    def busy(self) -> bool:
        """单任务锁是否被占用（同一时刻只跑一个预测）。"""
        return self._lock.locked()

    def _new_run_id(self, mode: str) -> str:
        with self._counter_lock:
            self._run_counter += 1
            seq = self._run_counter
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        return f"{stamp}-{seq:04d}-{mode}-{uuid.uuid4().hex[:6]}"

    # ------------------------------------------------------------- 预测执行

    def run_prediction(self, request: PredictRequest) -> dict[str, Any]:
        """单任务锁保护下的完整预测；冲突立即返回 409，不排队。"""
        if not self.ready:
            detail = "推理服务未就绪"
            if self.startup_error:
                detail += f"（启动失败: {self.startup_error}）"
            raise HTTPException(status_code=503, detail=detail)
        if not self._lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409,
                detail="已有预测任务在运行（单任务锁），请等待当前任务完成后重试",
            )
        try:
            return self._execute(request)
        finally:
            self._lock.release()

    def _execute(self, request: PredictRequest) -> dict[str, Any]:
        run_id = self._new_run_id(request.mode)
        run_path = self.runs_root / run_id
        run_path.mkdir(parents=True, exist_ok=False)
        t_total = time.perf_counter()
        input_bytes = request.content.encode("utf-8")
        input_sha256 = hashlib.sha256(input_bytes).hexdigest()
        input_path = run_path / request.filename
        stem = request.filename[:-4]
        output_csv = run_path / f"{stem}_output.csv"
        error: dict[str, str] | None = None
        rows = 0
        validation_sec: float | None = None
        summary: dict[str, Any] | None = None
        try:
            # 输入副本：保存客户端原样内容，不覆盖任何原文件
            input_path.write_bytes(input_bytes)
            t_valid = time.perf_counter()
            df = read_prediction_input(input_path)  # 与 predict 同一实现
            validation_sec = time.perf_counter() - t_valid
            rows = len(df)
            summary = predict_csv(
                self.model_dir,
                self.run_dir,
                input_path,
                output_csv,
                batch_size=self.batch_size,
                warmup=False,  # 预热已在服务启动时完成
                tf32=self.tf32,
                repo_root=self.repo_root,
                preloaded_agent=self.agent,
                preloaded_run_config=self.run_config,
                preloaded_temperature=self.temperature,
                preloaded_load_seconds=self._startup_load_seconds,
                graph_runner=self.graph_runner,
            )
        except Exception as exc:  # noqa: BLE001 - 统一映射为可诊断 4xx/5xx
            error = {"type": type(exc).__name__, "message": str(exc)}
        total_wall_sec = time.perf_counter() - t_total

        paths: dict[str, str] = {
            "run_dir": str(run_path),
            "input": str(input_path),
        }
        if summary is not None:
            paths["csv"] = str(Path(summary["output"]))
            paths["meta"] = str(Path(summary["meta"]))
            paths["run_meta"] = str(Path(summary["meta"]).with_name("run_meta.json"))
        service_startup: dict[str, Any] = {
            "started_at_utc": datetime.fromtimestamp(self.started_at, UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "model_load_sec": self.timings.get("model_load_sec"),
            "warmup_sec": self.timings.get("warmup_sec"),
            "startup_total_sec": self.timings.get("startup_total_sec"),
        }
        if self.graph_runner is not None:
            # 路线A启用时追加：加速模式与启动捕获耗时（单列）
            service_startup["accel_mode"] = self.graph_runner.accel_mode
            service_startup["cuda_graph_capture_sec"] = self.timings.get(
                "cuda_graph_capture_sec"
            )
        run_record: dict[str, Any] = {
            "run_id": run_id,
            "mode": request.mode,
            "status": "error" if error else "ok",
            "created_at_utc": _utc_now_iso(),
            "input": {
                "filename": request.filename,
                "sha256": input_sha256,
                "bytes": len(input_bytes),
            },
            "rows": rows,
            "paths": paths,
            "timing": {
                "format_validation_sec": round(validation_sec, 4)
                if validation_sec is not None
                else None,
                "inference_sec": summary["meta_content"]["inference_sec"]
                if summary is not None
                else None,
                "total_wall_sec": round(total_wall_sec, 4),
            },
            "model_reused": True,
            "service_startup": service_startup,
            "error": error,
        }
        try:
            _write_json(run_path / "run_meta.json", run_record)
        except Exception as exc:  # noqa: BLE001 - 记录失败不得掩盖原始错误
            print(
                f"run_meta.json 写入失败（{type(exc).__name__}: {exc}）",
                file=sys.stderr,
                flush=True,
            )

        if error is not None:
            self.runs_failed += 1
            message = f"{error['type']}: {error['message']}"
            if error["type"] in _CLIENT_ERROR_TYPES:
                raise HTTPException(status_code=400, detail=message)
            raise HTTPException(status_code=500, detail=f"推理失败: {message}")

        self.runs_completed += 1
        if summary is None:  # 不可达：error 路径已在上方抛出（类型收窄）
            raise HTTPException(status_code=500, detail="内部状态错误：无预测摘要")
        meta = dict(summary["meta_content"])
        meta.update(
            {
                "model_reused": True,
                "model_reused_note": MODEL_REUSED_NOTE,
                "mode": request.mode,
                "run_id": run_id,
                "input_filename": request.filename,
                "input_sha256": input_sha256,
                "service_warmup_sec": self.timings.get("warmup_sec"),
                "service_startup_sec": self.timings.get("startup_total_sec"),
            }
        )
        if self.graph_runner is not None:
            meta["accel_mode"] = self.graph_runner.accel_mode
        _write_json(Path(summary["meta"]), meta)  # 保留原 7 键并追加服务字段
        summary["meta_content"] = meta
        summary["mode"] = request.mode
        summary["run_id"] = run_id
        timing = {
            "format_validation_sec": round(validation_sec or 0.0, 4),
            "inference_sec": float(meta["inference_sec"]),
            "total_wall_sec": round(total_wall_sec, 4),
        }
        return {
            "run_id": run_id,
            "mode": request.mode,
            "status": "ok",
            "input_filename": request.filename,
            "input_sha256": input_sha256,
            "rows": rows,
            "paths": paths,
            "timing": timing,
            "summary": summary,
        }


#: 输入/格式类异常类型名 → 400；其余异常 → 可诊断 500。
_CLIENT_ERROR_TYPES = {"ValueError", "UnicodeDecodeError", "ParserError"}


def create_app(
    model_dir: str | Path | None = None,
    run_dir: str | Path | None = None,
    device: str | None = None,
    repo_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    batch_size: int = 1,
    tf32: bool = False,
    warmup: bool = True,
    cuda_graph: bool = False,
    runs_root: str | Path | None = None,
    loader: Loader | None = None,
    warmer: Warmer | None = None,
    port: int = SERVICE_PORT,
    launch_id: str | None = None,
) -> FastAPI:
    """构建常驻推理服务 app：模型加载/预热发生在 lifespan 启动阶段。

    ``cuda_graph=True``（路线A，默认关闭）在启动预热完成后捕获 N=2 长度桶
    的 CUDA Graph；失败整体回退 eager，见 ``cuda_graph.CudaGraphRunner``。
    """
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    resolved_run_dir = Path(run_dir) if run_dir is not None else DEFAULT_RUN_DIR
    if model_dir is not None:
        resolved_model_dir = Path(model_dir)
    else:
        resolved_model_dir = snapshot_dir(
            Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        )
    service = InferenceService(
        model_dir=resolved_model_dir,
        run_dir=resolved_run_dir,
        device=device,
        repo_root=root,
        batch_size=batch_size,
        tf32=tf32,
        warmup=warmup,
        cuda_graph=cuda_graph,
        runs_root=runs_root,
        loader=loader,
        warmer=warmer,
        port=port,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.startup()
        yield

    app = FastAPI(
        title="酒店评论情感判断 · 常驻推理服务",
        description="本地推理后端（127.0.0.1:8766）：启动加载并预热一次，"
        "单任务锁；预测逻辑复用 predict 模块。",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.service = service

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request, exc):
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"{type(exc).__name__}: {exc}",
                "path": str(request.url.path),
            },
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok" if service.ready else "error",
            "ready": service.ready,
            "busy": service.busy,
            "model_loaded": service.agent is not None,
            "uptime_sec": round(time.time() - service.started_at, 3),
            "startup_error": service.startup_error,
        }

    @app.get("/info")
    def info() -> dict[str, Any]:
        cfg = service.run_config
        payload: dict[str, Any] = {
            "service": "inference",
            "pid": os.getpid(),
            "launch_id": launch_id,
            "worker_identity": service.worker_identity,
            "host": SERVICE_HOST,
            "port": service.port,
            "ready": service.ready,
            "busy": service.busy,
            "device": str(getattr(service.agent, "device", None) or service.device),
            "model_dir": str(service.model_dir),
            "run_dir": str(service.run_dir),
            "runs_root": str(service.runs_root),
            "batch_size": service.batch_size,
            "tf32": service.tf32,
            "warmup_at_startup": service.warmup,
            "cuda_graph_enabled": service.cuda_graph,
            "accel_mode": (
                service.graph_runner.accel_mode
                if service.graph_runner is not None
                else "eager"
            ),
            "temperature": service.temperature,
            "inference_option_order": cfg.get("inference_option_order", "current"),
            "decision_threshold": cfg.get("decision_threshold", 0.5),
            "allow_tf32": cfg.get("allow_tf32", False),
            "fusion": cfg.get("fusion"),
            "startup_timings": service.timings,
            "started_at_utc": datetime.fromtimestamp(service.started_at, UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "uptime_sec": round(time.time() - service.started_at, 3),
            "runs_completed": service.runs_completed,
            "runs_failed": service.runs_failed,
            "startup_error": service.startup_error,
        }
        if service.graph_runner is not None:
            payload["cuda_graph"] = service.graph_runner.status()
        return payload

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> dict[str, Any]:
        # 同步端点：FastAPI 自动放入线程池，单任务锁保证同一时刻只跑一个预测
        return service.run_prediction(request)

    return app


def main(argv: list[str] | None = None) -> int:
    """启动入口：解析 CLI 参数并常驻运行（仅监听 127.0.0.1:8766）。"""
    import argparse

    parser = argparse.ArgumentParser(
        description="启动常驻推理服务（127.0.0.1:8766，启动时加载并预热一次）"
    )
    parser.add_argument("--host", default=SERVICE_HOST)
    parser.add_argument("--port", type=int, default=SERVICE_PORT)
    parser.add_argument("--launch-id", type=uuid.UUID, help=argparse.SUPPRESS)
    parser.add_argument("--device", default=None, help="cuda/cpu，默认自动")
    parser.add_argument(
        "--model", default=None, help="显式本地快照目录；默认由 --cache-dir 解析"
    )
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--batch-size", type=int, default=1, choices=[1, 2])
    parser.add_argument(
        "--tf32", action="store_true", help="启用 TF32（默认 FP32 highest）"
    )
    parser.add_argument(
        "--no-warmup", action="store_true", help="跳过启动预热（默认预热）"
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="启用路线A：启动时按 N=2 长度桶捕获 CUDA Graph（默认 eager）",
    )
    parser.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    args = parser.parse_args(argv)

    if args.host != SERVICE_HOST:
        print(
            f"警告：协议要求只监听 {SERVICE_HOST}，当前 --host {args.host}",
            file=sys.stderr,
        )
    app = create_app(
        model_dir=args.model,
        run_dir=args.run_dir,
        device=args.device,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        tf32=args.tf32,
        warmup=not args.no_warmup,
        cuda_graph=args.cuda_graph,
        runs_root=args.runs_root,
        port=args.port,
        launch_id=str(args.launch_id) if args.launch_id is not None else None,
    )
    print(
        f"推理服务启动中: http://{args.host}:{args.port}（Ctrl+C 停止）",
        file=sys.stderr,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
