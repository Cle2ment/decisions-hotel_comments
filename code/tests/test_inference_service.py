"""常驻推理服务与预加载复用的集成测试（CPU 假模型，不触 GPU、不联网）。

覆盖（docs/VISUALIZATION_PROTOCOL.md 验收口径）：
- predict_csv 默认冷启动行为不变（摘要不新增键），预加载输出与冷启动一致；
- 服务启动加载/预热计时、meta 的 model_reused 元数据、独立运行目录；
- 错误输入返回清晰 4xx、单任务锁 409、启动失败可诊断；
- predict_remote.py CLI 客户端与 UI 调用同一服务并共享输出。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import uvicorn

import inference_service
from inference_service import SERVICE_HOST, create_app
from modeling import REVISION
from predict import predict_csv
from submission_io import validate_meta
from worker_identity import SNAPSHOT_ASSETS

CODE_ROOT = Path(__file__).resolve().parents[1]

MAX_LEN = 512
HEAD_MAX_LEN = 192
TEMPERATURE = 1.0

CONTENT_2ROWS = "id,review\nS1,房间干净整洁，前台服务热情\nS2,\n"

P_HIGH = float(np.exp(3.0) / (np.exp(3.0) + np.exp(-3.0)))


# ---------------------------------------------------------------- 假模型组件
# 与 test_option_order_inference 同一形状：字符 id 的假 tokenizer +
# 恒定 logits [3, -3] 的假决策头（槽位 0 = positive）。


class _FakeTokenizer:
    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    mask_token = "[MASK]"
    mask_token_id = 4

    def __call__(
        self, text, add_special_tokens=True, truncation=False, max_length=None
    ):
        ids = [ord(c) % 200 + 10 for c in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


class _SlotConstantModel:
    """假决策头：恒定 logits，可注入每次前向的延迟（单任务锁测试用）。"""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls = 0

    def eval(self):
        return self

    def __call__(
        self,
        input_ids,
        attention_mask,
        marker_pos,
        marker_mask,
        qtype,
        detach_encoder=False,
    ):
        import time as _time

        self.calls += 1
        if self.delay:
            _time.sleep(self.delay)
        logits = torch.tensor([[3.0, -3.0]], dtype=torch.float32)
        return logits.repeat(int(input_ids.shape[0]), 1), None


class _FakeAgent:
    def __init__(self, delay: float = 0.0):
        self.model = _SlotConstantModel(delay)
        self.tok = _FakeTokenizer()
        self.device = torch.device("cpu")


def _write_run_dir(tmp_path: Path) -> Path:
    """构造最小 run 目录：config.json + temperature.json（真实格式）。"""
    run_dir = tmp_path / "final_laya"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({"max_len": MAX_LEN, "head_max_len": HEAD_MAX_LEN}),
        encoding="utf-8",
    )
    (run_dir / "temperature.json").write_text(
        json.dumps({"temperature": TEMPERATURE}), encoding="utf-8"
    )
    return run_dir


def _fake_warmer(agent, run_config, temperature) -> float:
    """假预热：不前向，返回固定正秒数（预热口径由真实实现单独验证）。"""
    return 0.0421


def _make_fake_loader(delay: float = 0.0, holder: dict[str, Any] | None = None):
    def loader(model_dir, run_dir, device=None):
        run = Path(run_dir)
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        temperature = float(
            json.loads((run / "temperature.json").read_text(encoding="utf-8"))[
                "temperature"
            ]
        )
        agent = _FakeAgent(delay)
        if holder is not None:
            holder["agent"] = agent
            holder["run_config"] = config
        return agent, config, temperature, 0.5

    return loader


def _make_app(
    runs_root: Path,
    run_dir: Path,
    delay: float = 0.0,
    loader=None,
    warmer=None,
) -> Any:
    return create_app(
        model_dir=run_dir / "unused_model",  # 假 loader 不读取
        run_dir=run_dir,
        repo_root=runs_root,  # 无 fusion 配置时不使用
        batch_size=1,
        runs_root=runs_root,
        loader=loader if loader is not None else _make_fake_loader(delay),
        warmer=warmer if warmer is not None else _fake_warmer,
    )


class _UvicornTestServer:
    """后台线程运行真实 uvicorn（随机端口），与生产同一条 HTTP 路径。"""

    def __init__(self, app):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((SERVICE_HOST, 0))
        sock.listen(1)
        self.host, self.port = sock.getsockname()[:2]
        config = uvicorn.Config(app, log_level="warning", access_log=False)
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(
            target=self.server.run, args=([sock],), daemon=True
        )

    def __enter__(self):
        self.thread.start()
        deadline = time.time() + 30
        while not self.server.started:
            if time.time() > deadline:
                raise RuntimeError("uvicorn 测试服务 30s 内未就绪")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc_info):
        self.server.should_exit = True
        self.thread.join(timeout=10)
        return False

    @property
    def base(self) -> str:
        return f"http://{self.host}:{self.port}"


def _get_json(base: str, path: str) -> dict:
    with urllib.request.urlopen(f"{base}{path}", timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _post_json(base: str, path: str, payload: dict, timeout: float = 120.0):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{base}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    """模块级共享服务：标准假模型（无延迟）。"""
    tmp = tmp_path_factory.mktemp("svc")
    runs_root = tmp / "ui_runs"
    app = _make_app(runs_root, _write_run_dir(tmp))
    with _UvicornTestServer(app) as srv:
        srv.runs_root = runs_root  # type: ignore[attr-defined]
        yield srv


# ---------------------------------------------------------------- predict_csv


def test_predict_csv_cold_and_preloaded_outputs_identical(tmp_path, monkeypatch):
    """预加载复用与冷启动（CLI 口径）的 id/pred_label/confidence 逐位一致；
    冷启动摘要不新增键，预加载摘要带 model_reused=True。"""
    import predict as predict_mod

    inp = tmp_path / "in.csv"
    inp.write_text(CONTENT_2ROWS, encoding="utf-8")
    run_dir = _write_run_dir(tmp_path)
    holder: dict[str, Any] = {}
    monkeypatch.setattr(predict_mod, "load_run", _make_fake_loader(holder=holder))

    cold = predict_csv("m", run_dir, inp, tmp_path / "cold.csv", warmup=True)
    pre = predict_csv(
        "m",
        run_dir,
        inp,
        tmp_path / "pre.csv",
        warmup=False,
        preloaded_agent=holder["agent"],
        preloaded_run_config=holder["run_config"],
        preloaded_temperature=TEMPERATURE,
        preloaded_load_seconds=0.123,
    )

    assert "model_reused" not in cold  # 冷启动摘要键集不变
    assert pre["model_reused"] is True
    cold_out = pd.read_csv(cold["output"])
    pre_out = pd.read_csv(pre["output"])
    assert cold_out.columns.tolist() == ["id", "pred_label", "confidence", "latency_ms"]
    for col in ("id", "pred_label", "confidence"):
        assert cold_out[col].tolist() == pre_out[col].tolist()
    assert cold_out["id"].tolist() == ["S1", "S2"]
    assert cold_out["pred_label"].tolist() == [1, 1]  # 空行回退 0.5 → 判 1
    assert cold_out["confidence"].iloc[0] == pytest.approx(P_HIGH, abs=1e-6)
    assert cold_out["confidence"].iloc[1] == 0.5
    assert (cold_out["latency_ms"] >= 0).all()

    cold_meta = json.loads(Path(cold["meta"]).read_text(encoding="utf-8"))
    pre_meta = json.loads(Path(pre["meta"]).read_text(encoding="utf-8"))
    assert cold_meta["model_load_sec"] > 0  # 冷启动含真实加载+预热耗时
    assert pre_meta["model_load_sec"] == pytest.approx(0.123, abs=0.05)
    assert validate_meta(cold_meta, num_rows=2) == []
    assert validate_meta(pre_meta, num_rows=2) == []


def test_predict_csv_rejects_partial_preload(tmp_path):
    """预加载必须同时提供 agent/run_config/temperature，缺一报错。"""
    inp = tmp_path / "in.csv"
    inp.write_text(CONTENT_2ROWS, encoding="utf-8")
    with pytest.raises(ValueError, match="预加载"):
        agent: Any = _FakeAgent()
        predict_csv("m", "r", inp, tmp_path / "o.csv", preloaded_agent=agent)
    with pytest.raises(ValueError, match="预加载"):
        predict_csv(
            "m",
            "r",
            inp,
            tmp_path / "o.csv",
            preloaded_run_config={},
            preloaded_temperature=1.0,
        )


# ---------------------------------------------------------------- 服务端点


def test_health_and_info_after_startup(server):
    health = _get_json(server.base, "/health")
    assert health["status"] == "ok"
    assert health["ready"] is True
    assert health["busy"] is False
    assert health["model_loaded"] is True
    assert health["startup_error"] is None

    info = _get_json(server.base, "/info")
    assert info["service"] == "inference"
    assert info["ready"] is True
    assert info["temperature"] == TEMPERATURE
    assert info["inference_option_order"] == "current"
    assert info["decision_threshold"] == 0.5
    assert info["batch_size"] == 1
    timings = info["startup_timings"]
    assert timings["model_load_sec"] == pytest.approx(0.5, abs=0.01)
    assert timings["warmup_sec"] > 0
    assert timings["startup_total_sec"] > 0


def test_info_records_loading_identity_without_rereading_files(tmp_path, monkeypatch):
    model = tmp_path / REVISION
    for rel in SNAPSHOT_ASSETS:
        path = model / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"snapshot")
    run = _write_run_dir(tmp_path)
    head = run / "head.pt"
    head.write_bytes(b"loaded head")
    baseline = tmp_path / "baseline.joblib"
    baseline.write_bytes(b"fallback")
    calibration = tmp_path / "direction.joblib"
    calibration.write_bytes(b"calibrator")
    (run / "config.json").write_text(
        json.dumps(
            {
                "revision": REVISION,
                "max_len": MAX_LEN,
                "head_max_len": HEAD_MAX_LEN,
                "inference_option_order": "average_current_reversed",
                "fusion": {
                    "method": "confidence_fallback",
                    "confidence_threshold": 0.9,
                    "laya_weight": 0.9,
                    "baseline_weight": 0.1,
                    "baseline_model": baseline.name,
                    "calibration_method": "direction_isotonic",
                    "calibration_model": calibration.name,
                },
            }
        ),
        encoding="utf-8",
    )

    def fake_load(model_dir, run_dir, device):
        assert model_dir == model.resolve()
        assert run_dir == run.resolve()
        agent, cfg, temperature, seconds = _make_fake_loader()(
            model_dir, run_dir, device
        )
        agent.revision = REVISION
        return agent, cfg, temperature, seconds

    monkeypatch.setattr(inference_service, "load_run", fake_load)
    launch_id = "c3e5a756-7d81-4423-ad7d-abb2bbda749c"
    app = create_app(
        model_dir=model,
        run_dir=run,
        repo_root=tmp_path,
        warmer=_fake_warmer,
        launch_id=launch_id,
    )
    with _UvicornTestServer(app) as srv:
        info = _get_json(srv.base, "/info")
        assert info["launch_id"] == launch_id
        identity = info["worker_identity"]
        assert identity["revision"] == identity["run_revision"] == REVISION
        assert identity["model_dir"] == str(model.resolve())
        assert identity["run_dir"] == str(run.resolve())
        assert (
            identity["config"]["inference_option_order"] == "average_current_reversed"
        )
        assert (
            identity["asset_sha256"]["run/head.pt"]
            == hashlib.sha256(b"loaded head").hexdigest()
        )
        assert (
            identity["asset_sha256"]["model/model.safetensors"]
            == hashlib.sha256(b"snapshot").hexdigest()
        )
        assert (
            identity["asset_sha256"]["fusion/baseline"]
            == hashlib.sha256(b"fallback").hexdigest()
        )
        assert (
            identity["asset_sha256"]["fusion/calibration"]
            == hashlib.sha256(b"calibrator").hexdigest()
        )
        head.write_bytes(b"changed head")
        baseline.unlink()
        assert _get_json(srv.base, "/info")["worker_identity"] == identity


def test_predict_preserves_utf8_bytes_with_crlf_in_quoted_field(server):
    content = '\ufeffid,review\r\nS1,"干净\r\n服务好"\r\nS2,一般\r\n'
    status, body = _post_json(
        server.base,
        "/predict",
        {"filename": "crlf.csv", "content": content, "mode": "sample"},
    )
    assert status == 200
    assert body["rows"] == 2
    saved = Path(body["paths"]["input"]).read_bytes()
    assert saved == content.encode("utf-8")
    sha = hashlib.sha256(saved).hexdigest()
    run_meta = json.loads(Path(body["paths"]["run_meta"]).read_text(encoding="utf-8"))
    assert run_meta["input"] == {
        "filename": "crlf.csv",
        "bytes": len(saved),
        "sha256": sha,
    }
    assert (
        body["summary"]["meta_content"]["input_sha256"] == body["input_sha256"] == sha
    )


def test_predict_sample_writes_run_dir_artifacts(server):
    status, body = _post_json(
        server.base,
        "/predict",
        {"filename": "in.csv", "content": CONTENT_2ROWS, "mode": "sample"},
    )
    assert status == 200
    assert body["status"] == "ok"
    assert body["mode"] == "sample"
    assert body["rows"] == 2

    run_path = Path(body["paths"]["run_dir"])
    assert run_path.parent == Path(server.runs_root)  # artifacts/ui_runs/<run_id>/
    assert (run_path / "in.csv").read_bytes() == CONTENT_2ROWS.encode("utf-8")
    sha = hashlib.sha256(CONTENT_2ROWS.encode("utf-8")).hexdigest()
    assert body["input_sha256"] == sha

    csv_path, meta_path = Path(body["paths"]["csv"]), Path(body["paths"]["meta"])
    out = pd.read_csv(csv_path)
    assert out.columns.tolist() == ["id", "pred_label", "confidence", "latency_ms"]
    assert out["id"].tolist() == ["S1", "S2"]
    assert out["pred_label"].tolist() == [1, 1]
    assert out["confidence"].iloc[0] == pytest.approx(P_HIGH, abs=1e-6)
    assert out["confidence"].iloc[1] == 0.5

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["model_reused"] is True
    assert "本次运行未重新加载" in meta["model_reused_note"]
    assert meta["mode"] == "sample"
    assert meta["run_id"] == body["run_id"]
    assert meta["input_filename"] == "in.csv"
    assert meta["input_sha256"] == sha
    assert meta["service_warmup_sec"] > 0
    assert meta["service_startup_sec"] > 0
    # 服务启动加载耗时（fake loader 0.5s）进入 model_load_sec，有解释不造假
    assert meta["model_load_sec"] == pytest.approx(0.5, abs=0.05)
    assert validate_meta(meta, num_rows=2) == []  # 原 7 键口径仍完全合规
    assert body["summary"]["meta_content"] == meta
    assert body["summary"]["model_reused"] is True

    run_meta = json.loads(Path(body["paths"]["run_meta"]).read_text(encoding="utf-8"))
    assert run_meta["status"] == "ok"
    assert run_meta["input"]["sha256"] == sha
    for key in ("format_validation_sec", "inference_sec", "total_wall_sec"):
        assert run_meta["timing"][key] >= 0
    assert run_meta["service_startup"]["model_load_sec"] > 0


def test_predict_formal_mode_recorded(server):
    status, body = _post_json(
        server.base,
        "/predict",
        {"filename": "formal_in.csv", "content": CONTENT_2ROWS, "mode": "formal"},
    )
    assert status == 200
    assert body["mode"] == "formal"
    assert "-formal-" in body["run_id"]
    meta = json.loads(Path(body["paths"]["meta"]).read_text(encoding="utf-8"))
    assert meta["mode"] == "formal"


@pytest.mark.parametrize(
    ("payload", "code", "message"),
    [
        (
            {"filename": "in.csv", "content": CONTENT_2ROWS, "mode": "prod"},
            422,
            "formal",
        ),
        (
            {"filename": "../evil.csv", "content": CONTENT_2ROWS, "mode": "sample"},
            422,
            "路径分隔符",
        ),
        (
            {"filename": "in.txt", "content": CONTENT_2ROWS, "mode": "sample"},
            422,
            ".csv",
        ),
        ({"filename": "", "content": CONTENT_2ROWS, "mode": "sample"}, 422, "不能为空"),
        (
            {"filename": "in.csv", "content": "id,text\n1,好\n", "mode": "sample"},
            400,
            "缺少列",
        ),
        (
            {"filename": "in.csv", "content": "id,review\n", "mode": "sample"},
            400,
            "没有任何数据行",
        ),
        (
            {
                "filename": "in.csv",
                "content": "id,review\n1,好\n1,差\n",
                "mode": "sample",
            },
            400,
            "重复 id",
        ),
    ],
)
def test_predict_rejects_invalid_payload(server, payload, code, message):
    status, body = _post_json(server.base, "/predict", payload)
    assert status == code
    assert message in str(body)


def test_run_dirs_isolated_per_request(server):
    payload = {"filename": "in.csv", "content": CONTENT_2ROWS, "mode": "sample"}
    status1, first = _post_json(server.base, "/predict", payload)
    status2, second = _post_json(server.base, "/predict", payload)
    assert status1 == status2 == 200
    assert first["run_id"] != second["run_id"]
    dir1, dir2 = Path(first["paths"]["run_dir"]), Path(second["paths"]["run_dir"])
    assert dir1 != dir2 and dir1.is_dir() and dir2.is_dir()
    # 两次运行的产物互不覆盖
    assert (dir1 / "in.csv").exists() and (dir2 / "in.csv").exists()
    assert Path(first["paths"]["csv"]).exists()
    assert Path(second["paths"]["csv"]).exists()


def test_predict_concurrent_request_rejected_by_lock(tmp_path):
    """单任务锁：任务运行中的第二个请求立即 409，不排队。"""
    tmp = tmp_path / "lock"
    runs_root = tmp / "ui_runs"
    app = _make_app(runs_root, _write_run_dir(tmp), delay=0.3)
    with _UvicornTestServer(app) as srv:
        result: dict[str, Any] = {}

        def run_first():
            result["first"] = _post_json(
                srv.base,
                "/predict",
                {"filename": "a.csv", "content": CONTENT_2ROWS, "mode": "sample"},
            )

        worker = threading.Thread(target=run_first)
        worker.start()
        deadline = time.time() + 10
        health = {}
        while time.time() < deadline:
            health = _get_json(srv.base, "/health")
            if health["busy"]:
                break
            time.sleep(0.02)
        assert health["busy"] is True

        status, body = _post_json(
            srv.base,
            "/predict",
            {"filename": "b.csv", "content": CONTENT_2ROWS, "mode": "sample"},
        )
        assert status == 409
        assert "单任务" in body["detail"]

        worker.join(timeout=60)
        assert result["first"][0] == 200
        assert _get_json(srv.base, "/health")["busy"] is False


def test_startup_failure_serves_diagnosable_health(tmp_path):
    """模型加载失败：服务保持监听，/health 与 /predict 给出可诊断信息。"""

    def broken_loader(model_dir, run_dir, device=None):
        raise RuntimeError("模型快照缺失（测试注入）")

    tmp = tmp_path / "broken"
    app = create_app(
        model_dir="unused",
        run_dir=_write_run_dir(tmp),
        runs_root=tmp / "ui_runs",
        loader=broken_loader,
        warmer=_fake_warmer,
    )
    with _UvicornTestServer(app) as srv:
        health = _get_json(srv.base, "/health")
        assert health["status"] == "error"
        assert health["ready"] is False
        assert "模型快照缺失" in health["startup_error"]

        status, body = _post_json(
            srv.base,
            "/predict",
            {"filename": "in.csv", "content": CONTENT_2ROWS, "mode": "sample"},
        )
        assert status == 503
        assert "未就绪" in body["detail"]
        assert "模型快照缺失" in body["detail"]


# ---------------------------------------------------------------- CLI 客户端


def _load_predict_remote():
    script = CODE_ROOT / "scripts" / "predict_remote.py"
    spec = importlib.util.spec_from_file_location("predict_remote_under_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_predict_remote_cli_prints_summary_and_paths(server, tmp_path, capsys):
    mod = _load_predict_remote()
    inp = tmp_path / "cli_in.csv"
    inp.write_text(CONTENT_2ROWS, encoding="utf-8")
    ret = mod.main(
        [
            "--input",
            str(inp),
            "--mode",
            "sample",
            "--port",
            str(server.port),
            "--timeout",
            "60",
        ]
    )
    assert ret == 0
    out = capsys.readouterr().out
    assert "PREDICT REMOTE OK" in out
    parsed, _ = json.JSONDecoder().raw_decode(out)
    assert parsed["status"] == "ok"
    assert parsed["rows"] == 2
    csv_path = Path(parsed["paths"]["csv"])
    meta_path = Path(parsed["paths"]["meta"])
    assert csv_path.is_file() and meta_path.is_file()
    assert json.loads(meta_path.read_text(encoding="utf-8"))["model_reused"] is True
    # CLI 拿到的输出与直接调用服务完全同构（UI/CLI 共享输出）
    assert parsed["summary"]["model_reused"] is True


def test_predict_remote_cli_client_error_returns_3(server, tmp_path, capsys):
    mod = _load_predict_remote()
    bad = tmp_path / "bad.csv"
    bad.write_text("id,text\n1,好\n", encoding="utf-8")
    ret = mod.main(["--input", str(bad), "--port", str(server.port), "--timeout", "30"])
    assert ret == 3
    assert "缺少列" in capsys.readouterr().err


def test_predict_remote_cli_connection_error_returns_2(tmp_path, capsys):
    mod = _load_predict_remote()
    inp = tmp_path / "in.csv"
    inp.write_text(CONTENT_2ROWS, encoding="utf-8")
    ret = mod.main(["--input", str(inp), "--port", "1"])  # 未启动服务的端口
    assert ret == 2
    assert "推理服务" in capsys.readouterr().err
