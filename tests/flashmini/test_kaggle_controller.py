from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
controller = importlib.import_module("flashmini_1b_kaggle_controller")


def test_refresh_kernel_status_keeps_queued_run_queued(monkeypatch):
    monkeypatch.setattr(
        controller,
        "run_kaggle",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            returncode=0,
            stdout='masterjaso/loop40 has status "KernelWorkerStatus.QUEUED"',
            stderr="",
        ),
    )
    monkeypatch.setattr(controller, "persist_state", lambda _state: None)
    state = {"kernel_id": "masterjaso/loop40", "status": "paused_quota"}

    updated = controller.refresh_kernel_status(state)

    assert updated["status"] == "queued"
    assert "no TPU VM has started" in updated["external_blocker"]


def test_refresh_kernel_status_saves_error_logs(monkeypatch, tmp_path):
    calls = []

    def fake_run(args, **_kwargs):
        calls.append(args)
        if args[1] == "status":
            return types.SimpleNamespace(
                returncode=0,
                stdout='masterjaso/loop40 has status "KernelWorkerStatus.ERROR"',
                stderr="",
            )
        return types.SimpleNamespace(
            returncode=0,
            stdout='[{"stream_name":"stderr","data":"No space left on device"}]',
            stderr="",
        )

    monkeypatch.setattr(controller, "run_kaggle", fake_run)
    monkeypatch.setattr(controller, "persist_state", lambda _state: None)
    monkeypatch.setattr(controller, "RUN_DIR", tmp_path)
    state = {"kernel_id": "masterjaso/loop40", "status": "training"}

    updated = controller.refresh_kernel_status(state)

    assert updated["status"] == "failed"
    assert len(calls) == 2
    log_path = Path(updated["failure_logs_path"])
    assert log_path.is_file()
    assert "No space left on device" in log_path.read_text(encoding="utf-8")
