import importlib.util
import subprocess
from pathlib import Path


CONTROLLER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "flashmini_1b_kaggle_controller.py"
spec = importlib.util.spec_from_file_location("flashmini_kaggle_controller", CONTROLLER_PATH)
controller = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(controller)


def _result(returncode: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["kaggle"], returncode=returncode, stdout=stdout, stderr=stderr)


def test_cli_success_with_tpu_session_limit_is_not_reported_as_submitted():
    result = _result(0, "Kernel push error: Maximum batch TPU session count of 1 reached.")

    assert controller.classify_kernel_push(result) == (
        "waiting_for_tpu_slot",
        "Kernel push error: Maximum batch TPU session count of 1 reached.",
    )


def test_successful_kernel_push_has_no_rejection():
    assert controller.classify_kernel_push(_result(0, "Kernel version 1 pushed.")) is None


def test_nonzero_kernel_push_failure_is_preserved():
    assert controller.classify_kernel_push(_result(1, stderr="invalid metadata")) == (
        "failed",
        "invalid metadata",
    )
