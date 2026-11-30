"""Full-state, replacement-safe checkpoints for the production trajectory."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol

import torch

from .durability import fsync_directory
from .observability import atomic_write_json
from .production import CHECKPOINT_SCHEMA_VERSION, model_config_sha256


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_file_manifest(root: Path | str) -> dict[str, dict[str, int | str]]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"checkpoint payload directory is missing: {root}")
    files: dict[str, dict[str, int | str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"checkpoint payload contains a symlink: {path}")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            files[relative] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    if not files:
        raise ValueError(f"checkpoint payload directory is empty: {root}")
    return files


def _copy_tree_verified(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination)
    if _tree_file_manifest(source) != _tree_file_manifest(destination):
        shutil.rmtree(destination, ignore_errors=True)
        raise OSError(f"directory copy checksum mismatch: {source} -> {destination}")


def _fsync_directory(path: Path) -> None:
    try:
        fsync_directory(path)
    except OSError:
        pass


def _copy_verified(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    shutil.copy2(source, temporary)
    if sha256_file(temporary) != sha256_file(source):
        temporary.unlink(missing_ok=True)
        raise OSError(f"copy checksum mismatch: {source} -> {destination}")
    os.replace(temporary, destination)
    _fsync_directory(destination.parent)


def checkpoint_identity(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_full_checkpoint(
    destination: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    exact_tokens: int,
    config: Any,
    identity: dict[str, Any],
    data_cursor: dict[str, Any],
    scheduler_state: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
    metrics_state: dict[str, Any] | None = None,
    session_lineage: dict[str, Any] | None = None,
    parent_checkpoint_sha256: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write and verify a complete checkpoint directory.

    The candidate is built beside the destination, read back, checksummed, and
    only then atomically promoted.  The previous destination remains intact if
    any write/read/checksum step fails.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if int(step) < 0 or int(exact_tokens) < 0:
        raise ValueError("checkpoint counters must be non-negative")
    candidate = Path(tempfile.mkdtemp(prefix=f".{destination.name}.candidate-", dir=destination.parent))
    payload_path = candidate / "state.pt"
    manifest_path = candidate / "manifest.json"
    try:
        payload = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "step": int(step), "exact_tokens": int(exact_tokens),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state": scheduler_state,
            "rng_state": rng_state,
            "data_cursor": dict(data_cursor),
            "metrics_state": metrics_state,
            "session_lineage": session_lineage,
            "identity": dict(identity), "extra": dict(extra or {}),
        }
        torch.save(payload, payload_path)
        with payload_path.open("r+b") as handle:
            os.fsync(handle.fileno())
        loaded = torch.load(payload_path, map_location="cpu", weights_only=False)
        required = {"model_state_dict", "data_cursor", "identity", "step", "exact_tokens",
                    "optimizer_state_dict", "checkpoint_schema_version"}
        if not required.issubset(loaded):
            raise ValueError("checkpoint read-back is missing required full-state fields")
        if loaded["step"] != int(step) or loaded["exact_tokens"] != int(exact_tokens):
            raise ValueError("checkpoint read-back counter mismatch")
        if model_config_sha256(config) != identity.get("model_config_sha256"):
            raise ValueError("checkpoint identity does not match model config")
        payload_sha = sha256_file(payload_path)
        manifest = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "step": int(step), "exact_tokens": int(exact_tokens),
            "payload": "state.pt", "payload_sha256": payload_sha,
            "payload_bytes": payload_path.stat().st_size,
            "identity": dict(identity),
            "data_cursor": dict(data_cursor),
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "session_lineage": dict(session_lineage or {}),
            "extra": dict(extra or {}),
        }
        manifest["checkpoint_sha256"] = checkpoint_identity(manifest)
        atomic_write_json(manifest_path, manifest)
        # A second read verifies both the manifest and the payload before any
        # old recovery point can be retired.
        checked = json.loads(manifest_path.read_text())
        if checked["payload_sha256"] != sha256_file(payload_path):
            raise ValueError("checkpoint payload checksum changed during promotion")
        os.replace(candidate, destination)
        _fsync_directory(destination.parent)
        return manifest
    except Exception:
        shutil.rmtree(candidate, ignore_errors=True)
        raise


def save_spmd_checkpoint(
    destination: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    exact_tokens: int,
    config: Any,
    identity: dict[str, Any],
    data_cursor: dict[str, Any],
    scheduler_state: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
    metrics_state: dict[str, Any] | None = None,
    session_lineage: dict[str, Any] | None = None,
    parent_checkpoint_sha256: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write SPMD shards through PyTorch/XLA's distributed checkpoint planner."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if int(step) < 0 or int(exact_tokens) < 0:
        raise ValueError("checkpoint counters must be non-negative")
    if model_config_sha256(config) != identity.get("model_config_sha256"):
        raise ValueError("checkpoint identity does not match model config")
    candidate = Path(tempfile.mkdtemp(prefix=f".{destination.name}.candidate-", dir=destination.parent))
    payload_dir = candidate / "dcp"
    payload_dir.mkdir()
    trainer_state_path = candidate / "trainer.pt"
    try:
        try:
            import torch.distributed.checkpoint as dist_cp
            import torch_xla.experimental.distributed_checkpoint as xla_dcp
        except ImportError as exc:
            raise RuntimeError("SPMD distributed checkpoint support is unavailable") from exc
        state_dict = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
        # torch_xla 2.8's SPMDSavePlanner calls XLA sharding inspection on
        # every tensor leaf. Surface any host-resident optimizer/model tensor
        # with its state path before the planner fails deep in pytree traversal.
        from torch.utils._pytree import tree_flatten_with_path

        import torch_xla
        xla_ext = getattr(torch_xla, "_XLAC", None)
        get_sharding_type = getattr(xla_ext, "_get_xla_sharding_type", None)
        if callable(get_sharding_type):
            non_xla_tensors = []
            invalid_xla_tensors = []
            for key_path, value in tree_flatten_with_path(state_dict)[0]:
                if not isinstance(value, torch.Tensor):
                    continue
                if type(value).__module__.endswith("xla_sharded_tensor"):
                    continue
                if value.device.type != "xla":
                    non_xla_tensors.append(
                        f"{key_path!r}={type(value).__name__}@{value.device}"
                    )
                else:
                    try:
                        get_sharding_type(value)
                    except Exception as exc:  # noqa: BLE001 - report path at the checkpoint boundary
                        invalid_xla_tensors.append(
                            f"{key_path!r}={type(value).__module__}.{type(value).__name__}"
                            f"[{value.dtype},{tuple(value.shape)}]: {exc}"
                        )
            if non_xla_tensors:
                raise RuntimeError(
                    "SPMD checkpoint state contains non-XLA tensor leaves: "
                    + "; ".join(non_xla_tensors[:12])
                )
            if invalid_xla_tensors:
                raise RuntimeError(
                    "SPMD checkpoint state contains tensors marked xla but not backed by XLA: "
                    + "; ".join(invalid_xla_tensors[:12])
                )
        dist_cp.save(
            state_dict=state_dict,
            storage_writer=dist_cp.FileSystemWriter(str(payload_dir)),
            planner=xla_dcp.SPMDSavePlanner(),
        )
        trainer_state = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "step": int(step),
            "exact_tokens": int(exact_tokens),
            "scheduler_state": scheduler_state,
            "rng_state": rng_state,
            "data_cursor": dict(data_cursor),
            "metrics_state": metrics_state,
            "session_lineage": session_lineage,
            "identity": dict(identity),
            "extra": dict(extra or {}),
        }
        torch.save(trainer_state, trainer_state_path)
        with trainer_state_path.open("r+b") as handle:
            os.fsync(handle.fileno())
        payload_files = _tree_file_manifest(payload_dir)
        manifest = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "format": "spmd_dcp_v1",
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "step": int(step),
            "exact_tokens": int(exact_tokens),
            "payload_directory": "dcp",
            "payload_files": payload_files,
            "payload_bytes": sum(int(value["bytes"]) for value in payload_files.values()),
            "trainer_state": "trainer.pt",
            "trainer_state_sha256": sha256_file(trainer_state_path),
            "identity": dict(identity),
            "data_cursor": dict(data_cursor),
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "session_lineage": dict(session_lineage or {}),
            "extra": dict(extra or {}),
        }
        manifest["checkpoint_sha256"] = checkpoint_identity(manifest)
        manifest_path = candidate / "manifest.json"
        atomic_write_json(manifest_path, manifest)
        _fsync_directory(candidate)
        verify_checkpoint(candidate)
        os.replace(candidate, destination)
        _fsync_directory(destination.parent)
        return manifest
    except Exception:
        shutil.rmtree(candidate, ignore_errors=True)
        raise


def load_spmd_checkpoint(
    path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Restore XLA shards into a model that has already been wrapped and placed."""
    path = Path(path)
    manifest = verify_checkpoint(path, expected_identity=expected_identity)
    if manifest.get("format") != "spmd_dcp_v1":
        raise ValueError("checkpoint is not in the SPMD distributed checkpoint format")
    try:
        import torch.distributed.checkpoint as dist_cp
        import torch_xla.experimental.distributed_checkpoint as xla_dcp
    except ImportError as exc:
        raise RuntimeError("SPMD distributed checkpoint support is unavailable") from exc

    optimizer_items = getattr(optimizer, "optimizers", [optimizer])
    if any(not getattr(item, "state", {}) for item in optimizer_items):
        prime_optimizer = getattr(xla_dcp, "prime_optimizer", None)
        if not callable(prime_optimizer):
            raise RuntimeError("SPMD checkpoint restore requires optimizer priming support")
        for item in optimizer_items:
            if not getattr(item, "state", {}):
                prime_optimizer(item)
    state_dict = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    dist_cp.load(
        state_dict=state_dict,
        storage_reader=dist_cp.FileSystemReader(str(path / manifest["payload_directory"])),
        planner=xla_dcp.SPMDLoadPlanner(),
    )
    model.load_state_dict(state_dict["model"])
    optimizer.load_state_dict(state_dict["optimizer"])
    trainer_state = torch.load(path / manifest["trainer_state"], map_location="cpu", weights_only=False)
    if trainer_state.get("identity") != manifest.get("identity"):
        raise ValueError("SPMD checkpoint trainer state and manifest identities disagree")
    if trainer_state.get("step") != manifest.get("step") or trainer_state.get("exact_tokens") != manifest.get("exact_tokens"):
        raise ValueError("SPMD checkpoint trainer state and manifest counters disagree")
    return trainer_state


def verify_checkpoint(path: Path | str, *, expected_identity: dict[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path)
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"incomplete checkpoint: {path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("checkpoint schema version mismatch")
    recorded_identity = manifest.get("checkpoint_sha256")
    canonical_manifest = {key: value for key, value in manifest.items() if key != "checkpoint_sha256"}
    if recorded_identity and recorded_identity != checkpoint_identity(canonical_manifest):
        raise ValueError("checkpoint manifest checksum mismatch")
    if manifest.get("format") == "spmd_dcp_v1":
        payload_dir = path / str(manifest.get("payload_directory", ""))
        trainer_state_path = path / str(manifest.get("trainer_state", ""))
        if not payload_dir.is_dir() or not trainer_state_path.is_file():
            raise FileNotFoundError(f"incomplete SPMD checkpoint: {path}")
        if manifest.get("payload_files") != _tree_file_manifest(payload_dir):
            raise ValueError("SPMD checkpoint shard checksum mismatch")
        if manifest.get("trainer_state_sha256") != sha256_file(trainer_state_path):
            raise ValueError("SPMD checkpoint trainer-state checksum mismatch")
        trainer_state = torch.load(trainer_state_path, map_location="cpu", weights_only=False)
        for key in ("step", "exact_tokens", "data_cursor", "identity", "checkpoint_schema_version"):
            if key not in trainer_state:
                raise ValueError(f"SPMD checkpoint trainer state missing {key}")
        if trainer_state.get("step") != manifest.get("step") or trainer_state.get("exact_tokens") != manifest.get("exact_tokens"):
            raise ValueError("SPMD checkpoint trainer state and manifest counters disagree")
        if trainer_state.get("identity") != manifest.get("identity"):
            raise ValueError("SPMD checkpoint trainer state and manifest identities disagree")
        if expected_identity:
            for key, value in expected_identity.items():
                if manifest.get("identity", {}).get(key) != value:
                    raise ValueError(f"checkpoint identity mismatch for {key}")
        return manifest
    payload_path = path / "state.pt"
    if not payload_path.is_file():
        raise FileNotFoundError(f"incomplete checkpoint: {path}")
    if manifest.get("payload_sha256") != sha256_file(payload_path):
        raise ValueError("checkpoint payload checksum mismatch")
    if expected_identity:
        for key, value in expected_identity.items():
            if manifest.get("identity", {}).get(key) != value:
                raise ValueError(f"checkpoint identity mismatch for {key}")
    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "data_cursor", "identity", "step", "exact_tokens"):
        if key not in payload:
            raise ValueError(f"checkpoint payload missing {key}")
    if payload.get("step") != manifest.get("step") or payload.get("exact_tokens") != manifest.get("exact_tokens"):
        raise ValueError("checkpoint payload and manifest counters disagree")
    if payload.get("identity") != manifest.get("identity"):
        raise ValueError("checkpoint payload and manifest identities disagree")
    return manifest


class RemoteCheckpointBackend(Protocol):
    def publish(self, local_checkpoint: Path, manifest: dict[str, Any]) -> dict[str, Any]: ...
    def verify(self, remote_checkpoint: Path, manifest: dict[str, Any]) -> None: ...
    def retire(self, previous: Path | None, *, keep: Path) -> None: ...


class FilesystemRemoteBackend:
    """Provider-neutral durable backend used by tests and mounted object stores."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.latest = self.root / "LATEST.json"

    def publish(self, local_checkpoint: Path, manifest: dict[str, Any]) -> dict[str, Any]:
        name = f"checkpoint_step_{int(manifest['step'])}"
        target = self.root / name
        if target.exists():
            existing = verify_checkpoint(target)
            if existing.get("checkpoint_sha256") == manifest.get("checkpoint_sha256"):
                return {"path": str(target), "checkpoint_sha256": manifest["checkpoint_sha256"]}
            raise ValueError(f"remote checkpoint step already exists with a different identity: {target}")
        temporary = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=self.root))
        try:
            for source in local_checkpoint.iterdir():
                if source.is_file():
                    _copy_verified(source, temporary / source.name)
                elif source.is_dir():
                    _copy_tree_verified(source, temporary / source.name)
            os.replace(temporary, target)
            _fsync_directory(self.root)
            self.verify(target, manifest)
            atomic_write_json(self.latest, {"checkpoint": name, "checkpoint_sha256": manifest["checkpoint_sha256"]})
            return {"path": str(target), "checkpoint_sha256": manifest["checkpoint_sha256"]}
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def verify(self, remote_checkpoint: Path, manifest: dict[str, Any]) -> None:
        checked = verify_checkpoint(remote_checkpoint)
        if checked.get("checkpoint_sha256") != manifest.get("checkpoint_sha256"):
            raise ValueError("remote checkpoint manifest identity mismatch")

    def retire(self, previous: Path | None, *, keep: Path) -> None:
        if previous and previous.exists() and previous.resolve() != keep.resolve():
            shutil.rmtree(previous)

    def latest_path(self) -> Path | None:
        if not self.latest.is_file():
            return None
        value = json.loads(self.latest.read_text()).get("checkpoint")
        return self.root / value if value else None


class KaggleDatasetRemoteBackend:
    """Durable checkpoint backend backed by versioned Kaggle Dataset uploads.

    Kaggle notebook scratch storage is not a recovery surface: a quota stop or
    VM replacement can remove it.  This backend uploads a verified checkpoint
    directory as a new private dataset version and keeps ``LATEST.json`` in
    that version as the recovery pointer.  ``kagglehub`` is imported lazily so
    workstation tests and the controller do not require the Kaggle runtime
    package.

    The backend deliberately keeps the local downloaded view in a bounded
    cache.  A new remote version is downloaded only once per process (on the
    first ``latest_path`` call), while every publish is verified locally before
    the upload is considered successful.
    """

    def __init__(
        self,
        handle: str,
        cache_dir: Path | str,
        *,
        artifact_root: Path | str | None = None,
    ) -> None:
        handle = str(handle).strip()
        if not handle or handle.count("/") != 1:
            raise ValueError("Kaggle checkpoint dataset handle must be '<owner>/<dataset>'")
        self.handle = handle
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_root = Path(artifact_root) if artifact_root is not None else None
        self.latest = self.cache_dir / "LATEST.json"
        self._loaded = False
        self._latest_path: Path | None = None

    @property
    def root(self) -> Path:
        """Local materialized view used by the worker for metrics and resume."""
        return self.cache_dir

    def _kagglehub(self):
        try:
            import kagglehub
        except ImportError as exc:  # pragma: no cover - exercised in Kaggle
            raise RuntimeError(
                "kagglehub is required for the Kaggle Dataset checkpoint backend; "
                "use a Kaggle notebook runtime or install kagglehub"
            ) from exc
        return kagglehub

    def _copy_artifacts(self, destination: Path) -> None:
        if self.artifact_root is None:
            return
        for relative in (
            Path("metrics.jsonl"),
            Path("metrics/checkpoints.jsonl"),
            Path("metrics/metrics_checkpoint.json"),
        ):
            source = self.artifact_root / relative
            if source.is_file():
                _copy_verified(source, destination / relative)

    def _stage(self, checkpoint: Path, manifest: dict[str, Any]) -> Path:
        stage = Path(tempfile.mkdtemp(prefix="flashmini-kaggle-upload-"))
        try:
            name = f"checkpoint_step_{int(manifest['step'])}"
            target = stage / name
            target.mkdir(parents=True, exist_ok=True)
            for source in checkpoint.iterdir():
                if source.is_file():
                    _copy_verified(source, target / source.name)
                elif source.is_dir():
                    _copy_tree_verified(source, target / source.name)
            atomic_write_json(stage / "LATEST.json", {
                "checkpoint": name,
                "checkpoint_sha256": manifest["checkpoint_sha256"],
            })
            self._copy_artifacts(stage)
            return stage
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise

    def _upload(self, stage: Path, *, step: int) -> None:
        self._kagglehub().dataset_upload(
            self.handle,
            str(stage),
            version_notes=f"FlashMini-1B durable checkpoint step {int(step)}",
        )

    def publish(self, local_checkpoint: Path, manifest: dict[str, Any]) -> dict[str, Any]:
        stage = self._stage(Path(local_checkpoint), manifest)
        try:
            self._upload(stage, step=int(manifest["step"]))
            # The upload succeeded; make the same verified files available to
            # the worker for metrics sync and the next resume in this process.
            self._replace_cache(stage)
            target = self.cache_dir / f"checkpoint_step_{int(manifest['step'])}"
            self._latest_path = target
            self._loaded = True
            return {"path": str(target), "checkpoint_sha256": manifest["checkpoint_sha256"]}
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def _replace_cache(self, source_root: Path) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for source in source_root.iterdir():
            destination = self.cache_dir / source.name
            if source.is_dir():
                temporary = Path(tempfile.mkdtemp(prefix=f".{source.name}.", dir=self.cache_dir))
                try:
                    shutil.copytree(source, temporary / source.name)
                    if destination.exists():
                        shutil.rmtree(destination)
                    os.replace(temporary / source.name, destination)
                finally:
                    shutil.rmtree(temporary, ignore_errors=True)
            else:
                _copy_verified(source, destination)

    def verify(self, remote_checkpoint: Path, manifest: dict[str, Any]) -> None:
        checked = verify_checkpoint(remote_checkpoint)
        if checked.get("checkpoint_sha256") != manifest.get("checkpoint_sha256"):
            raise ValueError("remote Kaggle checkpoint manifest identity mismatch")

    def _load_remote(self) -> Path | None:
        download_root = self.cache_dir / ".download"
        if download_root.exists():
            shutil.rmtree(download_root)
        download_root.mkdir(parents=True, exist_ok=True)
        resolved = self._kagglehub().dataset_download(
            self.handle,
            output_dir=str(download_root),
            force_download=True,
        )
        downloaded = Path(resolved)
        pointer = downloaded / "LATEST.json"
        if not pointer.is_file():
            raise RuntimeError(
                f"Kaggle checkpoint dataset {self.handle} has no LATEST.json pointer"
            )
        value = json.loads(pointer.read_text())
        name = value.get("checkpoint")
        # Keep only the current downloaded version in the worker's bounded
        # local cache.  The temporary download directory is removed after the
        # files have been copied.
        for child in list(self.cache_dir.iterdir()):
            if child.name != ".download":
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        if name is None:
            # A newly created private dataset can carry an explicit empty
            # pointer.  This distinguishes a clean run from a corrupted
            # version while allowing the first checkpoint upload to create
            # the durable recovery point.
            self._replace_cache(downloaded)
            shutil.rmtree(download_root, ignore_errors=True)
            self._latest_path = None
            self._loaded = True
            return None
        if not isinstance(name, str) or not name.startswith("checkpoint_step_"):
            raise RuntimeError("Kaggle checkpoint LATEST.json has an invalid checkpoint name")
        checkpoint = downloaded / name
        self.verify(checkpoint, {"checkpoint_sha256": value.get("checkpoint_sha256")})
        self._replace_cache(downloaded)
        shutil.rmtree(download_root, ignore_errors=True)
        self._latest_path = self.cache_dir / name
        self._loaded = True
        return self._latest_path

    def latest_path(self) -> Path | None:
        if self._loaded:
            return self._latest_path
        return self._load_remote()

    def sync_artifacts(self) -> None:
        """Publish current append-only metrics with the latest checkpoint."""
        if self.artifact_root is None or self._latest_path is None:
            return
        manifest = json.loads((self._latest_path / "manifest.json").read_text())
        stage = self._stage(self._latest_path, manifest)
        try:
            self._upload(stage, step=int(manifest["step"]))
            self._replace_cache(stage)
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def retire(self, previous: Path | None, *, keep: Path) -> None:
        # Kaggle Dataset versions are immutable and intentionally retained as
        # an audit trail.  Only stale local cache directories are removed.
        if previous and previous.exists() and previous.resolve() != keep.resolve():
            try:
                shutil.rmtree(previous)
            except OSError:
                pass


class DurableCheckpointManager:
    """Local candidate -> remote verify -> pointer -> bounded retention."""

    def __init__(self, local_root: Path | str, remote: RemoteCheckpointBackend | None = None) -> None:
        self.local_root = Path(local_root)
        self.local_root.mkdir(parents=True, exist_ok=True)
        self.remote = remote

    def latest_local(self) -> Path | None:
        candidates = sorted(self.local_root.glob("checkpoint_step_*"), key=lambda p: p.name)
        return candidates[-1] if candidates else None

    def save_and_sync(self, *, step: int, spmd: bool = False, **kwargs: Any) -> dict[str, Any]:
        destination = self.local_root / f"checkpoint_step_{int(step)}"
        previous_local = self.latest_local()
        save = save_spmd_checkpoint if spmd else save_full_checkpoint
        manifest = save(destination, step=step, **kwargs)
        verify_checkpoint(destination)
        remote_result = None
        previous_remote = None
        if self.remote is not None:
            previous_remote = None
            latest_path = getattr(self.remote, "latest_path", None)
            if callable(latest_path):
                previous_remote = latest_path()
            remote_result = self.remote.publish(destination, manifest)
            # ``publish`` is required to verify before it returns.  Only now is
            # it safe to retire the previous recovery point.
            self.remote.retire(previous_remote, keep=Path(remote_result["path"]))
        for old in self.local_root.glob("checkpoint_step_*"):
            if old != destination and old.is_dir():
                shutil.rmtree(old)
        return {"manifest": manifest, "local_path": str(destination), "remote": remote_result,
                "previous_local": str(previous_local) if previous_local else None}


__all__ = [
    "DurableCheckpointManager", "FilesystemRemoteBackend", "KaggleDatasetRemoteBackend",
    "RemoteCheckpointBackend", "checkpoint_identity", "load_spmd_checkpoint",
    "save_full_checkpoint", "save_spmd_checkpoint", "sha256_file", "verify_checkpoint",
]
