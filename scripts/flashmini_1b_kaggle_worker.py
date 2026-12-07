#!/usr/bin/env python3
"""Thin Kaggle worker entrypoint for FlashMini-1B.

The notebook only invokes this file; model/training/checkpoint behavior lives
in ``flashmini`` modules so the same smoke and resume paths are testable off
Kaggle.  A production worker fails closed until a verified virtual data view
and a supported XLA sharding runtime are present.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path


def _find_repo() -> Path:
    script_parent = Path(__file__).resolve().parent
    candidates = [
        os.environ.get("FLASHMINI_SOURCE_DIR", ""),
        "/kaggle/input/flashmini-source",
        str(script_parent),
        str(script_parent.parent),
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "src/flashmini").is_dir():
            return Path(candidate)
    return Path(__file__).resolve().parents[1]


REPO = _find_repo()
sys.path.insert(0, str(REPO / "src"))


def _smoke_stage(status, operation: str, **details) -> None:
    """Persist the last reduced-smoke operation before a potentially blocking XLA call."""
    if status is not None:
        status.emit(
            "smoke_stage",
            phase="xla_compile",
            smoke_operation=operation,
            **details,
        )


def _run_reduced_smoke(
    *, topology: dict, allow_local_cpu: bool, manifest: dict | None = None,
    run_dir: Path | None = None, status=None,
) -> dict:
    """Exercise the accepted model path with a fixed, shape-reduced update.

    The full 1B worker is never replaced by this probe.  The probe exists so a
    Kaggle smoke kernel checks model forward/backward, router statistics, PLE,
    KVC construction, and one optimizer update before an official run is
    allowed to consume a quota window.
    """
    _smoke_stage(status, "imports_start")
    import torch

    from flashmini.config import (
        FlashMiniConfig,
        GatedDeltaNetConfig,
        KVConfig,
        MoEConfig,
        PLEConfig,
    )
    from flashmini.models import FlashMiniModel
    from flashmini.optim import build_optimizer
    from flashmini.tpu_backend import TPUBackend, TPUBackendConfig
    _smoke_stage(status, "imports_complete")

    config = FlashMiniConfig(
        architecture_version=3,
        experiment_mode="screening",
        vocab_size=50257,
        d_model=32,
        num_layers=4,
        num_heads=2,
        head_dim=16,
        gdn_per_attention=1,
        attention_layers=[0, 1],
        max_seq_len=16,
        use_hyperconnection=True,
        hc_count=4,
        hc_lowrank=4,
        loop_middle_start=3,
        loop_middle_end=3,
        loop_middle_passes=3,
        loop_gate_init_logit=-8.0,
        use_ple=True,
        moe=MoEConfig(num_experts=2, top_k=1, shared_experts=1, expert_intermediate=32),
        gdn=GatedDeltaNetConfig(d_state=16, chunk_size=8, residual_in_mixer=False),
        ple=PLEConfig(
            ngram=3,
            ngram_vocab_size_base=50257,
            heads_per_ngram=2,
            embed_dim=64,
            injection_layer=0,
            eos_id=50256,
            offload="gpu",
            sparse=False,
        ),
        kvc=KVConfig(enabled=True),
    )
    torch.manual_seed(17)
    use_xla = bool(topology.get("available"))
    if use_xla:
        world_size = int(topology.get("world_size") or 0)
        if world_size < 1:
            raise RuntimeError("TPU smoke found XLA but no visible SPMD devices")
        backend = TPUBackend(TPUBackendConfig(
            world_size=world_size,
            sequence_length=config.max_seq_len,
        ))
        _smoke_stage(status, "backend_initialize_start", world_size=world_size)
        backend.initialize()
        _smoke_stage(status, "backend_initialize_complete")
        device = backend.device
        _smoke_stage(status, "model_construct_start")
        base_model = FlashMiniModel(config)
        _smoke_stage(status, "model_construct_complete")
        _smoke_stage(status, "model_shard_start")
        model = backend.shard_model(base_model)
        _smoke_stage(status, "model_shard_complete")
        batch_size = max(8, world_size)
    else:
        if not allow_local_cpu:
            raise RuntimeError("reduced smoke requires XLA unless --allow-local-cpu is set")
        backend = None
        device = torch.device("cpu")
        model = FlashMiniModel(config).to(device)
        batch_size = 2
    _smoke_stage(status, "optimizer_construct_start")
    optimizer = build_optimizer(model, lr=1e-3)
    _smoke_stage(status, "optimizer_construct_complete")
    production_data = None
    if manifest is not None:
        if run_dir is None:
            raise ValueError("run_dir is required to read a production-data smoke batch")
        import numpy as np

        from flashmini.data_v4.packing import encode_text

        _smoke_stage(status, "production_data_stream_start")
        stream = _build_virtual_stream(manifest, run_dir, window_documents=1)
        _smoke_stage(status, "production_data_read_start")
        domain, source, source_cursor = stream.corpus.next_source_request()
        sample_tokens = None
        sample_row = None
        for _ in range(8):
            records, next_cursor = stream.reader(source, source_cursor, 1)
            ordered = stream.corpus.ordered_records(source, records)
            if ordered:
                row = ordered[0]
                text = row.get(source.text_field, row.get("text", ""))
                if isinstance(text, str):
                    # A bounded real-document prefix avoids tokenizing a
                    # potentially huge book/web document during this smoke.
                    values = encode_text(text[:1024], stream.tokenizer)
                    eos = getattr(stream.tokenizer, "eos_token_id", None)
                    if eos is not None:
                        values.append(int(eos))
                    if len(values) >= config.max_seq_len + 1:
                        sample_tokens, sample_row = values, row
                        break
            source_cursor = next_cursor
        if sample_tokens is None or sample_row is None:
            raise RuntimeError("could not obtain a 17-token production-data prefix for the worker smoke")
        _smoke_stage(status, "production_data_read_complete", domain=domain)
        sample_window = np.asarray(sample_tokens[: config.max_seq_len + 1], dtype=np.int64)
        data_input = sample_window[:-1][None, :]
        data_labels = sample_window[1:][None, :]
        # Use real production token IDs in the compact architecture probe.
        # Repeating the one fetched row keeps the SPMD batch shape static.
        input_rows = np.repeat(data_input[:, : config.max_seq_len], batch_size, axis=0)
        label_rows = np.repeat(data_labels[:, : config.max_seq_len], batch_size, axis=0)
        input_ids = torch.as_tensor(input_rows, dtype=torch.long, device=device)
        labels = torch.as_tensor(label_rows, dtype=torch.long, device=device)
        production_data = {
            "status": "READ_FROM_FROZEN_PRODUCTION_VIEW",
            "domain": domain,
            "source_id": source.source_id,
            "document_id": str(sample_row.get("document_id", sample_row.get("id", ""))),
            "tokens_used_per_row": config.max_seq_len,
            "rows": batch_size,
            "tokenizer_fingerprint": manifest["tokenizer"].get("fingerprint"),
        }
    else:
        input_ids = torch.randint(0, config.vocab_size, (batch_size, config.max_seq_len), device=device)
        labels = torch.roll(input_ids, -1, dims=1)
    if backend is not None:
        _smoke_stage(status, "batch_shard_start")
        input_ids, labels = backend.shard_batch(input_ids, labels)
        _smoke_stage(status, "batch_shard_complete")
    losses: list[float] = []
    for smoke_step in range(2):
        optimizer.zero_grad(set_to_none=True)
        _smoke_stage(status, "forward_start", smoke_step=smoke_step + 1)
        result = model(input_ids, labels=labels)
        _smoke_stage(status, "forward_dispatched", smoke_step=smoke_step + 1)
        loss = result["loss"]
        _smoke_stage(status, "loss_finiteness_sync_start", smoke_step=smoke_step + 1)
        if not bool(torch.isfinite(loss.detach()).item()):
            raise FloatingPointError("reduced smoke produced a non-finite loss")
        _smoke_stage(status, "loss_finiteness_sync_complete", smoke_step=smoke_step + 1)
        _smoke_stage(status, "backward_start", smoke_step=smoke_step + 1)
        loss.backward()
        _smoke_stage(status, "backward_complete", smoke_step=smoke_step + 1)
        finite_grad_flags: dict[torch.device, list[torch.Tensor]] = {}
        for parameter in model.parameters():
            if parameter.grad is None:
                continue
            gradient = parameter.grad.coalesce().values() if parameter.grad.is_sparse else parameter.grad
            finite_grad_flags.setdefault(gradient.device, []).append(
                torch.isfinite(gradient.detach()).all()
            )
        # Keep the SPMD smoke bounded: reading one scalar for every parameter
        # forces a separate XLA synchronization for each leaf, which can turn a
        # two-step validation into hundreds of device round trips.
        _smoke_stage(status, "gradient_finiteness_sync_start", smoke_step=smoke_step + 1)
        if any(
            not bool(torch.stack(flags).all().item())
            for flags in finite_grad_flags.values()
        ):
            raise FloatingPointError("reduced smoke produced a non-finite gradient")
        _smoke_stage(status, "gradient_finiteness_sync_complete", smoke_step=smoke_step + 1)
        if config.loop_enabled:
            named = list(model.named_parameters())
            gate_grad = [
                parameter.grad for name, parameter in named
                if "loop_gates" in name and parameter.grad is not None
            ]
            shared_grad = [
                parameter.grad for name, parameter in named
                if "blocks.2.mixer.w_gate.weight" in name and parameter.grad is not None
            ]
            _smoke_stage(status, "loop_gradient_sync_start", smoke_step=smoke_step + 1)
            gate_norm = sum(float(value.detach().float().abs().sum().item()) for value in gate_grad)
            shared_norm = sum(float(value.detach().float().abs().sum().item()) for value in shared_grad)
            _smoke_stage(status, "loop_gradient_sync_complete", smoke_step=smoke_step + 1)
            if not gate_grad or gate_norm <= 0:
                raise RuntimeError("reduced smoke did not produce a gradient for loop communication gates")
            if not shared_grad or shared_norm <= 0:
                raise RuntimeError("reduced smoke did not produce a gradient for shared middle-block weights")
        if backend is not None:
            _smoke_stage(status, "optimizer_step_start", smoke_step=smoke_step + 1)
            backend.optimizer_step(optimizer)
            _smoke_stage(status, "optimizer_step_complete", smoke_step=smoke_step + 1)
            _smoke_stage(status, "mark_step_start", smoke_step=smoke_step + 1)
            backend.mark_step()
            _smoke_stage(status, "mark_step_complete", smoke_step=smoke_step + 1)
        else:
            optimizer.step()
        _smoke_stage(status, "loss_value_sync_start", smoke_step=smoke_step + 1)
        losses.append(float(loss.detach().float().item()))
        _smoke_stage(status, "loss_value_sync_complete", smoke_step=smoke_step + 1)
    aux_value = result["stats"].get("router_aux_loss", 0.0)
    if isinstance(aux_value, (list, tuple)):
        aux_value = torch.stack([
            value if isinstance(value, torch.Tensor) else torch.as_tensor(value, device=device)
            for value in aux_value
        ]).mean()
    elif not isinstance(aux_value, torch.Tensor):
        aux_value = torch.as_tensor(aux_value, device=device)
    checkpoint_smoke = None
    if backend is not None:
        from flashmini.production import model_config_sha256
        from flashmini.production_checkpoint import load_spmd_checkpoint, save_spmd_checkpoint

        _smoke_stage(status, "checkpoint_runtime_initialize_start")
        backend.initialize_checkpoint_runtime()
        _smoke_stage(status, "checkpoint_runtime_initialize_complete")
        identity = {"model_config_sha256": model_config_sha256(config), "smoke": "spmd-fsdp"}
        with tempfile.TemporaryDirectory(prefix="flashmini-spmd-smoke-") as temporary:
            checkpoint_dir = Path(temporary) / "checkpoint_step_2"
            _smoke_stage(status, "checkpoint_save_start")
            saved = save_spmd_checkpoint(
                checkpoint_dir,
                model=model,
                optimizer=optimizer,
                step=2,
                exact_tokens=batch_size * config.max_seq_len * 2,
                config=config,
                identity=identity,
                data_cursor={"smoke": True},
            )
            _smoke_stage(status, "checkpoint_save_complete")
            _smoke_stage(status, "checkpoint_load_start")
            loaded = load_spmd_checkpoint(
                checkpoint_dir,
                model=model,
                optimizer=optimizer,
                expected_identity=identity,
            )
            _smoke_stage(status, "checkpoint_load_complete")
            checkpoint_smoke = {
                "status": "SMOKE_READY",
                "checkpoint_sha256": saved["checkpoint_sha256"],
                "loaded_step": loaded["step"],
            }
    _smoke_stage(status, "complete")
    return {
        "sequence_length": config.max_seq_len,
        "batch_size": batch_size,
        "losses": losses,
        "loss_finite": True,
        "router_aux_loss": float(aux_value.detach().float().mean().item()),
        "kvc_enabled": config.kvc.enabled,
        "ple_enabled": config.use_ple,
        "optimizer_updates": 2,
        "device": str(device),
        "spmd_fsdp": "SMOKE_READY" if backend is not None else "NOT_RUN_CPU_ONLY",
        "checkpoint": checkpoint_smoke,
        "production_data_batch": production_data,
        "loop_schedule": {
            "one_based_middle_layers": [config.loop_middle_start, config.loop_middle_end],
            "middle_passes": config.loop_middle_passes,
            "total_block_visits": config.num_layers + (config.loop_middle_passes - 1)
            * (config.loop_middle_end - config.loop_middle_start + 1),
            "loop_gate_parameters": config.loop_gate_parameter_count,
            "gate_gradient_l1": gate_norm if config.loop_enabled else None,
            "shared_middle_gradient_l1": shared_norm if config.loop_enabled else None,
        },
    }


def _build_virtual_stream(
    manifest: dict, run_dir: Path, *, window_documents: int | None = None
):
    """Construct the pinned HF-streaming view embedded in the freeze."""
    from flashmini.data_v4.source import stream_source_window
    from flashmini.data_v4.tokenizer import load_tokenizer
    from flashmini.data_v4.virtual import VirtualBatchStream, VirtualCorpus

    recipe = manifest["training_recipe"]["foundation_recipe"]
    sources = manifest["data_view"]["sources"]
    tokenizer_meta = manifest["tokenizer"]
    tokenizer = load_tokenizer(
        tokenizer_meta["tokenizer_id"], tokenizer_meta["revision"], production=True
    )
    tokenizer_identity = f"{tokenizer_meta['tokenizer_id']}@{tokenizer_meta['revision']}"
    corpus = VirtualCorpus(
        recipe,
        sources,
        tokenizer_identity=tokenizer_identity,
        seq_len=int(manifest["data_view"]["sequence_length"]),
        seed=int(recipe["seed"]),
    )
    cache_dir = run_dir / "hf_cache"

    def reader(source, cursor, limit):
        source_mapping = source.as_dict()
        source_mapping["_cache_dir"] = str(cache_dir)
        result = stream_source_window(source_mapping, limit=int(limit), cursor=cursor)
        if not result.ok:
            raise RuntimeError(
                f"virtual source {source.source_id} unavailable: {result.status}:{result.reason}"
            )
        return result.records, result.cursor

    return VirtualBatchStream(
        corpus,
        tokenizer=tokenizer,
        reader=reader,
        window_documents=int(
            window_documents if window_documents is not None
            else os.environ.get("FLASHMINI_WINDOW_DOCUMENTS", "64")
        ),
    )


def _capture_rng_state() -> dict:
    import random

    import numpy as np
    import torch

    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _run_official(manifest: dict, run_dir: Path, status, topology: dict) -> dict:
    """Run the resumable XLA loop once a runnable freeze and remote are present."""
    import torch

    from flashmini.config import FlashMiniConfig
    from flashmini.models import FlashMiniModel
    from flashmini.observability import atomic_write_json
    from flashmini.optim import build_optimizer
    from flashmini.production import model_config_sha256
    from flashmini.production_checkpoint import (
        DurableCheckpointManager,
        FilesystemRemoteBackend,
        KaggleDatasetRemoteBackend,
        load_spmd_checkpoint,
        verify_checkpoint,
    )
    from flashmini.production_metrics import MetricsLedger, reconcile_metrics_history
    from flashmini.tpu_backend import SessionBudget, TPUBackend, TPUBackendConfig
    from flashmini.xla_training import XLATrainingConfig, train_xla

    remote_root = os.environ.get("FLASHMINI_REMOTE_CHECKPOINT_DIR", "").strip()
    remote_dataset = os.environ.get("FLASHMINI_REMOTE_CHECKPOINT_DATASET", "").strip()
    if not remote_root and not remote_dataset:
        raise RuntimeError(
            "a durable checkpoint backend is required: set "
            "FLASHMINI_REMOTE_CHECKPOINT_DATASET or "
            "FLASHMINI_REMOTE_CHECKPOINT_DIR; local Kaggle scratch cannot be "
            "the only durable recovery copy"
        )
    config = FlashMiniConfig.from_dict(manifest["architecture"])
    identity = {
        "run_id": manifest["run_id"],
        "git_commit": manifest.get("git_commit"),
        "source_fingerprint": manifest.get("source_fingerprint"),
        "model_config_sha256": manifest["model_config_sha256"],
        "architecture_version": manifest["architecture_version"],
        "parameter_report_fingerprint": model_config_sha256(config),
        "data_view_fingerprint": manifest["data_view"]["fingerprint"],
        "source_lock_sha256": manifest["data_view"]["source_lock_sha256"],
        "tokenizer_fingerprint": manifest["tokenizer"].get("fingerprint"),
        "checkpoint_schema_version": manifest["checkpoint_schema_version"],
        "topology": topology.get("topology"),
        "torch_version": topology.get("torch_version"),
        "torch_xla_version": topology.get("torch_xla_version"),
    }
    local_root = run_dir / "checkpoints"
    if remote_dataset:
        remote = KaggleDatasetRemoteBackend(
            remote_dataset,
            run_dir / "remote_checkpoint_cache",
            artifact_root=run_dir,
        )
        remote_root_path = remote.root
    else:
        remote_root_path = Path(remote_root)
        remote = FilesystemRemoteBackend(remote_root_path)
    latest = remote.latest_path()
    # Restore cumulative metrics before reconciling a downloaded checkpoint;
    # checkpoint retention is bounded, but metrics history is not.
    for relative in (Path("metrics.jsonl"), Path("metrics/checkpoints.jsonl"), Path("metrics/metrics_checkpoint.json")):
        durable = remote_root_path / relative
        local = run_dir / relative
        if durable.is_file() and not local.is_file():
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(durable, local)
    manager = DurableCheckpointManager(local_root, remote)
    backend = TPUBackend(
        TPUBackendConfig(
            sequence_length=int(manifest["data_view"]["sequence_length"]),
        )
    )
    backend.initialize(cache_identity=identity)
    backend.initialize_checkpoint_runtime()
    model = backend.shard_model(FlashMiniModel(config))
    optimizer = build_optimizer(
        model,
        lr=float(os.environ.get("FLASHMINI_LR", "0.0003")),
        betas=tuple(float(value) for value in manifest["optimizer_policy"]["betas"]),
    )
    steps_per_trajectory = max(1, int(manifest["trajectory"]["total_training_tokens"]) //
                               (int(os.environ.get("FLASHMINI_BATCH_SIZE", "8")) *
                                int(manifest["data_view"]["sequence_length"])))
    warmup_steps = max(1, int(steps_per_trajectory * 0.01))
    total_steps = steps_per_trajectory
    import math

    def lr_scale(step):
        if step < warmup_steps:
            return max(step, 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    stream = _build_virtual_stream(manifest, run_dir)
    initial_step, initial_tokens = 0, 0
    if latest is not None:
        checkpoint_manifest = verify_checkpoint(latest, expected_identity=identity)
        if checkpoint_manifest.get("format") != "spmd_dcp_v1":
            raise RuntimeError(
                "the latest checkpoint uses the legacy single-file layout; "
                "SPMD training requires a distributed checkpoint"
            )
        payload = load_spmd_checkpoint(
            latest, model=model, optimizer=optimizer, expected_identity=identity
        )
        if payload.get("scheduler_state"):
            scheduler.load_state_dict(payload["scheduler_state"])
        stream.restore(payload["data_cursor"])
        initial_step, initial_tokens = int(payload["step"]), int(payload["exact_tokens"])
        reconcile_metrics_history(run_dir / "metrics.jsonl", max_step=initial_step, max_tokens=initial_tokens)
        status.update(phase="training", event="resume_verified", global_step=initial_step,
                      global_exact_tokens=initial_tokens,
                      parent_checkpoint_sha256=checkpoint_manifest.get("checkpoint_sha256"))
    ledger = MetricsLedger(run_dir)

    def sync_metrics() -> None:
        sync_remote_artifacts = getattr(remote, "sync_artifacts", None)
        if callable(sync_remote_artifacts):
            sync_remote_artifacts()
            return
        for relative in (Path("metrics.jsonl"), Path("metrics/checkpoints.jsonl"), Path("metrics/metrics_checkpoint.json")):
            source = run_dir / relative
            if not source.is_file():
                continue
            target = remote_root_path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".part")
            shutil.copy2(source, temporary)
            os.replace(temporary, target)

    def checkpoint(row: dict) -> dict:
        threshold = row.get("checkpoint_threshold_tokens")
        result = manager.save_and_sync(
            step=int(row["step"]),
            spmd=backend.spmd,
            model=model,
            optimizer=optimizer,
            exact_tokens=int(row["exact_tokens"]),
            config=config,
            identity=identity,
            data_cursor=dict(row["data_cursor"] if "data_cursor" in row else row["sampler_state"]),
            scheduler_state=scheduler.state_dict(),
            rng_state=_capture_rng_state(),
            metrics_state={"last": dict(row)},
            session_lineage={"session_id": status.session_id, "parent_checkpoint_sha256": row.get("parent_checkpoint_sha256")},
            parent_checkpoint_sha256=row.get("parent_checkpoint_sha256"),
            extra={"checkpoint_reason": row.get("checkpoint_reason", "threshold")},
        )
        saved_manifest = result["manifest"]
        if threshold is not None:
            ledger.append_milestone(
                checkpoint_threshold_tokens=int(threshold),
                actual_tokens_seen=int(row["actual_tokens_seen"]),
                global_step=int(row["global_step"]),
                loss=row.get("loss"),
                ema_loss=row.get("ema_loss"),
                recent_tokens_per_sec=row.get("recent_tokens_per_sec"),
                checkpoint_sha256=saved_manifest.get("checkpoint_sha256"),
                session_id=status.session_id,
            )
        sync_metrics()
        return {
            "latest_checkpoint": result["local_path"],
            "checkpoint_sha256": saved_manifest.get("checkpoint_sha256"),
        }

    batch_size = int(os.environ.get("FLASHMINI_BATCH_SIZE", "8"))
    stop_after = int(os.environ.get(
        "FLASHMINI_STOP_AFTER_TOKENS", manifest["trajectory"]["preview_pause_tokens"]
    ))
    training = train_xla(
        model,
        optimizer,
        stream,
        backend=backend,
        config=XLATrainingConfig(
            batch_size=batch_size,
            sequence_length=int(manifest["data_view"]["sequence_length"]),
            target_tokens=int(manifest["trajectory"]["total_training_tokens"]),
            stop_after_tokens=stop_after,
            checkpoint_interval_tokens=int(manifest["trajectory"]["checkpoint_interval_tokens"]),
        ),
        status=status,
        checkpoint=checkpoint,
        scheduler=scheduler,
        session_budget=SessionBudget(),
        initial_step=initial_step,
        initial_tokens=initial_tokens,
    )
    trajectory_complete = training["exact_tokens"] >= int(manifest["trajectory"]["total_training_tokens"])
    result = {
        # Reaching the 10B preview stop is a resumable pause, not completion of
        # the declared 100B trajectory.
        "status": "COMPLETE" if trajectory_complete else "TRAINING_IN_PROGRESS",
        "run_id": manifest["run_id"],
        "session_id": status.session_id,
        "pause_reason": None if trajectory_complete else (
            "preview_milestone" if training["exact_tokens"] >= int(manifest["trajectory"]["preview_pause_tokens"])
            else "session_budget"
        ),
        "training": training,
        "latest_remote": str(remote.latest_path()) if remote.latest_path() else None,
    }
    atomic_write_json(run_dir / "result_manifest.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=os.environ.get("FLASHMINI_RUN_DIR", "/kaggle/working/flashmini_run"))
    parser.add_argument("--freeze-manifest", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-then-train", action="store_true")
    parser.add_argument("--allow-local-cpu", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke and args.smoke_then_train:
        parser.error("choose --smoke or --smoke-then-train, not both")
    run_smoke = args.smoke or args.smoke_then_train

    from flashmini.observability import StatusLogger, atomic_write_json
    from flashmini.production import validate_freeze_manifest
    from flashmini.tpu_backend import discover_topology, validate_topology

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.freeze_manifest or os.environ.get("FLASHMINI_FREEZE_MANIFEST", run_dir / "freeze_manifest.json"))
    if not manifest_path.is_file():
        raise SystemExit(f"freeze manifest is required: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    validate_freeze_manifest(manifest, strict_files=False)
    status = StatusLogger(run_dir, run_id=manifest["run_id"],
                          heartbeat_interval=float(os.environ.get("FLASHMINI_HEARTBEAT_SECONDS", "60")))
    status.start()
    diagnostic_handle = None
    diagnostic_interval = int(os.environ.get("FLASHMINI_DIAGNOSTIC_DUMP_SECONDS", "900"))
    if diagnostic_interval > 0:
        # Kaggle reports a dead notebook kernel but can omit the worker's
        # Python traceback. Periodic stacks preserve the blocked call site in
        # the downloaded output bundle without depending on notebook stderr.
        stack_path = run_dir / "status" / "worker_stacks.log"
        try:
            stack_path.parent.mkdir(parents=True, exist_ok=True)
            diagnostic_handle = stack_path.open("a", encoding="utf-8", buffering=1)
            faulthandler.dump_traceback_later(
                diagnostic_interval, repeat=True, file=diagnostic_handle
            )
            status.emit(
                "stack_diagnostics_enabled",
                phase="xla_compile",
                interval_seconds=diagnostic_interval,
                stack_log=str(stack_path),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            faulthandler.cancel_dump_traceback_later()
            if diagnostic_handle is not None:
                diagnostic_handle.close()
                diagnostic_handle = None
            print(f"FLASHMINI_STACK_DIAGNOSTICS_UNAVAILABLE {exc}",
                  file=sys.stderr, flush=True)
    # Discover after import so SPMD/PJRT chip counts are visible before the gate.
    initial_topology = discover_topology()
    status.update(phase="xla_compile", event="worker_start", global_exact_tokens=0,
                  topology=initial_topology, backend="pytorch_xla")
    try:
        # Smoke may run on a single visible device when Kaggle exposes chips
        # slowly; official training still requires the full 8-chip topology.
        if args.smoke and int(initial_topology.get("world_size") or 0) < 8:
            topology = validate_topology(
                expected_world_size=max(1, int(initial_topology.get("world_size") or 0)),
                allow_local_cpu=args.allow_local_cpu or args.smoke,
            )
        else:
            topology = validate_topology(allow_local_cpu=args.allow_local_cpu or args.smoke)
        # The previous v5e-8 attempt wrote 4.7 GB of persistent XLA compile
        # entries before its first optimizer update and then failed with
        # ENOSPC. Leave this speed-only cache off on the production path.
        cache = {
            "enabled": False,
            "reason": "persistent XLA cache disabled to bound worker disk use",
        }
        if not args.smoke and manifest.get("state") != "INFRASTRUCTURE_READY":
            raise RuntimeError(
                f"freeze manifest is not runnable: {manifest.get('state')}; "
                "repair the pinned source audit before official training"
            )
        source_manifest_path = Path(
            os.environ.get("FLASHMINI_VIRTUAL_SOURCE_MANIFEST", str(manifest_path))
        )
        if not args.smoke:
            if not source_manifest_path.is_file():
                raise RuntimeError(
                    f"pinned virtual source manifest is missing: {source_manifest_path}"
                )
            source_manifest = json.loads(source_manifest_path.read_text())
            if source_manifest.get("data_view", {}).get("fingerprint") != manifest["data_view"]["fingerprint"]:
                raise RuntimeError("virtual source manifest fingerprint differs from the frozen run")
        # The full worker is intentionally gated on the runtime's FSDP/SPMD
        # availability.  A plain replicated 1B model would violate the 16 GiB
        # per-chip memory contract, so it must never be launched accidentally.
        if not args.smoke:
            try:
                from importlib import import_module

                import_module("torch.distributed.checkpoint")
                import_module("torch_xla.experimental.distributed_checkpoint")
                import_module("torch_xla.experimental.spmd_fully_sharded_data_parallel")
            except ImportError as exc:
                raise RuntimeError(
                    "PyTorch/XLA SPMD FSDP and distributed checkpoint support are "
                    "required; refusing unsharded 1B launch"
                ) from exc
        if run_smoke:
            status.emit("smoke_start", phase="xla_compile", topology=topology)
        smoke = _run_reduced_smoke(
            topology=topology,
            allow_local_cpu=args.allow_local_cpu or args.smoke,
            manifest=manifest,
            run_dir=run_dir,
            status=status,
        ) if run_smoke else None
        if args.smoke:
            result = {
                "status": "SMOKE_READY",
                "run_id": manifest["run_id"], "session_id": status.session_id,
                "topology": topology, "xla_cache": cache, "smoke": smoke,
                "manifest": str(manifest_path),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "python_version": platform.python_version(),
            }
        else:
            status.emit("official_training_start", phase="xla_compile")
            result = _run_official(manifest, run_dir, status, topology)
            result["xla_cache"] = cache
            if smoke is not None:
                result["preflight_smoke"] = smoke
        atomic_write_json(run_dir / "result_manifest.json", result)
        status.update(phase="complete", event="worker_complete",
                      global_exact_tokens=result.get("training", {}).get("exact_tokens", 0))
        return 0
    except Exception as exc:  # noqa: BLE001 - convert worker failure to manifest
        error_traceback = traceback.format_exc()
        result = {"status": "BLOCKED_" + type(exc).__name__.upper(), "error": str(exc),
                  "traceback": error_traceback,
                  "run_id": manifest.get("run_id"), "session_id": status.session_id}
        atomic_write_json(run_dir / "result_manifest.json", result)
        status.update(phase="failed", event="worker_failed", error=str(exc),
                      traceback=error_traceback)
        print(f"FLASHMINI_WORKER_ERROR {exc}\n{error_traceback}",
              file=sys.stderr, flush=True)
        return 2
    finally:
        faulthandler.cancel_dump_traceback_later()
        if diagnostic_handle is not None:
            try:
                diagnostic_handle.flush()
            except OSError:
                pass
            try:
                diagnostic_handle.close()
            except OSError:
                pass
        status.stop()


if __name__ == "__main__":
    raise SystemExit(main())
