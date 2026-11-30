from __future__ import annotations

import json
import shutil
import sys
import time
import types
from pathlib import Path

import torch

from flashmini.config import FlashMiniConfig, GatedDeltaNetConfig, KVConfig, MoEConfig, PLEConfig
from flashmini.data_v4.source import SourceCursor
from flashmini.data_v4.virtual import VirtualBatchStream, VirtualCorpus
from flashmini.models import FlashMiniModel
from flashmini.observability import StatusLogger, Watchdog
from flashmini.optim import build_optimizer
from flashmini.production import (
    CHECKPOINT_INTERVAL_TOKENS,
    PREVIEW_PAUSE_TOKENS,
    TOTAL_TRAINING_TOKENS,
    checkpoint_boundary,
    freeze_manifest,
    load_production_config,
    parameter_report,
    validate_freeze_manifest,
)
from flashmini.production_checkpoint import (
    DurableCheckpointManager,
    FilesystemRemoteBackend,
    KaggleDatasetRemoteBackend,
    load_spmd_checkpoint,
    save_full_checkpoint,
    verify_checkpoint,
)
from flashmini.production_metrics import MetricsLedger
from flashmini.tpu_backend import SessionBudget


def test_build_optimizer_applies_and_records_production_betas():
    optimizer = build_optimizer(torch.nn.Linear(2, 2), lr=1e-3, betas=(0.9, 0.95))
    assert optimizer.defaults["betas"] == (0.9, 0.95)
    assert optimizer._flashmini_recipe["betas"] == [0.9, 0.95]
    assert optimizer.defaults["capturable"] is False


def test_frozen_one_b_config_and_report():
    config = load_production_config()
    report = parameter_report(config)
    assert 950_000_000 <= report["total_learned_parameters"] <= 1_050_000_000
    assert report["kvc_parameter_contribution"] == 0
    assert report["ple_parameters"] > 0
    assert report["moe_expert_parameters"] > report["attention_parameters"]
    assert report["categories_sum"] == report["total_learned_parameters"]


def test_freeze_manifest_declares_long_trajectory(tmp_path):
    path = tmp_path / "freeze.json"
    manifest = freeze_manifest(path)
    validate_freeze_manifest(manifest)
    assert manifest["trajectory"]["total_training_tokens"] == TOTAL_TRAINING_TOKENS
    assert manifest["trajectory"]["preview_pause_tokens"] == PREVIEW_PAUSE_TOKENS
    assert manifest["data_view"]["full_corpus_materialization_required"] is False
    assert json.loads(path.read_text())["model_config_sha256"] == manifest["model_config_sha256"]


def test_checkpoint_boundary_is_first_crossed_threshold():
    assert checkpoint_boundary(CHECKPOINT_INTERVAL_TOKENS - 10, 20) == {
        "checkpoint_threshold_tokens": CHECKPOINT_INTERVAL_TOKENS,
        "actual_tokens_seen": CHECKPOINT_INTERVAL_TOKENS + 10,
        "overshoot_tokens": 10,
    }
    assert checkpoint_boundary(0, CHECKPOINT_INTERVAL_TOKENS - 1) is None


class _Tok:
    eos_token_id = 9

    def __call__(self, text, add_special_tokens=False):
        del add_special_tokens
        return {"input_ids": [ord(char) % 8 for char in text]}


def test_virtual_cursor_is_deterministic_and_resumable():
    recipe = {"name": "r", "target_tokens": 8, "seed": 17,
              "domains": {"code": {"weight": 1.0, "sources": ["s"]}}}
    source = {"s": {"dataset_id": "owner/data", "revision": "a" * 40,
                      "text_field": "text", "domain": "code"}}
    a = VirtualCorpus(recipe, source, tokenizer_identity="gpt2@" + "b" * 40, seq_len=8)
    rows = a.accept_window("code", a.source_for("code"),
                           [{"document_id": "b", "text": "abcd"}, {"document_id": "a", "text": "abcd"}],
                           tokenizer=_Tok())
    assert rows
    state = a.state()
    b = VirtualCorpus(recipe, source, tokenizer_identity="gpt2@" + "b" * 40, seq_len=8)
    b.restore(state)
    assert b.state()["cursor"] == state["cursor"]
    assert b.scheduler.actual == a.scheduler.actual


def test_virtual_batch_stream_preserves_pending_tokens_on_restore():
    recipe = {"name": "r", "target_tokens": 64, "seed": 17,
              "domains": {"code": {"weight": 1.0, "sources": ["s"]}}}
    source = {"s": {"dataset_id": "owner/data", "revision": "a" * 40,
                      "text_field": "text", "domain": "code"}}
    corpus = VirtualCorpus(recipe, source, tokenizer_identity="gpt2@" + "b" * 40, seq_len=4)

    class Tokenizer(_Tok):
        eos_token_id = 9

    def reader(virtual_source, cursor, limit):
        del virtual_source, limit
        start = int(cursor.offset)
        rows = [{"document_id": str(start), "text": "abcdefgh"}]
        return rows, SourceCursor(offset=start + 1)

    stream = VirtualBatchStream(corpus, tokenizer=Tokenizer(), reader=reader, window_documents=1)
    first_inputs, first_labels = stream.next_batch(1)
    assert first_inputs.shape == (1, 4)
    state = stream.state()
    restored = VirtualBatchStream(
        VirtualCorpus(recipe, source, tokenizer_identity="gpt2@" + "b" * 40, seq_len=4),
        tokenizer=Tokenizer(), reader=reader, window_documents=1,
    )
    restored.restore(state)
    next_a = stream.next_batch(1)
    next_b = restored.next_batch(1)
    assert first_labels.shape == (1, 4)
    assert (next_a[0] == next_b[0]).all()
    assert (next_a[1] == next_b[1]).all()


def test_status_files_are_atomic_and_watchdog_distinguishes_compile(tmp_path):
    status = StatusLogger(tmp_path, run_id="r", heartbeat_interval=0.1)
    status.start()
    status.update(progress=True, phase="training", global_step=1, global_exact_tokens=32, recent_loss=2.0)
    time.sleep(0.12)
    status.stop()
    assert json.loads((tmp_path / "status/heartbeat.json").read_text())["global_step"] == 1
    assert json.loads((tmp_path / "run_status.json").read_text())["tokens_seen"] == 32

    clock = iter([0.0, 10.0, 20.0])
    watchdog = Watchdog(compile_timeout_seconds=15, now=lambda: next(clock))
    watchdog.set_phase("xla_compile")
    assert watchdog.poll() is None
    assert watchdog.poll()["event"] == "XLA_COMPILE_TIMEOUT"


def test_full_checkpoint_remote_replacement(tmp_path):
    config = FlashMiniConfig(vocab_size=17, d_model=8, num_layers=1, num_heads=1,
                             head_dim=8, max_seq_len=4)
    model = FlashMiniModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    identity = {"model_config_sha256": __import__("flashmini.production", fromlist=["model_config_sha256"]).model_config_sha256(config),
                "data_view_fingerprint": "d", "tokenizer_fingerprint": "t"}
    first = tmp_path / "first"
    manifest = save_full_checkpoint(first, model=model, optimizer=optimizer, step=1,
                                    exact_tokens=8, config=config, identity=identity,
                                    data_cursor={"offset": 1})
    assert verify_checkpoint(first)["checkpoint_sha256"] == manifest["checkpoint_sha256"]
    remote = FilesystemRemoteBackend(tmp_path / "remote")
    manager = DurableCheckpointManager(tmp_path / "local", remote)
    result = manager.save_and_sync(step=2, model=model, optimizer=optimizer, exact_tokens=16,
                                   config=config, identity=identity, data_cursor={"offset": 2})
    assert Path(result["local_path"]).is_dir()
    assert (tmp_path / "remote/LATEST.json").is_file()


def test_spmd_checkpoint_preserves_shard_tree_through_remote_roundtrip(tmp_path, monkeypatch):
    import torch.distributed.checkpoint as dist_cp

    def fake_save(*, state_dict, storage_writer, planner):
        del planner
        torch.save(state_dict, Path(storage_writer) / "shards.pt")

    def fake_load(*, state_dict, storage_reader, planner):
        del planner
        saved = torch.load(Path(storage_reader) / "shards.pt", map_location="cpu", weights_only=False)
        state_dict.update(saved)

    monkeypatch.setattr(dist_cp, "save", fake_save)
    monkeypatch.setattr(dist_cp, "load", fake_load)
    monkeypatch.setattr(dist_cp, "FileSystemWriter", lambda path: Path(path))
    monkeypatch.setattr(dist_cp, "FileSystemReader", lambda path: Path(path))
    xla_root = types.ModuleType("torch_xla")
    xla_root.__path__ = []
    experimental = types.ModuleType("torch_xla.experimental")
    experimental.__path__ = []
    xla_dcp = types.ModuleType("torch_xla.experimental.distributed_checkpoint")
    xla_dcp.SPMDSavePlanner = lambda: object()
    xla_dcp.SPMDLoadPlanner = lambda: object()
    xla_dcp.prime_optimizer = lambda optimizer: None
    monkeypatch.setitem(sys.modules, "torch_xla", xla_root)
    monkeypatch.setitem(sys.modules, "torch_xla.experimental", experimental)
    monkeypatch.setitem(sys.modules, "torch_xla.experimental.distributed_checkpoint", xla_dcp)

    config = FlashMiniConfig(vocab_size=17, d_model=8, num_layers=1, num_heads=1,
                             head_dim=8, max_seq_len=4)
    model = FlashMiniModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    identity = {"model_config_sha256": __import__("flashmini.production", fromlist=["model_config_sha256"]).model_config_sha256(config)}
    remote = FilesystemRemoteBackend(tmp_path / "remote")
    manager = DurableCheckpointManager(tmp_path / "local", remote)

    result = manager.save_and_sync(
        step=1,
        spmd=True,
        model=model,
        optimizer=optimizer,
        exact_tokens=8,
        config=config,
        identity=identity,
        data_cursor={"offset": 1},
    )

    local_checkpoint = Path(result["local_path"])
    remote_checkpoint = remote.latest_path()
    assert remote_checkpoint is not None
    assert (local_checkpoint / "dcp/shards.pt").is_file()
    assert (remote_checkpoint / "dcp/shards.pt").is_file()
    assert verify_checkpoint(remote_checkpoint)["format"] == "spmd_dcp_v1"
    restored = load_spmd_checkpoint(
        local_checkpoint, model=model, optimizer=optimizer, expected_identity=identity
    )
    assert restored["data_cursor"] == {"offset": 1}
    assert restored["step"] == 1

    provider = tmp_path / "kaggle_provider"

    def dataset_upload(handle, local_dir, version_notes=""):
        assert handle == "owner/checkpoints"
        assert "checkpoint" in version_notes
        if provider.exists():
            shutil.rmtree(provider)
        shutil.copytree(local_dir, provider)

    def dataset_download(handle, *, output_dir, force_download=False):
        assert handle == "owner/checkpoints"
        assert force_download is True
        shutil.copytree(provider, output_dir, dirs_exist_ok=True)
        return output_dir

    provider.mkdir()
    (provider / "LATEST.json").write_text(json.dumps({"checkpoint": None}))
    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(
        dataset_upload=dataset_upload,
        dataset_download=dataset_download,
    ))
    kaggle_manager = DurableCheckpointManager(
        tmp_path / "kaggle_local",
        KaggleDatasetRemoteBackend("owner/checkpoints", tmp_path / "kaggle_cache"),
    )
    kaggle_manager.save_and_sync(
        step=2,
        spmd=True,
        model=model,
        optimizer=optimizer,
        exact_tokens=16,
        config=config,
        identity=identity,
        data_cursor={"offset": 2},
    )
    kaggle_restored = KaggleDatasetRemoteBackend(
        "owner/checkpoints", tmp_path / "kaggle_restore"
    ).latest_path()
    assert kaggle_restored is not None
    assert (kaggle_restored / "dcp/shards.pt").is_file()
    assert verify_checkpoint(kaggle_restored)["format"] == "spmd_dcp_v1"


def test_remote_failure_keeps_previous_verified_checkpoint(tmp_path):
    config = FlashMiniConfig(vocab_size=17, d_model=8, num_layers=1, num_heads=1,
                             head_dim=8, max_seq_len=4)
    model = FlashMiniModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    identity = {"model_config_sha256": __import__("flashmini.production", fromlist=["model_config_sha256"]).model_config_sha256(config)}
    remote = FilesystemRemoteBackend(tmp_path / "remote")
    manager = DurableCheckpointManager(tmp_path / "local", remote)
    manager.save_and_sync(step=1, model=model, optimizer=optimizer, exact_tokens=8,
                          config=config, identity=identity, data_cursor={"offset": 1})

    class FailingRemote(FilesystemRemoteBackend):
        def publish(self, local_checkpoint, manifest):
            raise OSError("injected upload failure")

    broken = DurableCheckpointManager(tmp_path / "local", FailingRemote(tmp_path / "remote"))
    try:
        broken.save_and_sync(step=2, model=model, optimizer=optimizer, exact_tokens=16,
                             config=config, identity=identity, data_cursor={"offset": 2})
    except OSError:
        pass
    else:
        raise AssertionError("injected remote failure unexpectedly succeeded")
    assert verify_checkpoint(tmp_path / "remote/checkpoint_step_1")["step"] == 1
    assert (tmp_path / "local/checkpoint_step_1").is_dir()


def test_kaggle_dataset_backend_round_trips_verified_checkpoint(tmp_path, monkeypatch):
    config = FlashMiniConfig(vocab_size=17, d_model=8, num_layers=1, num_heads=1,
                             head_dim=8, max_seq_len=4)
    model = FlashMiniModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    identity = {"model_config_sha256": __import__("flashmini.production", fromlist=["model_config_sha256"]).model_config_sha256(config)}
    provider = tmp_path / "provider"

    def dataset_upload(handle, local_dir, version_notes=""):
        assert handle == "owner/checkpoints"
        assert "checkpoint" in version_notes
        if provider.exists():
            shutil.rmtree(provider)
        shutil.copytree(local_dir, provider)

    def dataset_download(handle, *, output_dir, force_download=False):
        assert handle == "owner/checkpoints"
        assert force_download is True
        shutil.copytree(provider, output_dir, dirs_exist_ok=True)
        return output_dir

    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(
        dataset_upload=dataset_upload, dataset_download=dataset_download,
    ))
    provider.mkdir()
    (provider / "LATEST.json").write_text(json.dumps({"checkpoint": None}))
    fresh = KaggleDatasetRemoteBackend("owner/checkpoints", tmp_path / "cache")
    assert fresh.latest_path() is None

    manager = DurableCheckpointManager(
        tmp_path / "local",
        KaggleDatasetRemoteBackend("owner/checkpoints", tmp_path / "cache2"),
    )
    result = manager.save_and_sync(
        step=1, model=model, optimizer=optimizer, exact_tokens=8,
        config=config, identity=identity, data_cursor={"offset": 1},
    )
    assert result["remote"]["checkpoint_sha256"]
    restored_backend = KaggleDatasetRemoteBackend("owner/checkpoints", tmp_path / "cache3")
    restored = restored_backend.latest_path()
    assert restored is not None
    assert verify_checkpoint(restored)["step"] == 1


def test_session_budget_reserves_checkpoint_window():
    budget = SessionBudget(hard_limit_seconds=100, reserve_seconds=25, started_at=10)
    assert budget.soft_limit_seconds == 75
    assert budget.should_soft_stop(now=85)
    assert budget.seconds_remaining(now=85) == 0


def test_reduced_resume_matches_uninterrupted_update(tmp_path):
    config = FlashMiniConfig(
        architecture_version=3,
        experiment_mode="screening",
        vocab_size=31,
        d_model=16,
        num_layers=2,
        num_heads=2,
        head_dim=8,
        gdn_per_attention=1,
        attention_layers=[0, 1],
        max_seq_len=8,
        use_ple=True,
        moe=MoEConfig(num_experts=2, top_k=1, shared_experts=1, expert_intermediate=16),
        gdn=GatedDeltaNetConfig(d_state=8, chunk_size=4, residual_in_mixer=False),
        ple=PLEConfig(
            ngram=3, ngram_vocab_size_base=31, heads_per_ngram=2, embed_dim=32,
            injection_layer=0, eos_id=30, sparse=False,
        ),
        kvc=KVConfig(enabled=True),
    )
    torch.manual_seed(123)
    uninterrupted = FlashMiniModel(config)
    uninterrupted_optimizer = build_optimizer(uninterrupted, 1e-3)
    input_ids = torch.randint(0, config.vocab_size, (2, config.max_seq_len))
    labels = torch.roll(input_ids, -1, dims=1)

    def update(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids, labels=labels)["loss"]
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    update(uninterrupted, uninterrupted_optimizer)
    identity = {"model_config_sha256": __import__("flashmini.production", fromlist=["model_config_sha256"]).model_config_sha256(config)}
    checkpoint = save_full_checkpoint(
        tmp_path / "resume",
        model=uninterrupted,
        optimizer=uninterrupted_optimizer,
        step=1,
        exact_tokens=16,
        config=config,
        identity=identity,
        data_cursor={"sequence": 1},
    )
    del checkpoint
    resumed = FlashMiniModel(config)
    resumed_optimizer = build_optimizer(resumed, 1e-3)
    payload = torch.load(tmp_path / "resume/state.pt", map_location="cpu", weights_only=False)
    resumed.load_state_dict(payload["model_state_dict"])
    resumed_optimizer.load_state_dict(payload["optimizer_state_dict"])
    assert update(uninterrupted, uninterrupted_optimizer) == update(resumed, resumed_optimizer)
    assert all(torch.equal(left, right) for left, right in zip(uninterrupted.parameters(), resumed.parameters()))


def test_metrics_milestones_are_cumulative_and_append_only(tmp_path):
    ledger = MetricsLedger(tmp_path)
    ledger.append("train_status", global_step=1, global_exact_tokens=32)
    ledger.append_milestone(checkpoint_threshold_tokens=25_000_000,
                            actual_tokens_seen=25_000_032, global_step=2,
                            checkpoint_sha256="a")
    ledger.append_milestone(checkpoint_threshold_tokens=50_000_000,
                            actual_tokens_seen=50_000_032, global_step=3,
                            checkpoint_sha256="b")
    assert [row["checkpoint_sha256"] for row in ledger.milestones()] == ["a", "b"]
    assert len(ledger.tail(10)) == 3
