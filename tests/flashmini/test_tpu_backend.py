from __future__ import annotations

import sys
import types

import torch

from flashmini.tpu_backend import TPUBackend, TPUBackendConfig


def test_persistent_xla_cache_is_opt_in():
    assert TPUBackendConfig().enable_persistent_cache is False
    assert TPUBackendConfig(cache_dir="/tmp/xla-cache").enable_persistent_cache is False


def test_spmd_backend_wraps_model_and_shards_forward_tensors(monkeypatch):
    recorded = {"shardings": [], "wrapper": None}

    class FakeSpmd:
        @staticmethod
        def mark_sharding(tensor, mesh, spec):
            recorded["shardings"].append((tensor, mesh, spec))
            return tensor

    class FakeFSDP:
        def __init__(self, module, *, mesh, shard_output):
            recorded["wrapper"] = {"module": module, "mesh": mesh, "shard_output": shard_output}

    xla_root = types.ModuleType("torch_xla")
    xla_root.__path__ = []
    experimental = types.ModuleType("torch_xla.experimental")
    experimental.__path__ = []
    fsdp = types.ModuleType("torch_xla.experimental.spmd_fully_sharded_data_parallel")
    fsdp.SpmdFullyShardedDataParallel = FakeFSDP
    monkeypatch.setitem(sys.modules, "torch_xla", xla_root)
    monkeypatch.setitem(sys.modules, "torch_xla.experimental", experimental)
    monkeypatch.setitem(sys.modules, "torch_xla.experimental.spmd_fully_sharded_data_parallel", fsdp)

    backend = TPUBackend(TPUBackendConfig(world_size=8))
    backend.xm = types.SimpleNamespace()
    backend.device = torch.device("cpu")
    backend.xs = FakeSpmd
    backend.mesh = object()
    backend.spmd = True

    model = torch.nn.Linear(4, 4)
    wrapped = backend.shard_model(model)
    assert isinstance(wrapped, FakeFSDP)
    assert recorded["wrapper"]["mesh"] is backend.mesh

    output = {
        "logits": torch.ones(2, 3, 4),
        "loss": torch.ones(()),
        "stats": {"router_aux_loss": [torch.ones(())]},
    }
    recorded["wrapper"]["shard_output"](output, backend.mesh)
    assert [row[2] for row in recorded["shardings"]] == [
        ("fsdp", None, None), (), (),
    ]


def test_spmd_backend_shards_batch_and_uses_local_optimizer_step():
    recorded = []

    class FakeSpmd:
        @staticmethod
        def mark_sharding(tensor, mesh, spec):
            recorded.append((mesh, spec))
            # XLA 2.8 returns a wrapper here; the backend must keep the
            # original annotated tensor for model execution/checkpointing.
            return object()

    backend = TPUBackend(TPUBackendConfig(world_size=8))
    backend.xm = types.SimpleNamespace(optimizer_step=lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("SPMD must not use xm.optimizer_step")
    ))
    backend.device = torch.device("cpu")
    backend.xs = FakeSpmd
    backend.mesh = object()
    backend.spmd = True
    input_ids = torch.ones(8, 4, dtype=torch.long)
    labels = torch.zeros_like(input_ids)
    sharded_inputs, sharded_labels = backend.shard_batch(input_ids, labels)
    assert sharded_inputs is input_ids and sharded_labels is labels
    assert [spec for _, spec in recorded] == [("fsdp", None), ("fsdp", None)]

    updates = []
    backend.optimizer_step(types.SimpleNamespace(step=lambda: updates.append("step")))
    assert updates == ["step"]
    assert backend.step_count == 1
