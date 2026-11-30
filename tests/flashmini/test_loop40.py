"""Loop40 schedule, cache, parameter, and restore invariants."""

import os
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from flashmini.config import FlashMiniConfig, GatedDeltaNetConfig, KVConfig, MoEConfig, PLEConfig
from flashmini.models import FlashMiniModel
from flashmini.hf_adapter import FlashMiniConfig as HFConfig, FlashMiniForCausalLM
from flashmini.production import DEFAULT_CONFIG, DEFAULT_LOOP40_CONFIG, load_production_config, parameter_report
from flashmini.xla_training import XLATrainingConfig, train_xla


def _small_config() -> FlashMiniConfig:
    return FlashMiniConfig(
        architecture_version=3,
        experiment_mode="screening",
        vocab_size=97,
        d_model=32,
        num_layers=20,
        num_heads=2,
        head_dim=16,
        attention_layers=[3, 7],
        max_seq_len=16,
        use_hyperconnection=True,
        hc_count=4,
        hc_lowrank=8,
        loop_middle_start=9,
        loop_middle_end=18,
        loop_middle_passes=3,
        loop_gate_init_logit=-8.0,
        use_ple=True,
        moe=MoEConfig(num_experts=2, top_k=1, shared_experts=1, expert_intermediate=32),
        gdn=GatedDeltaNetConfig(d_state=16, chunk_size=4, short_conv_kernel=3),
        ple=PLEConfig(
            ngram_vocab_size_base=97,
            heads_per_ngram=2,
            embed_dim=64,
            injection_layer=1,
            eos_id=96,
            sparse=False,
            offload="cpu",
        ),
        kvc=KVConfig(enabled=True, scale_group_size=16),
    )


def test_loop40_manifest_has_40_visits_and_exact_unique_parameters():
    baseline = load_production_config(DEFAULT_CONFIG)
    looped = load_production_config(DEFAULT_LOOP40_CONFIG)
    base_report = parameter_report(baseline)
    loop_report = parameter_report(looped)

    assert looped.kvc_role(3) == "source"  # one-based layer 4
    assert looped.kvc_role(7) == "reuse"  # one-based layer 8
    assert loop_report["middle_loop_one_based_layers"] == [9, 18]
    assert loop_report["middle_loop_passes"] == 3
    assert loop_report["architecture_visits"] == 40
    assert base_report["total_learned_parameters"] == 1_001_859_456
    assert loop_report["loop_gate_parameters"] == 6_144
    assert loop_report["base_parameters_before_loop_gates"] == base_report["total_learned_parameters"]
    assert loop_report["unique_learned_parameters_including_gates"] == 1_001_865_600
    assert loop_report["categories_sum"] == loop_report["total_learned_parameters"]
    assert looped.num_layers + (looped.loop_middle_passes - 1) * 10 == 40


def test_loop40_runs_expected_visits_and_cache_matches_full_prompt():
    torch.manual_seed(31)
    model = FlashMiniModel(_small_config()).eval()
    visits = [0] * model.config.num_layers
    hooks = [
        block.register_forward_hook(lambda _module, _args, _result, i=i: visits.__setitem__(i, visits[i] + 1))
        for i, block in enumerate(model.blocks)
    ]
    input_ids = torch.randint(0, model.config.vocab_size, (1, 9))
    with torch.no_grad():
        full_logits = model(input_ids)["logits"]
    for hook in hooks:
        hook.remove()
    assert visits == [1] * 8 + [3] * 10 + [1] * 2

    with torch.no_grad():
        cache = None
        chunk_logits = []
        for begin, end in ((0, 2), (2, 6), (6, 9)):
            result = model.prefill(input_ids[:, begin:end], cache=cache)
            cache = result["cache"]
            chunk_logits.append(result["logits"])
        chunked_logits = torch.cat(chunk_logits, dim=1)

        token_cache = None
        token_logits = []
        for position in range(input_ids.shape[1]):
            result = model.decode(input_ids[:, position : position + 1], token_cache)
            token_cache = result["cache"]
            token_logits.append(result["logits"])
        decoded_logits = torch.cat(token_logits, dim=1)

    tolerance = {"rtol": 2e-4, "atol": 2e-5}
    torch.testing.assert_close(chunked_logits, full_logits, **tolerance)
    torch.testing.assert_close(decoded_logits, full_logits, **tolerance)
    assert cache["tokens_seen"] == token_cache["tokens_seen"] == input_ids.shape[1]
    assert "layer:8:pass:0" in token_cache["visits"]
    assert "layer:8:pass:1" in token_cache["visits"]
    assert "layer:8:pass:2" in token_cache["visits"]
    for pass_index in range(3):
        gdn = token_cache["visits"][f"layer:8:pass:{pass_index}"]["gdn"]
        assert gdn["recurrent_state"].shape == (1, 16, 16)
        assert gdn["conv_history"].shape[1] == model.config.gdn.short_conv_kernel - 1


def test_loop40_gate_and_shared_weights_receive_gradients():
    torch.manual_seed(41)
    model = FlashMiniModel(_small_config()).train()
    input_ids = torch.randint(0, model.config.vocab_size, (2, 8))
    loss = model(input_ids, labels=torch.roll(input_ids, -1, dims=1))["loss"]
    loss.backward()
    assert model.loop_gates.grad is not None
    assert torch.isfinite(model.loop_gates.grad).all()
    assert model.loop_gates.grad.abs().sum() > 0
    assert torch.all(model.loop_gates.grad.flatten(1).abs().sum(dim=1) > 0)
    shared = model.blocks[8].mixer.w_gate.weight
    assert shared.grad is not None and torch.isfinite(shared.grad).all()
    assert shared.grad.abs().sum() > 0
    assert len({id(parameter) for parameter in model.blocks[8].parameters()}) == len(
        list(model.blocks[8].parameters())
    )


def test_loop40_hf_export_and_player_adapter_return_matching_cache_logits(tmp_path):
    torch.manual_seed(47)
    adapter = FlashMiniForCausalLM(HFConfig.from_native_config(_small_config())).eval()
    prompt = torch.randint(0, adapter.config.vocab_size, (1, 6))
    next_token = torch.randint(0, adapter.config.vocab_size, (1, 1))
    with torch.no_grad():
        full = adapter.model(torch.cat((prompt, next_token), dim=1))["logits"]
        prefill = adapter(prompt, use_cache=True, return_dict=True)
        decoded = adapter(
            next_token,
            past_key_values=prefill.past_key_values,
            use_cache=True,
            return_dict=True,
        )
    torch.testing.assert_close(decoded.logits[:, -1], full[:, -1], rtol=2e-4, atol=2e-5)
    assert decoded.past_key_values["tokens_seen"] == prompt.shape[1] + 1

    export_dir = tmp_path / "loop40-hf"
    adapter.save_pretrained(export_dir)
    player = AutoModelForCausalLM.from_pretrained(export_dir, trust_remote_code=True).eval()
    assert player.config.loop_middle_start == 9
    assert player.config.loop_middle_end == 18
    assert player.config.loop_middle_passes == 3
    with torch.no_grad():
        player_logits = player.model(torch.cat((prompt, next_token), dim=1))["logits"]
    torch.testing.assert_close(player_logits, full, rtol=0, atol=0)
    generated = player.generate(prompt, max_new_tokens=2, do_sample=False)
    assert generated.shape == (1, prompt.shape[1] + 2)
    with torch.no_grad():
        cache = None
        current = prompt
        for offset in range(2):
            output = player(current, past_key_values=cache, use_cache=True, return_dict=True)
            cache = output.past_key_values
            expected_token = output.logits[:, -1].argmax(dim=-1)
            torch.testing.assert_close(generated[:, prompt.shape[1] + offset], expected_token)
            current = generated[:, prompt.shape[1] + offset : prompt.shape[1] + offset + 1]


def test_loop40_fresh_process_restore_reproduces_next_update(tmp_path):
    cfg = FlashMiniConfig(
        architecture_version=3,
        experiment_mode="screening",
        vocab_size=41,
        d_model=16,
        num_layers=4,
        num_heads=2,
        head_dim=8,
        attention_layers=[0, 1],
        max_seq_len=8,
        use_hyperconnection=True,
        hc_count=4,
        hc_lowrank=4,
        loop_middle_start=3,
        loop_middle_end=3,
        loop_middle_passes=3,
        use_ple=False,
        moe=MoEConfig(num_experts=2, top_k=1, expert_intermediate=16),
        gdn=GatedDeltaNetConfig(d_state=8, chunk_size=4),
        kvc=KVConfig(enabled=True),
    )
    torch.manual_seed(59)
    model = FlashMiniModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = torch.randint(0, cfg.vocab_size, (1, 6))
    second = torch.randint(0, cfg.vocab_size, (1, 6))

    def update(ids):
        optimizer.zero_grad(set_to_none=True)
        loss = model(ids, labels=torch.roll(ids, -1, dims=1))["loss"]
        loss.backward()
        optimizer.step()

    update(first)
    checkpoint = tmp_path / "loop40_resume.pt"
    expected_path = tmp_path / "expected.pt"
    torch.save({
        "config": cfg.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": torch.get_rng_state(),
        "input": second,
    }, checkpoint)
    update(second)
    torch.save(model.state_dict(), expected_path)

    child_code = r'''
import sys, torch
from flashmini.config import FlashMiniConfig
from flashmini.models import FlashMiniModel
saved = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
cfg = FlashMiniConfig.from_dict(saved["config"])
model = FlashMiniModel(cfg)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
model.load_state_dict(saved["model"])
optimizer.load_state_dict(saved["optimizer"])
torch.set_rng_state(saved["rng"])
optimizer.zero_grad(set_to_none=True)
ids = saved["input"]
loss = model(ids, labels=torch.roll(ids, -1, dims=1))["loss"]
loss.backward()
optimizer.step()
torch.save(model.state_dict(), sys.argv[2])
'''
    environment = dict(os.environ)
    source_root = str(Path(__file__).resolve().parents[2] / "src")
    environment["PYTHONPATH"] = source_root + os.pathsep + environment.get("PYTHONPATH", "")
    subprocess.run(
        [sys.executable, "-c", child_code, str(checkpoint), str(tmp_path / "restored.pt")],
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    expected = torch.load(expected_path, map_location="cpu", weights_only=False)
    restored = torch.load(tmp_path / "restored.pt", map_location="cpu", weights_only=False)
    assert expected.keys() == restored.keys()
    for name in expected:
        torch.testing.assert_close(restored[name], expected[name], rtol=0, atol=0, msg=name)


def test_xla_training_saves_durable_checkpoint_after_first_update(tmp_path):
    class Dataset:
        metrics = {}

        def __init__(self):
            self.rows = 0

        def next_batch(self, batch_size):
            self.rows += batch_size
            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long).numpy()
            labels = torch.tensor([[2, 3, 4, 5]], dtype=torch.long).numpy()
            return ids, labels

        def state(self):
            return {"rows": self.rows}

    class Backend:
        device = torch.device("cpu")
        compile_count = 0

        def shard_batch(self, ids, labels):
            return ids, labels

        def optimizer_step(self, optimizer, barrier=True):
            optimizer.step()

        def mark_step(self):
            return None

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(8, 4)
            self.head = torch.nn.Linear(4, 8)

        def forward(self, input_ids, labels):
            logits = self.head(self.embed(input_ids))
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 8), labels.reshape(-1))
            return {"loss": loss, "stats": {}}

    model = ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    saved = []
    status = __import__("flashmini.observability", fromlist=["StatusLogger"]).StatusLogger(
        tmp_path, run_id="loop40-smoke", heartbeat_interval=3600
    )
    result = train_xla(
        model,
        optimizer,
        Dataset(),
        backend=Backend(),
        config=XLATrainingConfig(
            batch_size=1, sequence_length=4, target_tokens=100,
            stop_after_tokens=4, checkpoint_interval_tokens=100,
        ),
        status=status,
        checkpoint=lambda row: saved.append(dict(row)) or {
            "latest_checkpoint": "checkpoint_step_1", "checkpoint_sha256": "abc123"
        },
    )
    assert result["step"] == 1
    assert result["exact_tokens"] == 4
    assert len(saved) == 1
    assert saved[0]["checkpoint_reason"] == "first_optimizer_step"
    assert saved[0]["step"] == 1
