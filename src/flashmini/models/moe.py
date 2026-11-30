"""Sparse top-k Mixture-of-Experts with optional shared expert.

Implements token-choice routing with an auxiliary load-balancing loss and
router entropy/load statistics for the measurement harness.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import MoEConfig


def topk_router(
    x: torch.Tensor,
    router: nn.Linear,
    num_experts: int,
    top_k: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
]:
    """Route tokens to top-k experts.

    Returns (expert_indices, expert_weights, router_logits, aux_loss, aux_stats).
    aux_loss is the frozen C switch-style scalar (byte-identical, so pipeline
    disabled or whole-batch reproduces C exactly). aux_stats carries the additive
    sufficient statistics (exp_counts, prob_sum, token_count, slot_count) used to
    recompute the logical-batch aux exactly in the microbatch pipeline.
    x: (B*T, d_model)
    """
    logits = router(x)  # (N, num_experts)
    weights, indices = torch.topk(logits, top_k, dim=-1)  # (N, top_k)
    weights = F.softmax(weights, dim=-1)

    # Aux load-balancing loss (switch-style): fraction routed * fraction prob.
    # Scalar, IDENTICAL to the frozen C reference so the D trajectory is unchanged
    # whenever the pipeline is disabled or runs whole-batch.
    probs = F.softmax(logits, dim=-1)
    counts = torch.zeros(num_experts, device=x.device, dtype=torch.float32)
    counts.scatter_add_(0, indices.reshape(-1),
                        torch.ones(indices.numel(), dtype=torch.float32, device=x.device))
    # Two distinct denominators (frozen C): routed fraction uses votes (N*top_k),
    # probability fraction uses tokens (N).  Both are additive across
    # microbatches so the logical-batch aux is exactly recomputable.
    slot_count = indices.numel()  # N * top_k -> denominator of frac_routed
    token_count = x.shape[0]      # N         -> denominator of frac_prob
    frac_routed = counts / slot_count
    frac_prob = probs.mean(dim=0)  # == prob_sum / N
    aux_loss = (num_experts * (frac_routed * frac_prob).sum())
    aux_stats = {"exp_counts": counts, "prob_sum": probs.sum(dim=0),
                 "token_count": token_count, "slot_count": slot_count}
    return indices, weights, logits, aux_loss, aux_stats


def _dense_xla_dispatch(
    flat: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    experts: nn.ModuleList,
) -> torch.Tensor:
    """Run static-shape expert dispatch for XLA SPMD.

    XLA SPMD cannot use data-dependent Python slice lengths inside the model
    forward. Evaluating each expert over the fixed token shape and masking its
    gate weights keeps routing exact and avoids a host synchronization in the
    compiled forward. The ordinary sparse path remains in use on CPU/CUDA.
    """
    out = torch.zeros_like(flat)
    for expert_id, expert in enumerate(experts):
        route_weight = (weights * (indices == expert_id).to(weights.dtype)).sum(dim=-1)
        expert_out = expert(flat)
        contribution = expert_out * route_weight.unsqueeze(-1)
        out = out + contribution.to(out.dtype)
    return out


class MoE(nn.Module):
    """Token-choice MoE with shared expert."""

    def __init__(self, d_model: int, config: MoEConfig):
        super().__init__()
        self.d_model = d_model
        self.config = config
        self.router = nn.Linear(d_model, config.num_experts, bias=False)
        # experts: (num_experts, d_model, expert_intermediate) for gate, then up
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, config.expert_intermediate, bias=False),
                    nn.GELU(),
                    nn.Linear(config.expert_intermediate, d_model, bias=False),
                )
                for _ in range(config.num_experts)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, config.expert_intermediate, bias=False),
                    nn.GELU(),
                    nn.Linear(config.expert_intermediate, d_model, bias=False),
                )
                for _ in range(config.shared_experts)
            ]
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, C = x.shape
        flat = x.reshape(B * T, C)
        indices, weights, logits, aux_loss, aux_stats = topk_router(
            flat, self.router, self.config.num_experts, self.config.top_k
        )

        if flat.device.type == "xla":
            # SPMD requires static-shape execution. Masking gates preserves the
            # same top-k mixture without converting routing counts to Python.
            out = _dense_xla_dispatch(flat, indices, weights, self.experts)
        else:
            out = torch.zeros_like(flat)
            num_experts = self.config.num_experts
            top_k = self.config.top_k
            flat_indices = indices.reshape(-1)
            order = torch.argsort(flat_indices, stable=True)
            counts = [int(count) for count in aux_stats["exp_counts"].detach().cpu().tolist()]
            start = 0
            for e, count in enumerate(counts):
                if count == 0:
                    continue
                rows = order[start:start + count]
                start += count
                token_ids = torch.div(rows, top_k, rounding_mode="floor")
                slot = rows - token_ids * top_k
                expert_out = self.experts[e](flat[token_ids])
                # The router keeps probabilities in float32; BF16-loaded
                # backbones require the contribution to match dispatch dtype.
                contribution = expert_out * weights[token_ids, slot].unsqueeze(-1)
                out.index_add_(0, token_ids, contribution.to(out.dtype))

        # Shared experts
        for se in self.shared_experts:
            out = out + se(flat)

        out = out.reshape(B, T, C)

        # Statistics for harness
        stats = {
            "router_aux_loss": aux_loss,
            "router_entropy": _router_entropy(logits),
            "expert_load": _expert_load(indices, self.config.num_experts),
        }
        # Sufficient statistics for exact logical-batch aux aggregation
        # across pipeline microbatches (sums are additive).
        stats["router_exp_counts"] = aux_stats["exp_counts"]
        stats["router_prob_sum"] = aux_stats["prob_sum"]
        stats["router_token_count"] = torch.as_tensor(aux_stats["token_count"], dtype=torch.float32, device=x.device)
        stats["router_slot_count"] = torch.as_tensor(aux_stats["slot_count"], dtype=torch.float32, device=x.device)
        return out, stats


def _router_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    return -(probs * probs.clamp_min(1e-9).log()).sum(-1).mean()


def _expert_load(indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    counts = torch.zeros(num_experts, device=indices.device)
    counts.scatter_add_(0, indices.reshape(-1), torch.ones_like(indices.reshape(-1), dtype=torch.float32))
    return counts / indices.numel()
