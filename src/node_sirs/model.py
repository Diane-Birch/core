"""
Neural message-passing SIRS model over individual trees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NodeSIRSConfig


def _normalize_feats(coords: torch.Tensor) -> torch.Tensor:
    mean = coords.mean(dim=0, keepdim=True)
    std = coords.std(dim=0, keepdim=True).clamp_min(1.0)
    return (coords - mean) / std


def _aggregate_messages(edge_index: torch.LongTensor, src_values: torch.Tensor, num_nodes: int) -> torch.Tensor:
    src, dst = edge_index
    agg = torch.zeros(num_nodes, device=src_values.device, dtype=src_values.dtype)
    deg = torch.zeros(num_nodes, device=src_values.device, dtype=src_values.dtype)

    gathered = src_values[src]
    agg.index_add_(0, dst, gathered)
    deg.index_add_(0, dst, torch.ones_like(gathered))
    deg = deg.clamp_min(1.0)
    return agg / deg


@dataclass
class NodeSIRSSummary:
    S: torch.Tensor
    I: torch.Tensor
    R: torch.Tensor
    infection_prob: torch.Tensor
    event_prob: torch.Tensor
    new_infections: torch.Tensor


class NodeSIRSModel(nn.Module):
    """
    Differentiable SIRS simulator with graph-based infection pressure.
    """

    def __init__(
        self,
        node_feat_dim: int,
        hidden: int = 64,
        config: Optional[NodeSIRSConfig] = None,
    ):
        super().__init__()
        if config is None:
            config = NodeSIRSConfig(hidden=hidden)
        if config.hidden != hidden:
            # keep backward compatibility for callers that still pass hidden directly
            config = config.clone_with(hidden=hidden)
        config.validate()
        self.config = config
        self.beta_mode = self.config.beta_mode

        self.encoder = nn.Sequential(
            nn.Linear(node_feat_dim, self.config.hidden),
            nn.ReLU(),
            nn.Linear(self.config.hidden, self.config.hidden),
            nn.ReLU(),
        )
        if self.beta_mode == "node":
            self.beta_head = nn.Sequential(
                nn.Linear(self.config.hidden + 1, self.config.hidden),
                nn.ReLU(),
                nn.Linear(self.config.hidden, 1),
            )
            self.beta_param = None
        elif self.beta_mode == "global_learnable":
            self.beta_head = None
            self.beta_param = nn.Parameter(torch.tensor(0.0))
        else:
            self.beta_head = None
            self.beta_param = None
            if self.beta_mode == "global_fixed":
                self.register_buffer("beta_constant", torch.tensor(float(self.config.fixed_beta)))
            elif self.beta_mode == "per_year":
                schedule = torch.as_tensor(list(self.config.beta_schedule), dtype=torch.float32)
                self.register_buffer("beta_schedule", schedule)

        if self.config.use_event_head:
            self.event_head = nn.Sequential(
                nn.Linear(self.config.hidden + 1, self.config.hidden),
                nn.ReLU(),
                nn.Linear(self.config.hidden, 1),
            )
        else:
            self.event_head = None

        if self.config.learnable_gamma:
            self.gamma_param = nn.Parameter(torch.tensor(math.log(0.3 / 0.7)))
        else:
            self.register_buffer("gamma_constant", torch.tensor(float(self.config.fixed_gamma)))

        if self.config.learnable_omega:
            self.omega_param = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        else:
            self.register_buffer("omega_constant", torch.tensor(float(self.config.fixed_omega)))

    @property
    def gamma(self) -> torch.Tensor:
        if self.config.learnable_gamma:
            return torch.sigmoid(self.gamma_param)
        return self.gamma_constant

    @property
    def omega(self) -> torch.Tensor:
        if self.config.learnable_omega:
            return torch.sigmoid(self.omega_param)
        return self.omega_constant

    def _infection_pressure(
        self,
        edge_index: Optional[torch.LongTensor],
        I_t: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        mode = self.config.message_mode
        if mode == "graph":
            if edge_index is None or edge_index.numel() == 0:
                return torch.zeros(num_nodes, device=I_t.device, dtype=I_t.dtype)
            return _aggregate_messages(edge_index, I_t, num_nodes)
        if mode == "global_mean":
            mean_val = torch.mean(I_t)
            return mean_val.expand(num_nodes)
        if mode == "none":
            return torch.zeros(num_nodes, device=I_t.device, dtype=I_t.dtype)
        raise RuntimeError(f"Unknown message_mode {mode}")

    def _node_beta(self, beta_input: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.beta_head(beta_input)).squeeze(-1) + 1e-4

    def _global_beta_scalar(self, step_idx: int, device: torch.device) -> torch.Tensor:
        if self.beta_mode == "global_learnable":
            return F.softplus(self.beta_param) + 1e-4
        if self.beta_mode == "global_fixed":
            return self.beta_constant.to(device)
        if self.beta_mode == "per_year":
            if step_idx >= self.beta_schedule.numel():
                raise IndexError(
                    f"Step {step_idx} exceeds beta_schedule length {self.beta_schedule.numel()}."
                )
            return self.beta_schedule[step_idx].to(device)
        raise RuntimeError(f"Unsupported beta_mode {self.beta_mode}")

    def forward(
        self,
        coords: torch.Tensor,
        edge_index: torch.LongTensor,
        steps: int,
        event_targets: Optional[torch.Tensor] = None,
        initial_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[Optional[torch.Tensor], NodeSIRSSummary]:
        """
        Simulate SIRS dynamics and optionally compute BCE loss against observed events.

        Parameters
        ----------
        coords:
            Node coordinate features (N, 2).
        edge_index:
            Edge list (2, E) with src/dst indices.
        steps:
            Number of temporal steps to unroll.
        event_targets:
            Optional tensor (steps, N) of binary indicators (0/1) for observed infections.
        initial_state:
            Optional tuple (S0, I0, R0); if omitted, defaults to (1, 0, 0).
        """

        device = coords.device
        N = coords.size(0)

        feats = _normalize_feats(coords)
        node_emb = self.encoder(feats)

        if initial_state is None:
            S_t = torch.ones(N, device=device)
            I_t = torch.zeros(N, device=device)
            R_t = torch.zeros(N, device=device)
        else:
            S_t, I_t, R_t = initial_state

        S_all = []
        I_all = []
        R_all = []
        new_inf_all = []
        infection_prob_all = []
        event_prob_all = []

        loss = None
        if event_targets is not None:
            loss = torch.zeros((), device=device)

        for t in range(steps):
            agg_val = self._infection_pressure(edge_index, I_t, N).unsqueeze(-1)
            beta_input = torch.cat([node_emb, agg_val], dim=-1)
            if self.beta_mode == "node":
                beta = self._node_beta(beta_input)
                infection_prob = 1.0 - torch.exp(-beta)
            else:
                exposure = agg_val.squeeze(-1).clamp_min(0.0)
                beta_scalar = self._global_beta_scalar(step_idx=t, device=device)
                infection_force = beta_scalar * exposure
                infection_prob = 1.0 - torch.exp(-infection_force)

            if self.config.use_event_head:
                event_logit = self.event_head(beta_input).squeeze(-1)
                event_prob = torch.sigmoid(event_logit)
            else:
                event_prob = infection_prob

            new_infections = S_t * infection_prob
            recover = self.gamma * I_t
            return_s = self.omega * R_t if self.config.allow_return else torch.zeros_like(R_t)

            S_next = torch.clamp(S_t - new_infections + return_s, 0.0, 1.0)
            I_next = torch.clamp(I_t + new_infections - recover, 0.0, 1.0)
            R_next = torch.clamp(R_t + recover - return_s, 0.0, 1.0)

            S_all.append(S_next)
            I_all.append(I_next)
            R_all.append(R_next)
            new_inf_all.append(new_infections)
            infection_prob_all.append(infection_prob)
            event_prob_all.append(event_prob)

            if event_targets is not None:
                target_t = event_targets[t]
                pos = torch.count_nonzero(target_t > 0.5).float()
                neg = torch.count_nonzero(target_t <= 0.5).float()
                if pos > 0 and neg > 0:
                    pos_weight = (neg / pos).clamp(max=1e6)
                    bce = F.binary_cross_entropy(event_prob, target_t, reduction="none")
                    ones = torch.ones_like(target_t)
                    sample_weight = torch.where(target_t > 0.5, ones * pos_weight, ones)
                    loss = loss + (bce * sample_weight).mean()
                else:
                    loss = loss + F.binary_cross_entropy(event_prob, target_t, reduction="mean")

            S_t, I_t, R_t = S_next, I_next, R_next

        summary = NodeSIRSSummary(
            S=torch.stack(S_all, dim=0),
            I=torch.stack(I_all, dim=0),
            R=torch.stack(R_all, dim=0),
            infection_prob=torch.stack(infection_prob_all, dim=0),
            event_prob=torch.stack(event_prob_all, dim=0),
            new_infections=torch.stack(new_inf_all, dim=0),
        )
        return loss, summary


def simulate_paths(
    model: NodeSIRSModel,
    coords: torch.Tensor,
    edge_index: torch.LongTensor,
    steps: int,
) -> NodeSIRSSummary:
    model.eval()
    with torch.no_grad():
        _, summary = model(coords, edge_index, steps, event_targets=None)
    return summary
