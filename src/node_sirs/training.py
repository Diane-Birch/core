"""
Training utilities for the node-level SIRS model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .data import RichmondNodeSeries, build_radius_graph
from .config import NodeSIRSConfig
from .model import NodeSIRSModel, NodeSIRSSummary


@dataclass
class TrainingOutput:
    model: NodeSIRSModel
    summary: NodeSIRSSummary
    edge_index: torch.LongTensor
    coords: torch.Tensor
    years: np.ndarray
    loss_history: torch.Tensor
    events: torch.Tensor


def train_node_sirs(
    dataset: RichmondNodeSeries,
    radius: Optional[float],
    *,
    hidden: int = 64,
    epochs: int = 500,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    device: Optional[str] = None,
    config: Optional[NodeSIRSConfig] = None,
) -> TrainingOutput:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if radius is None:
        edge_index_np = np.zeros((2, 0), dtype=np.int64)
    else:
        edge_index_np, _ = build_radius_graph(dataset.coords, radius=radius)
    edge_index = torch.tensor(edge_index_np, dtype=torch.long, device=device)
    coords = torch.tensor(dataset.coords, dtype=torch.float32, device=device)

    # events: (T, N)
    events = torch.tensor(dataset.events.T, dtype=torch.float32, device=device)
    steps, N = events.shape

    if config is None:
        config = NodeSIRSConfig(hidden=hidden)
    model = NodeSIRSModel(node_feat_dim=coords.size(1), hidden=hidden, config=config).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = None
    if trainable_params:
        opt = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    else:
        print("[train_node_sirs] No trainable parameters detected; skipping optimization loop.")

    loss_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if opt is not None:
            opt.zero_grad()
        loss, summary = model(coords, edge_index, steps, event_targets=events)
        if loss is None:
            raise RuntimeError("Loss should not be None during training.")
        loss_value = float(loss.detach().cpu())
        loss_history.append(loss_value)

        if opt is not None and loss.requires_grad:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        elif not loss.requires_grad:
            print("[train_node_sirs] Loss is constant w.r.t. parameters; stopping after initial pass.")
            break
        else:
            # opt is None but loss depended on params -> shouldn't happen, but guard anyway.
            # Deterministic baseline; one pass is enough.
            break

        if epoch % 50 == 0 or epoch == 1:
            print(f"[epoch {epoch:04d}] loss={loss.item():.4f} "
                  f"gamma={model.gamma.item():.3f} omega={model.omega.item():.3f}")

    model.eval()
    with torch.no_grad():
        _, summary = model(coords, edge_index, steps, event_targets=None)

    return TrainingOutput(
        model=model,
        summary=summary,
        edge_index=edge_index,
        coords=coords,
        years=dataset.years,
        loss_history=torch.tensor(loss_history),
        events=events,
    )
