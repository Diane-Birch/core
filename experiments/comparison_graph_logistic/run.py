import argparse
import json
import sys
from pathlib import Path
from typing import List

import torch
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.node_sirs import build_radius_graph, load_richmond_node_series


def _normalize(coords: torch.Tensor) -> torch.Tensor:
    mean = coords.mean(dim=0, keepdim=True)
    std = coords.std(dim=0, keepdim=True).clamp_min(1.0)
    return (coords - mean) / std


def _aggregate(edge_index: torch.LongTensor, src_values: torch.Tensor, num_nodes: int) -> torch.Tensor:
    src, dst = edge_index
    agg = torch.zeros(num_nodes, device=src_values.device, dtype=src_values.dtype)
    agg.index_add_(0, dst, src_values[src])
    return agg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Graph logistic regression baseline.")
    parser.add_argument("--csv_path", type=str, default="RichmondFullData.CSV")
    parser.add_argument("--out_dir", type=str, default="experiments/comparison_graph_logistic/out")
    parser.add_argument("--radius", type=float, default=120.0)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--min_total_count", type=int, default=0)
    return parser.parse_args()


class GraphLogisticRegressor(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = torch.nn.Linear(dim, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(feats)).squeeze(-1)


if __name__ == "__main__":
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_richmond_node_series(args.csv_path, min_total_count=args.min_total_count)
    edge_index_np, _ = build_radius_graph(dataset.coords, radius=args.radius)
    edge_index = torch.tensor(edge_index_np, dtype=torch.long)

    coords = torch.tensor(dataset.coords, dtype=torch.float32)
    coords_norm = _normalize(coords)
    events = torch.tensor(dataset.events.T, dtype=torch.float32)  # [T, N]
    years = dataset.years

    T, N = events.shape
    deg = torch.zeros(N)
    deg.index_add_(0, edge_index[1], torch.ones(edge_index.shape[1]))
    deg = deg + 1e-6

    feature_list: List[torch.Tensor] = []
    target_list: List[torch.Tensor] = []
    year_indices: List[int] = []
    node_indices: List[int] = []

    for t in range(T - 1):
        prev = events[t]
        neighbor_sum = _aggregate(edge_index, prev, N)
        neighbor_mean = neighbor_sum / deg
        feat_t = torch.stack(
            [
                coords_norm[:, 0],
                coords_norm[:, 1],
                prev,
                neighbor_mean,
                neighbor_sum,
            ],
            dim=-1,
        )
        feature_list.append(feat_t)
        target_list.append(events[t + 1])
        year_indices.extend([t + 1] * N)
        node_indices.extend(list(range(N)))

    features = torch.cat(feature_list, dim=0)
    targets = torch.cat(target_list, dim=0)

    model = GraphLogisticRegressor(features.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_history = []
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        preds = model(features)
        loss = torch.nn.functional.binary_cross_entropy(preds, targets)
        loss.backward()
        opt.step()
        loss_history.append(float(loss.detach()))
        if epoch % 200 == 0 or epoch == 1:
            print(f"[epoch {epoch:04d}] logistic loss={loss.item():.4f}")

    with torch.no_grad():
        preds = model(features).detach()

    preds_matrix = preds.view(T - 1, N)
    rows = []
    for idx in range(N):
        for t in range(1, T):
            rows.append(
                dict(
                    node_idx=int(idx),
                    year=int(years[t]),
                    prob=float(preds_matrix[t - 1, idx]),
                    observed=float(events[t, idx]),
                )
            )
    pd.DataFrame(rows).to_csv(out_dir / "logistic_predictions.csv", index=False, float_format="%.6g")
    Path(out_dir / "logistic_meta.json").write_text(
        json.dumps(
            dict(
                radius=args.radius,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                loss_history=loss_history,
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    torch.save(model.state_dict(), out_dir / "graph_logistic.pt")
