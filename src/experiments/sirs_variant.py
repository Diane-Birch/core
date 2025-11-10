from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.node_sirs import NodeSIRSConfig, load_richmond_node_series, train_node_sirs
from src.node_sirs.reporting import export_training_artifacts


def run_sirs_variant(
    *,
    csv_path: str,
    out_dir: Path,
    radius: Optional[float],
    config: NodeSIRSConfig,
    min_total_count: int = 0,
    epochs: int = 600,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    threshold: float = 0.5,
) -> None:
    dataset = load_richmond_node_series(
        csv_path,
        min_total_count=min_total_count,
    )
    training_out = train_node_sirs(
        dataset,
        radius=radius,
        hidden=config.hidden,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        config=config,
    )
    export_training_artifacts(out_dir, training_out, threshold=threshold, radius=radius, epochs=epochs)

