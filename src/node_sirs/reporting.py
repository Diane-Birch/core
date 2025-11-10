"""
Helpers for exporting node-level SIRS training artefacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from .training import TrainingOutput


def _first_above(series: np.ndarray, years: np.ndarray, threshold: float) -> Optional[int]:
    mask = series >= threshold
    if not np.any(mask):
        return None
    first_idx = np.argmax(mask)
    return int(years[first_idx])


def export_training_artifacts(
    out_dir: Path,
    training_out: TrainingOutput,
    *,
    threshold: float,
    radius: Optional[float],
    epochs: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = training_out.summary
    event_prob = summary.event_prob.detach().cpu().numpy()
    infection_prob = summary.infection_prob.detach().cpu().numpy()
    years = training_out.years
    coords = training_out.coords.detach().cpu().numpy()
    events = training_out.events.detach().cpu().numpy()

    node_records = []
    for idx, (x, y) in enumerate(coords):
        probs = {f"prob_{year}": float(event_prob[t, idx]) for t, year in enumerate(years)}
        inf_probs = {f"infection_{year}": float(infection_prob[t, idx]) for t, year in enumerate(years)}
        obs_flags = {f"observed_{year}": float(events[t, idx]) for t, year in enumerate(years)}
        node_records.append(
            dict(
                node_idx=int(idx),
                easting=float(x),
                northing=float(y),
                first_prob_year=_first_above(event_prob[:, idx], years, threshold),
                first_obs_year=_first_above(events[:, idx], years, 0.5),
                total_observed=float(events[:, idx].sum()),
                **probs,
                **inf_probs,
                **obs_flags,
            )
        )
    pd.DataFrame(node_records).to_csv(out_dir / "node_infection_probabilities.csv", index=False, float_format="%.6g")

    Path(out_dir / "loss_history.json").write_text(
        json.dumps(training_out.loss_history.tolist(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    meta = dict(
        gamma=float(training_out.model.gamma.detach().cpu()),
        omega=float(training_out.model.omega.detach().cpu()),
        radius=None if radius is None else float(radius),
        threshold=float(threshold),
        epochs=int(epochs),
        message_mode=getattr(training_out.model, "config", None).message_mode if hasattr(training_out.model, "config") else "graph",
        beta_mode=getattr(training_out.model, "config", None).beta_mode if hasattr(training_out.model, "config") else "node",
    )
    Path(out_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    edge_index = training_out.edge_index.detach().cpu().numpy()
    edge_rows = []
    I = summary.I.detach().cpu().numpy()
    for src, dst in zip(edge_index[0], edge_index[1]):
        flow = float(np.sum(I[:, src] * infection_prob[:, dst]))
        src_prob_year = _first_above(event_prob[:, src], years, threshold)
        dst_prob_year = _first_above(event_prob[:, dst], years, threshold)
        edge_rows.append(
            dict(
                src=int(src),
                dst=int(dst),
                src_first_prob_year=src_prob_year,
                dst_first_prob_year=dst_prob_year,
                transmission_flow=flow,
            )
        )
    if edge_rows:
        df_edges = pd.DataFrame(edge_rows)
        df_edges.sort_values("transmission_flow", ascending=False).head(500).to_csv(
            out_dir / "top_transmission_edges.csv", index=False, float_format="%.6g"
        )

    torch.save(
        dict(
            model_state=training_out.model.state_dict(),
            coords=coords,
            edge_index=edge_index,
            years=years,
        ),
        out_dir / "node_sirs_model.pt",
    )

