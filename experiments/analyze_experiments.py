import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate experiment outputs (loss, prediction metrics, transmission stats, config)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Root directory that contains individual experiment folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/analysis-无初始"),
        help="Directory where summary tables and plots will be written.",
    )
    parser.add_argument(
        "--final_window",
        type=int,
        default=20,
        help="Window size (in epochs) used to average the tail of the loss curve.",
    )
    parser.add_argument(
        "--convergence_tol",
        type=float,
        default=0.02,
        help="Relative tolerance (w.r.t. final loss) used to detect convergence epoch.",
    )
    parser.add_argument(
        "--top_edge_frac",
        type=float,
        default=0.10,
        help="Fraction of strongest transmission edges used when computing concentration ratio.",
    )
    parser.add_argument(
        "--legacy_dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "node_sirs_out",
        help="Additional directory (outside --root) that should be merged into the analysis-无初始 if present.",
    )
    return parser.parse_args()


def discover_run_dirs(root_paths: Iterable[Path]) -> List[Tuple[Path, Path]]:
    run_dirs: List[Tuple[Path, Path]] = []
    seen: set[Path] = set()
    for root in root_paths:
        if not root.exists():
            continue
        for loss_file in root.rglob("loss_history.json"):
            run_dir = loss_file.parent
            if run_dir in seen:
                continue
            required = [
                run_dir / "model_metadata.json",
                run_dir / "node_infection_probabilities.csv",
                run_dir / "top_transmission_edges.csv",
            ]
            if all(p.exists() for p in required):
                run_dirs.append((run_dir, root))
                seen.add(run_dir)
    run_dirs.sort(key=lambda pair: str(pair[0]))
    return run_dirs


def analyze_loss(
    loss_path: Path,
    final_window: int,
    tol: float,
) -> Dict[str, float]:
    with loss_path.open("r", encoding="utf-8") as fh:
        loss_values = json.load(fh)
    if not loss_values:
        return {
            "final_loss": np.nan,
            "final_loss_std": np.nan,
            "convergence_epoch": np.nan,
            "loss_smoothness": np.nan,
            "loss_slope": np.nan,
        }
    losses = np.array(loss_values, dtype=np.float64)
    window = min(len(losses), final_window)
    tail = losses[-window:]
    final_loss = float(np.mean(tail))
    final_std = float(np.std(tail))
    target = final_loss * (1.0 + tol)
    convergence_epoch = len(losses)
    for idx, value in enumerate(losses, start=1):
        if value <= target:
            convergence_epoch = idx
            break
    diffs = np.diff(losses)
    loss_smoothness = float(np.std(diffs)) if diffs.size else 0.0
    loss_slope = float((losses[-1] - losses[0]) / max(len(losses) - 1, 1))
    return {
        "final_loss": final_loss,
        "final_loss_std": final_std,
        "convergence_epoch": float(convergence_epoch),
        "loss_smoothness": loss_smoothness,
        "loss_slope": loss_slope,
    }


def _binary_metrics(probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(probs) & np.isfinite(labels)
    probs = probs[mask]
    labels = labels[mask]
    if probs.size == 0:
        return {"bce": np.nan, "accuracy": np.nan, "roc_auc": np.nan}
    probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
    labels = labels.astype(np.float64)
    bce = float(-(labels * np.log(probs) + (1 - labels) * np.log(1 - probs)).mean())
    predictions = (probs >= 0.5).astype(np.float64)
    accuracy = float((predictions == labels).mean())
    unique = np.unique(labels)
    if unique.size < 2:
        roc_auc = math.nan
    else:
        order = np.argsort(probs)
        ranks = order.argsort().astype(np.float64)
        pos = labels == 1
        neg = ~pos
        n_pos = pos.sum()
        n_neg = neg.sum()
        if n_pos == 0 or n_neg == 0:
            roc_auc = math.nan
        else:
            pos_rank_sum = ranks[pos].sum() + (n_pos * (n_pos + 1) / 2.0)
            roc_auc = float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    return {"bce": bce, "accuracy": accuracy, "roc_auc": roc_auc}


def analyze_predictions(csv_path: Path, experiment_name: str) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    prob_cols = sorted([col for col in df.columns if col.startswith("prob_")])
    obs_cols = [f"observed_{col.split('prob_')[-1]}" for col in prob_cols]

    probs = df[prob_cols].to_numpy().reshape(-1)
    labels = df[obs_cols].to_numpy().reshape(-1)
    overall = _binary_metrics(probs, labels)

    per_year_rows = []
    for p_col, o_col in zip(prob_cols, obs_cols):
        year = p_col.split("prob_")[-1]
        metrics = _binary_metrics(df[p_col].to_numpy(), df[o_col].to_numpy())
        per_year_rows.append(
            dict(
                experiment=experiment_name,
                year=year,
                bce=metrics["bce"],
                accuracy=metrics["accuracy"],
                roc_auc=metrics["roc_auc"],
            )
        )
    per_year_df = pd.DataFrame(per_year_rows)

    per_node_rows = []
    obs_values = df[obs_cols].to_numpy()
    prob_values = df[prob_cols].to_numpy()
    for node_idx, (prob_row, obs_row) in enumerate(zip(prob_values, obs_values)):
        metrics = _binary_metrics(prob_row, obs_row)
        per_node_rows.append(
            dict(
                experiment=experiment_name,
                node_idx=int(df.loc[node_idx, "node_idx"]),
                bce=metrics["bce"],
                accuracy=metrics["accuracy"],
                roc_auc=metrics["roc_auc"],
            )
        )
    per_node_df = pd.DataFrame(per_node_rows)

    return overall, per_year_df, per_node_df


def gini_coefficient(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return math.nan
    values = np.sort(np.clip(values, a_min=0.0, a_max=None))
    if np.allclose(values.sum(), 0.0):
        return 0.0
    cum_weights = np.cumsum(values)
    rel_cum = cum_weights / cum_weights[-1]
    n = values.size
    gini = 1.0 - 2.0 * np.sum((n - np.arange(n)) * values) / (n * values.sum())
    return float(gini)


def analyze_edges(csv_path: Path, frac: float) -> Dict[str, float]:
    df = pd.read_csv(csv_path)
    weights = df["transmission_flow"].to_numpy(dtype=np.float64)
    avg_weight = float(np.mean(weights)) if weights.size else math.nan
    frac = np.clip(frac, 0.0, 1.0)
    if weights.size:
        cutoff = max(int(math.ceil(weights.size * frac)), 1)
        top_share = float(np.sum(np.sort(weights)[-cutoff:]) / np.sum(weights))
    else:
        top_share = math.nan
    gini = gini_coefficient(weights)
    return {
        "avg_transmission_flow": avg_weight,
        "top_fraction": top_share,
        "transmission_gini": gini,
    }


def load_metadata(meta_path: Path) -> Dict[str, float]:
    with meta_path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)
    keep = {
        "gamma": meta.get("gamma"),
        "omega": meta.get("omega"),
        "radius": meta.get("radius"),
        "threshold": meta.get("threshold"),
        "epochs": meta.get("epochs"),
        "message_mode": meta.get("message_mode"),
        "beta_mode": meta.get("beta_mode"),
    }
    return keep


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def try_write_excel(summary: pd.DataFrame, yearly: pd.DataFrame, node: pd.DataFrame, path: Path) -> None:
    try:
        with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
            summary.to_excel(writer, sheet_name="summary", index=False)
            yearly.to_excel(writer, sheet_name="per_year", index=False)
            node.to_excel(writer, sheet_name="per_node", index=False)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] Failed to write Excel report ({exc}); CSV outputs are still available.")


def plot_bar(
    df: pd.DataFrame,
    column: str,
    ylabel: str,
    path: Path,
) -> None:
    plt.figure(figsize=(10, 6))
    df_sorted = df.sort_values(column)
    plt.barh(df_sorted["experiment"], df_sorted[column], color="#4c72b0")
    plt.xlabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_line(df: pd.DataFrame, column: str, ylabel: str, path: Path) -> None:
    plt.figure(figsize=(10, 5))
    df_sorted = df.sort_values(column)
    plt.plot(df_sorted["experiment"], df_sorted[column], marker="o")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    root_paths = [args.root.resolve()]
    if args.legacy_dir is not None:
        root_paths.append(args.legacy_dir.resolve())
    run_dirs = discover_run_dirs(root_paths)
    if not run_dirs:
        raise RuntimeError(
            f"No experiment outputs found under {', '.join(str(p) for p in root_paths if p is not None)}"
        )

    summary_rows = []
    per_year_frames = []
    per_node_frames = []
    project_root = Path(__file__).resolve().parents[1]
    for run_dir, base_root in run_dirs:
        try:
            name = str(run_dir.relative_to(project_root))
        except ValueError:
            try:
                name = str(run_dir.relative_to(base_root))
            except ValueError:
                name = run_dir.name
        loss_metrics = analyze_loss(run_dir / "loss_history.json", args.final_window, args.convergence_tol)
        pred_metrics, per_year_df, per_node_df = analyze_predictions(
            run_dir / "node_infection_probabilities.csv", name
        )
        edge_metrics = analyze_edges(run_dir / "top_transmission_edges.csv", args.top_edge_frac)
        meta = load_metadata(run_dir / "model_metadata.json")

        summary_row = {
            "experiment": name,
            **loss_metrics,
            **{f"pred_{k}": v for k, v in pred_metrics.items()},
            **edge_metrics,
            **meta,
        }
        summary_rows.append(summary_row)
        per_year_frames.append(per_year_df)
        per_node_frames.append(per_node_df)

    summary_df = pd.DataFrame(summary_rows)
    per_year_df = pd.concat(per_year_frames, ignore_index=True)
    per_node_df = pd.concat(per_node_frames, ignore_index=True)

    args.output.mkdir(parents=True, exist_ok=True)
    save_dataframe(summary_df, args.output / "experiment_summary.csv")
    save_dataframe(per_year_df, args.output / "per_year_metrics.csv")
    save_dataframe(per_node_df, args.output / "per_node_metrics.csv")
    try_write_excel(summary_df, per_year_df, per_node_df, args.output / "experiment_summary.xlsx")

    plot_bar(summary_df, "final_loss", "Final-loss (lower better)", args.output / "final_loss_ranking.png")
    plot_bar(summary_df, "pred_bce", "Overall BCE (lower better)", args.output / "bce_ranking.png")
    plot_bar(summary_df, "pred_roc_auc", "ROC-AUC (higher better)", args.output / "roc_auc_ranking.png")
    plot_line(summary_df, "transmission_gini", "Transmission Gini", args.output / "transmission_gini.png")

    print(f"[done] Aggregated {len(summary_df)} experiments; results saved to {args.output}")


if __name__ == "__main__":
    main()
