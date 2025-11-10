#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train a node-level SIRS diffusion model for Richmond Park trees.

This script consumes RichmondFullData.csv, builds a spatial radius graph, and
fits a neural SIRS model that estimates the infection probability for each tree
across the yearly timeline (2013-2020).  The outputs include per-node infection
probabilities, inferred first infection times, and ranked edge flows describing
the most likely transmission paths.
"""

import argparse
from pathlib import Path

from src.node_sirs import load_richmond_node_series, train_node_sirs
from src.node_sirs.reporting import export_training_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Node-level SIRS diffusion for Richmond Park.")
    parser.add_argument("--csv_path", type=str, default="RichmondFullData.CSV")
    parser.add_argument("--out_dir", type=str, default="node_sirs_out")
    parser.add_argument("--radius", type=float, default=120.0, help="Neighbourhood radius (same units as coordinates).")
    parser.add_argument("--min_total_count", type=int, default=0, help="Prune nodes with <= this total nests_removed.")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for first infection year.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out_dir = Path(args.out_dir)

    dataset = load_richmond_node_series(
        args.csv_path,
        min_total_count=args.min_total_count,
    )

    training_out = train_node_sirs(
        dataset,
        radius=args.radius,
        hidden=args.hidden,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    export_training_artifacts(out_dir, training_out, threshold=args.threshold, radius=args.radius, epochs=args.epochs)
    print(f"[Done] Outputs written to {out_dir.resolve()}")
