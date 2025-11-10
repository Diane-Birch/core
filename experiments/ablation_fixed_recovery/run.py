import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.sirs_variant import run_sirs_variant
from src.node_sirs import NodeSIRSConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablation: fix gamma/omega instead of learning from data.")
    parser.add_argument("--csv_path", type=str, default="RichmondFullData.CSV")
    parser.add_argument("--out_dir", type=str, default="experiments/ablation_fixed_recovery/out")
    parser.add_argument("--radius", type=float, default=120.0)
    parser.add_argument("--min_total_count", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--omega", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = NodeSIRSConfig(
        hidden=args.hidden,
        learnable_gamma=False,
        learnable_omega=False,
        fixed_gamma=args.gamma,
        fixed_omega=args.omega,
    )
    run_sirs_variant(
        csv_path=args.csv_path,
        out_dir=Path(args.out_dir),
        radius=args.radius,
        config=config,
        min_total_count=args.min_total_count,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        threshold=args.threshold,
    )
