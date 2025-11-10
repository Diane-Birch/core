import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.sirs_variant import run_sirs_variant
from src.node_sirs import NodeSIRSConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Global mixing SIRS baseline (no graph structure).")
    parser.add_argument("--csv_path", type=str, default="RichmondFullData.CSV")
    parser.add_argument("--out_dir", type=str, default="experiments/comparison_global_mix/out")
    parser.add_argument("--min_total_count", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = NodeSIRSConfig(
        hidden=args.hidden,
        message_mode="global_mean",
    )
    run_sirs_variant(
        csv_path=args.csv_path,
        out_dir=Path(args.out_dir),
        radius=None,
        config=config,
        min_total_count=args.min_total_count,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        threshold=args.threshold,
    )
