import argparse
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.sirs_variant import run_sirs_variant
from src.node_sirs import NodeSIRSConfig


def _parse_schedule(raw: Optional[str]) -> Optional[List[float]]:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return None
    return [float(p) for p in parts]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classical SIRS baseline with fixed beta/gamma/omega.")
    parser.add_argument("--csv_path", type=str, default="RichmondFullData.CSV")
    parser.add_argument("--out_dir", type=str, default="experiments/comparison_fixed_params/out")
    parser.add_argument("--radius", type=float, default=120.0)
    parser.add_argument("--min_total_count", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=32, help="Encoder width (kept small for fair baseline).")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.3, help="Global infection scaling.")
    parser.add_argument(
        "--beta_schedule",
        type=str,
        default=None,
        help="Optional comma-separated beta schedule per year (overrides --beta).",
    )
    parser.add_argument("--gamma", type=float, default=0.2)
    parser.add_argument("--omega", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    schedule = _parse_schedule(args.beta_schedule)
    beta_mode = "per_year" if schedule is not None else "global_fixed"
    config = NodeSIRSConfig(
        hidden=args.hidden,
        beta_mode=beta_mode,
        beta_schedule=schedule,
        fixed_beta=args.beta,
        use_event_head=False,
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
