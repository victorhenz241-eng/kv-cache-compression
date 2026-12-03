"""Command line entry point.

python train.py --config configs/config.yaml             # every stage
python train.py --config configs/quick.yaml              # 2-minute check
python train.py --config configs/config.yaml --stages test perplexity
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training import STAGES, ExperimentConfig, run


def main() -> None:
    """Parse arguments and run the experiment."""
    parser = argparse.ArgumentParser(description="Tune and test KV cache compression methods.")
    parser.add_argument("--config", type=Path, required=True, help="YAML experiment config")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        default=list(STAGES),
        help="which stages to run",
    )
    args = parser.parse_args()
    run(ExperimentConfig.from_yaml(args.config), args.stages)


if __name__ == "__main__":
    main()
