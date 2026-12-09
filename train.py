from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from thr_mpd import load_config, run_experiment


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate THR-MPD.")
    parser.add_argument(
        "--config",
        type=Path,
        help="Optional TOML settings; built-in defaults are used otherwise",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "metadata_augmented.xlsx",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs" / "train",
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seeds:
        config = replace(config, seeds=tuple(args.seeds))
    if args.allow_cpu:
        config = replace(
            config,
            training=replace(config.training, require_cuda=False),
        )
    run_experiment(args.data, args.output, config)


if __name__ == "__main__":
    main()
