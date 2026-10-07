"""Run the CSBJ matched CNN/MJ/ESM2/ProtT5 benchmark sequentially."""
import argparse
from pathlib import Path

from p3bind.benchmark_run import MODELS, SETTINGS, TrainingConfig, run_suite
from p3bind.core import REPO_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data/raw/all_data_pair_aggregated.csv")
    parser.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data/splits")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / ".cache/csbj_plm_features")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; never overwrites an existing suite.")
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = TrainingConfig(epochs=args.epochs, patience=args.patience,
                            batch_size=args.batch_size, seed=args.seed)
    run_suite(args.dataset, args.split_dir, args.output_dir, args.cache_dir,
              settings=args.settings, folds=args.folds, models=args.models, config=config, device=args.device)


if __name__ == "__main__":
    main()
