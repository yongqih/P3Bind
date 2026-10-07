"""Prepare sequence-only ESM2/ProtT5 mean embeddings for the matched benchmark."""
import argparse
from pathlib import Path

from p3bind.core import REPO_ROOT
from p3bind.plm import PLM_SPECS, canonical, prepare_cache
from p3bind.validation import load_pair_dataset, validate_pair_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data/raw/all_data_pair_aggregated.csv")
    parser.add_argument("--models", nargs="+", choices=list(PLM_SPECS), default=list(PLM_SPECS))
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / ".cache/csbj_plm_features")
    parser.add_argument("--model-root", type=Path, default=REPO_ROOT / ".cache/plm_models")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8, help="Extraction only; training batch is always separate.")
    args = parser.parse_args()
    validate_pair_dataset(args.dataset)
    frame = load_pair_dataset(args.dataset)
    sequences = sorted({canonical(s) for s in frame.pdz_sequence} |
                       {canonical(s, pbm=True) for s in frame.pbm6})
    for name in args.models:
        prepare_cache(sequences, name, args.output_dir / f"{name}.pt", args.model_root,
                      args.device, args.batch_size)


if __name__ == "__main__":
    main()
