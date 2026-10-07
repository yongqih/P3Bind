"""Predict a new pair from a PLM benchmark checkpoint; no dataset/cache labels required."""
import argparse
from pathlib import Path

import torch

from p3bind.core import REPO_ROOT, validate_pdz_sequence, validate_pbm6
from p3bind.plm import FrozenProteinEncoder, PLM_SPECS, ProteinLMRegressor, canonical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(PLM_SPECS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pdz", required=True)
    parser.add_argument("--pbm", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-root", type=Path, default=REPO_ROOT / ".cache/plm_models")
    args = parser.parse_args()
    sequences = [canonical(validate_pdz_sequence(args.pdz)), canonical(validate_pbm6(args.pbm), pbm=True)]
    encoder = FrozenProteinEncoder(args.model, args.model_root, args.device)
    features = encoder.encode(sequences)
    model = ProteinLMRegressor(PLM_SPECS[args.model]["dimension"]).to(args.device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device, weights_only=True), strict=True)
    with torch.inference_mode():
        value = model(features[:1].to(args.device), features[1:].to(args.device)).item()
    print(f"predicted_pKd={value:.6f}")


if __name__ == "__main__":
    main()
