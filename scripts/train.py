"""Train a benchmark fold or refit one fixed-budget full-data member."""

from pathlib import Path
import argparse, random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from p3bind.networks import build_model
from p3bind.model import encode_pdz_batch
from p3bind.plm import PLM_SPECS, FrozenProteinEncoder
from p3bind.validation import validate_split_file, validate_pair_dataset

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("cnn_concat", "interaction_map", "interaction_map_mj", *PLM_SPECS)
SETTINGS = ("random", "pbm_heldout", "pdz_heldout")


def embeddings(data, name, device, folder):
    sequences = sorted(set(data.pdz_sequence) | set(data.pbm6))
    spec = PLM_SPECS[name]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (name + ".pt")
    if not dest.exists():
        encoder = FrozenProteinEncoder(name, folder / "models", device)
        vectors = encoder.encode(sequences)
        torch.save(
            dict(sequences=sequences, features=vectors, revision=spec["revision"]), dest
        )
    cache = torch.load(dest, map_location="cpu", weights_only=True)
    features = cache["features"]
    if (
        cache["sequences"] != sequences
        or cache["revision"] != spec["revision"]
        or features.shape != (len(sequences), spec["dimension"])
        or not torch.isfinite(features).all()
    ):
        raise ValueError(f"Incompatible sequence cache at {dest}")
    return {seq: f for seq, f in zip(sequences, features)}


def loader(frame, features, seed, shuffle, device):
    if features is None:
        x = encode_pdz_batch(
            frame.pdz_sequence,
            device="cpu",
            max_len=max(110, frame.pdz_sequence.str.len().max()),
        )
        b = encode_pdz_batch(frame.pbm6, device="cpu")
    else:
        x, b = [
            torch.stack([features[s] for s in seqs])
            for seqs in (frame.pdz_sequence, frame.pbm6)
        ]
    ds = TensorDataset(x, b, torch.tensor(frame.pKd_label.to_numpy(np.float32)))
    return DataLoader(
        ds,
        batch_size=512,
        shuffle=shuffle,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed if shuffle else 0),
    )


@torch.inference_mode()
def predict(model, batches, device):
    model.eval()
    return torch.cat(
        [model(x.to(device), b.to(device)).cpu() for x, b, _ in batches]
    ).numpy()


def fit(data, output, name, device, seed, epochs, features=None):
    output.mkdir(parents=True, exist_ok=False)
    full = "split" not in data
    parts = (
        {"train": data}
        if full
        else {p: data[data.split == p] for p in ("train", "val", "test")}
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = build_model(name).to(device)
    batches = {
        p: loader(t, features, seed, p == "train", device) for p, t in parts.items()
    }
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    history = []
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, b, y in batches["train"]:
            opt.zero_grad(set_to_none=True)
            loss = (model(x.to(device), b.to(device)) - y.to(device)).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.item() * len(y)
        stats = dict(epoch=epoch, train_mse=total / len(parts["train"]))
        if not full:
            val = predict(model, batches["val"], device)
            err = float(
                np.sqrt(np.mean((val - parts["val"].pKd_label.to_numpy()) ** 2))
            )
            stats["val_rmse"] = err
            if err < best:
                best, best_epoch = err, epoch
                torch.save(model.state_dict(), output / "best.pt")
        print(stats, flush=True)
        history.append(stats)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if not full and epoch - best_epoch >= 20:
            break
    if full:
        torch.save(model.state_dict(), output / f"seed{seed}.pt")
    else:
        model.load_state_dict(
            torch.load(output / "best.pt", weights_only=True, map_location=device)
        )
        test = parts["test"][
            ["pair_id", "pdz_sequence", "pbm6", "pKd_label", "is_censored_label"]
        ].rename(columns={"pKd_label": "y_true"})
        test["y_pred"] = predict(model, batches["test"], device)
        test.to_csv(output / "test_predictions.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=MODELS, default="interaction_map_mj")
    ap.add_argument("--setting", choices=(*SETTINGS, "full"), required=True)
    ap.add_argument("--fold", type=int, choices=range(5))
    ap.add_argument("--seed", type=int, choices=range(42, 47))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path(".cache"))
    args = ap.parse_args()
    device = torch.device(args.device)
    pairs = ROOT / "data/pairs.csv"
    validate_pair_dataset(pairs)
    data = pd.read_csv(pairs).sort_values("pair_id")
    if args.setting == "full":
        if (
            args.model != "interaction_map_mj"
            or args.fold is not None
            or args.seed is None
        ):
            ap.error(
                "Use --setting full with --seed 42 through 46 and no fold for CNN+MJ."
            )
        seed = args.seed
        refs = pd.read_csv(ROOT / "benchmarks/fold_metrics.csv")
        epochs = int(
            refs.query(
                "setting=='pbm_heldout' and model=='interaction_map_mj'"
            ).best_epoch.median()
        )
        assert epochs == 49
    else:
        if args.fold is None or args.seed is not None:
            ap.error("Specify --fold 0 to 4. The seed is 42 + fold.")
        split = ROOT / f"data/splits/{args.setting}_split.csv"
        validate_split_file(pairs, split, args.setting)
        assignments = pd.read_csv(split)
        data = data.merge(
            assignments[assignments.fold == args.fold][["pair_id", "split"]],
            on="pair_id",
            validate="one_to_one",
        ).sort_values("pair_id")
        seed = 42 + args.fold
        epochs = 200
    features = (
        embeddings(data, args.model, device, args.cache)
        if args.model in PLM_SPECS
        else None
    )
    fit(data, args.output, args.model, device, seed, epochs, features)


if __name__ == "__main__":
    main()
