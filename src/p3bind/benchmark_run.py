"""Matched five-model benchmark training and evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import platform
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .benchmarks import BenchmarkDataset, NEURAL_MODELS, regression_metrics
from .plm import BENCHMARK_PDZ_LENGTH, PLM_SPECS, ProteinLMRegressor, canonical, sha256, validate_cache
from .ranking import within_pdz_ranking
from .validation import load_pair_dataset, validate_pair_dataset, validate_split_file

MODELS = tuple(NEURAL_MODELS) + tuple(PLM_SPECS)
SETTINGS = ("random", "pbm_heldout", "pdz_heldout")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 200
    patience: int = 20
    batch_size: int = 512
    learning_rate: float = .001
    weight_decay: float = .0001
    gradient_clip: float = 5.
    seed: int = 42
    dropout: float = .25
    precision: str = "float32"

    def validate(self):
        if min(self.epochs, self.patience, self.batch_size) < 1:
            raise ValueError("Positive training budget, patience and batch required")
        if self.precision != "float32" or self.dropout != .25:
            raise ValueError("The matched suite fixes float32 and dropout 0.25")
        if not all(np.isfinite(v) for v in [self.learning_rate, self.weight_decay, self.gradient_clip]):
            raise ValueError("Finite optimizer settings required")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.gradient_clip <= 0:
            raise ValueError("Invalid optimizer settings")


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None  # Undefined correlations are not zero.
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(_json_value(value), indent=2, allow_nan=False), encoding="utf-8")


def check_hashes(hashes):
    for path, expected in hashes.items():
        if sha256(path) != expected:
            raise ValueError(f"Frozen input/source changed: {path}")


def select_parts(data, split_path, setting, fold):
    assignment = pd.read_csv(split_path)
    if set(assignment.setting) != {setting} or fold not in set(assignment.fold):
        raise ValueError("Wrong setting or absent fold")
    selected = assignment.loc[assignment.fold.eq(fold), ["pair_id", "split"]]
    if selected.pair_id.duplicated().any() or set(selected.pair_id) != set(data.pair_id):
        raise ValueError("Split must assign each dataset row exactly once")
    frame = data.merge(selected, on="pair_id", validate="one_to_one").sort_values("pair_id")
    parts = {part: frame.loc[frame.split.eq(part)].copy() for part in ["train", "val", "test"]}
    if any(p.empty for p in parts.values()) or set(frame.split) != set(parts):
        raise ValueError("Three nonempty data partitions required")
    return parts


class FeatureDataset(Dataset):
    def __init__(self, frame, cache):
        index = {s: i for i, s in enumerate(cache["sequences"])}
        self.pdz = cache["features"][[index[canonical(s)] for s in frame.pdz_sequence]]
        self.pbm = cache["features"][[index[canonical(s, pbm=True)] for s in frame.pbm6]]
        self.target = torch.tensor(frame.pKd_label.to_numpy(np.float32))
        self.pair_id = torch.tensor(frame.pair_id.to_numpy(np.int64))

    def __len__(self):
        return len(self.target)

    def __getitem__(self, i):
        return self.pdz[i], self.pbm[i], self.target[i], self.pair_id[i]


def build_model(name):
    return ProteinLMRegressor(PLM_SPECS[name]["dimension"]) if name in PLM_SPECS else NEURAL_MODELS[name]()


def make_loaders(parts, config, device, cache=None, *, shuffle=True, fold=0):
    generator = torch.Generator().manual_seed(config.seed + fold)
    return {part: DataLoader(FeatureDataset(frame, cache) if cache is not None else BenchmarkDataset(frame),
                            batch_size=config.batch_size, shuffle=shuffle and part == "train",
                            generator=generator if part == "train" else torch.Generator().manual_seed(0),
                            num_workers=0, pin_memory=device.type == "cuda")
            for part, frame in parts.items()}


@torch.inference_mode()
def predict(model, loader, frame, device):
    model.eval()
    rows = []
    for pdz, pbm, _, pair_ids in loader:
        pred = model(pdz.to(device), pbm.to(device)).cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite prediction")
        rows.append(pd.DataFrame({"pair_id": pair_ids.numpy(), "y_pred": pred}))
    meta = frame[["pair_id", "pdz_sequence", "pbm6", "pKd_label", "is_censored_label"]]
    return pd.concat(rows, ignore_index=True).merge(meta, on="pair_id", validate="one_to_one").rename(
        columns={"pKd_label": "y_true"}).sort_values("pair_id").reset_index(drop=True)


def metrics_for(predictions):
    result = regression_metrics(predictions.y_true, predictions.y_pred)
    exact = predictions.loc[predictions.is_censored_label.eq(0)]
    result["rmse_uncensored"] = regression_metrics(exact.y_true, exact.y_pred)["rmse"] if len(exact) else None
    ranking, _ = within_pdz_ranking(predictions)
    result.update(ranking)
    return _json_value(result)


def train_one(parts, name, setting, fold, output, config, device, cache=None):
    config.validate()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    random.seed(config.seed + fold)
    np.random.seed(config.seed + fold)
    torch.manual_seed(config.seed + fold)
    torch.cuda.manual_seed_all(config.seed + fold)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False  # Same explicit precision; no implicit TF32 differences.
    model = build_model(name).to(device)
    loaders = make_loaders(parts, config, device, cache, fold=fold)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best, best_epoch, stale, history = float("inf"), -1, 0, []
    for epoch in range(1, config.epochs + 1):
        model.train()
        squared_error, count = 0., 0
        for pdz, pbm, target, _ in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(pdz.to(device), pbm.to(device)), target.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            squared_error += loss.item() * len(target)
            count += len(target)
        val = predict(model, loaders["val"], parts["val"], device)
        val_rmse = regression_metrics(val.y_true, val.y_pred)["rmse"]
        history.append(dict(epoch=epoch, train_mse=squared_error/count, val_rmse=val_rmse))
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(f"{setting} fold={fold} {name} epoch={epoch} val_rmse={val_rmse:.6f}", flush=True)
        if val_rmse < best:
            best, best_epoch, stale = val_rmse, epoch, 0
            torch.save(model.state_dict(), output / "best.pt")
        else:
            stale += 1
        if stale >= config.patience:
            break
    model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True), strict=True)
    eval_loaders = make_loaders(parts, config, device, cache, shuffle=False, fold=fold)
    metrics = dict(model=name, setting=setting, fold=fold, seed=config.seed, effective_seed=config.seed+fold,
                   best_epoch=best_epoch, epochs_ran=epoch, training=asdict(config),
                   trainable_parameters=sum(p.numel() for p in model.parameters()),
                   frozen_parameters=cache["encoder_parameters"] if cache is not None else 0,
                   rows={part: len(frame) for part, frame in parts.items()})
    for part in parts:
        pred = predict(model, eval_loaders[part], parts[part], device)
        pred.to_csv(output / f"{part}_predictions.csv", index=False)
        metrics[part] = metrics_for(pred)
    write_json(output / "metrics.json", metrics)
    # Independent re-instantiation verifies serialization and full-test replay.
    restored = build_model(name).to(device)
    restored.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True), strict=True)
    replay = predict(restored, eval_loaders["test"], parts["test"], device)
    saved = pd.read_csv(output / "test_predictions.csv")
    error = float(np.max(np.abs(saved.y_pred.to_numpy() - replay.y_pred.to_numpy())))
    if error > 1e-6:
        raise ValueError(f"Checkpoint replay differs: {error}")
    return metrics


def run_suite(dataset, split_dir, output, cache_dir, *, settings=SETTINGS, folds=tuple(range(5)),
              models=MODELS, config=TrainingConfig(), device="cpu"):
    config.validate()
    if not settings or not folds or not models or not set(settings) <= set(SETTINGS) or not set(models) <= set(MODELS):
        raise ValueError("Invalid or empty benchmark selection")
    if any(len(values) != len(set(values)) for values in [settings, folds, models]):
        raise ValueError("Duplicate run selection")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Fresh output directory required: {output}")
    data = load_pair_dataset(dataset)
    validate_pair_dataset(dataset)
    if not {"pKd_label", "is_censored_label"} <= set(data) or not np.isfinite(data.pKd_label).all():
        raise ValueError("Finite benchmark labels and censor flags required")
    for setting in settings:
        validate_split_file(dataset, Path(split_dir) / f"{setting}_split.csv", setting)
    caches = {}
    cache_paths = {}
    for name in models:
        if name in PLM_SPECS:
            path = Path(cache_dir) / f"{name}.pt"
            caches[name] = validate_cache(torch.load(path, weights_only=True, map_location="cpu"), name)
            cache_paths[name] = str(path.resolve())
            required = {canonical(s) for s in data.pdz_sequence} | {canonical(s, pbm=True) for s in data.pbm6}
            if not required <= set(caches[name]["sequences"]):
                raise ValueError("Feature cache does not cover dataset sequences")
    repo = Path(__file__).resolve().parents[2]
    files = [Path(dataset)] + [Path(split_dir) / f"{s}_split.csv" for s in settings]
    files += list((repo / "src/p3bind").glob("*.py")) + [repo / "src/p3bind/data/benchmark_mj_matrix.csv"]
    files += [repo / "scripts/train/run_neural_benchmarks.py"] + [Path(p) for p in cache_paths.values()]
    hashes = {str(path.resolve()): sha256(path) for path in files}
    output.mkdir(parents=True)
    manifest = dict(dataset=str(Path(dataset).resolve()), split_dir=str(Path(split_dir).resolve()),
                    models=list(models), settings=list(settings), folds=list(folds), training=asdict(config),
                    max_pdz_length=BENCHMARK_PDZ_LENGTH, pbm_length=6, cache_paths=cache_paths,
                    expected_runs=len(models)*len(settings)*len(folds), sha256=hashes,
                    source_root=str(repo), python=platform.python_version(), torch=str(torch.__version__),
                    device=str(device), tf32=False, scope="matched benchmark; not bitwise Colab training reproduction")
    write_json(output / "manifest.json", manifest)
    rows = []
    try:
        for setting in settings:
            for fold in folds:
                parts = select_parts(data, Path(split_dir) / f"{setting}_split.csv", setting, fold)
                for name in models:
                    check_hashes(hashes)
                    run = output / f"{setting}_fold{fold}_{name}"
                    write_json(output / "state.json", dict(status="running", model=name, setting=setting,
                                                          fold=fold, completed=len(rows)))
                    result = train_one(parts, name, setting, fold, run, config, torch.device(device), caches.get(name))
                    check_hashes(hashes)
                    row = {k: result[k] for k in ["model", "setting", "fold", "seed", "best_epoch", "epochs_ran"]}
                    row.update(result["test"])
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(output / "neural_metrics.csv", index=False)
        frame = pd.DataFrame(rows)
        metrics = [c for c in frame if c not in {"model", "setting", "fold", "seed", "best_epoch", "epochs_ran"}]
        frame.groupby(["setting", "model"])[metrics].agg(["mean", "std"]).to_csv(output / "summary.csv")
        write_json(output / "complete.json", dict(completed=len(rows), expected=manifest["expected_runs"]))
        write_json(output / "state.json", dict(status="training_complete", completed=len(rows)))
    except BaseException as exc:
        write_json(output / "state.json", dict(status="failed", completed=len(rows), error=repr(exc)))
        raise
    return rows
