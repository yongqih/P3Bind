import ast
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from p3bind.benchmark_run import (FeatureDataset, TrainingConfig, build_model, make_loaders,
                                 metrics_for, run_suite, select_parts)
from p3bind.benchmarks import BENCHMARK_MJ_MATRIX, BenchmarkDataset, InteractionMapModel
from p3bind.core import REPO_ROOT
from p3bind.plm import BENCHMARK_PDZ_LENGTH, PLM_SPECS, canonical, sha256, validate_cache


def small_frame():
    return pd.DataFrame(dict(pair_id=range(6), pdz_sequence=["ACDE"*24]*6,
                            pbm6=["AAAAAA", "CCCCCC", "DDDDDD", "EEEEEE", "FFFFFF", "GGGGGG"],
                            pKd_label=[3.1, 4., 4.2, 4.5, 5., 5.5], is_censored_label=[1, 0, 0, 0, 0, 0]))


def fake_cache(name="esm2_35m"):
    seqs = sorted(set([canonical(small_frame().pdz_sequence[0])] + small_frame().pbm6.tolist()))
    spec = PLM_SPECS[name]
    return dict(name=name, **{k: v for k, v in spec.items() if k != "files"},
                sequences=seqs, features=torch.randn(len(seqs), spec["dimension"]), frozen=True,
                precision="float32", pooling="residue_mean", max_pdz_length=94,
                pretrained_file_sha256={f: "a"*64 for f in spec["files"]}, encoder_parameters=1)


def test_original_split_files_are_pinned():
    expected = {"random": "e966c4b9a4afbe4567caeae5f8ef350a559e914bd8f291e9c0f1f607e5beaabb",
                "pbm_heldout": "6ad41c643c6177449a8d02273e2e74d50d50c7681246fae8766f239142bb42b7",
                "pdz_heldout": "44fff991d2f8dc179696cba17e16c68d310531ca94997453dbd84ae04502b23d"}
    for setting, fingerprint in expected.items():
        assert sha256(REPO_ROOT / f"data/splits/{setting}_split.csv") == fingerprint


def test_benchmark_length_is_separate_from_design_length():
    from p3bind.model import MAX_PDZ_LEN
    assert MAX_PDZ_LEN == 100 and BENCHMARK_PDZ_LENGTH == 94
    assert BenchmarkDataset(small_frame()).pdz.shape == (6, 94)
    assert len(canonical("A"*100)) == 94
    assert canonical("ACDEFGHI", pbm=True) == "DEFGHI"


@pytest.mark.parametrize("name", list(PLM_SPECS))
def test_plm_cache_freeze_alignment_and_head(name):
    cache = validate_cache(fake_cache(name), name)
    dataset = FeatureDataset(small_frame(), cache)
    model = build_model(name)
    assert not dataset.pdz.requires_grad
    out = model(dataset.pdz, dataset.pbm)
    assert out.shape == (6,) and torch.isfinite(out).all()
    out.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert not any(isinstance(m, torch.nn.MultiheadAttention) for m in model.modules())
    cache["max_pdz_length"] = 100
    with pytest.raises(ValueError):
        validate_cache(cache)


def test_batch_order_independent_of_model_random_draws():
    parts = {"train": small_frame()}
    config = TrainingConfig(batch_size=2)
    a = make_loaders(parts, config, torch.device("cpu"))
    torch.randn(1000)
    b = make_loaders(parts, config, torch.device("cpu"), fake_cache())
    assert torch.equal(torch.cat([x[3] for x in a["train"]]), torch.cat([x[3] for x in b["train"]]))


def test_original_mj_values_and_forward_match_colab():
    source = REPO_ROOT / "scripts/notebook_exports/01_affinity_prediction_benchmark.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    values = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "MJ_VALUES" for t in n.targets))
    aa_index = {a: i+1 for i, a in enumerate("ACDEFGHIKLMNPQRSTVWY")}
    original = torch.zeros(21, 21)
    raw = torch.tensor(list(values.values()))
    for (a, b), value in values.items():
        original[aa_index[a], aa_index[b]] = original[aa_index[b], aa_index[a]] = (value-raw.mean())/raw.std()
    perm = list(range(1, 21)) + [0]
    torch.testing.assert_close(BENCHMARK_MJ_MATRIX, original[perm][:, perm], atol=1e-7, rtol=1e-7)
    definition = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "InteractionMapMJModel")
    ns = dict(nn=torch.nn, torch=torch, np=np, PAD_IDX=0, MJ_MATRIX=original)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), "exec"), ns)
    colab, local = ns["InteractionMapMJModel"]().eval(), InteractionMapModel(use_mj=True).eval()
    to_colab = [20] + list(range(20))
    state = {}
    for key, value in local.state_dict().items():
        if key == "embedding.weight":
            value = value[to_colab]
        elif key == "mj_matrix":
            value = value[to_colab][:, to_colab]
        state[key.replace("pdz_cnn.", "pdz_seq_cnn.")] = value
    colab.load_state_dict(state, strict=True)
    ds = BenchmarkDataset(small_frame())
    with torch.no_grad():
        torch.testing.assert_close(local(ds.pdz, ds.pbm),
                                   colab(torch.where(ds.pdz.eq(20), 0, ds.pdz+1), ds.pbm+1))


def test_common_hyperparameters_and_undefined_rank():
    cfg = asdict(TrainingConfig())
    assert (cfg["epochs"], cfg["patience"], cfg["batch_size"]) == (200, 20, 512)
    assert cfg["learning_rate"] == .001 and cfg["gradient_clip"] == 5
    pred = small_frame().rename(columns={"pKd_label": "y_true"}).assign(y_pred=4.)
    assert metrics_for(pred)["ranking_macro_spearman"] == 0.
    pred["is_censored_label"] = 1
    assert metrics_for(pred)["rmse_uncensored"] is None


def test_split_rejects_missing_and_duplicate_assignments(tmp_path):
    frame = small_frame()
    split = frame[["pair_id"]].assign(split=["train"]*2 + ["val"]*2 + ["test"]*2, setting="random", fold=0)
    path = tmp_path / "split.csv"
    split.to_csv(path, index=False)
    assert len(select_parts(frame, path, "random", 0)["test"]) == 2
    pd.concat([split, split.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError):
        select_parts(frame, path, "random", 0)


def test_refuse_to_overwrite_suite(tmp_path):
    with pytest.raises(FileExistsError):
        run_suite("unused", "unused", tmp_path, "unused")
