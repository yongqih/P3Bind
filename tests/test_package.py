"""Public inference examples, published results and split invariants."""

from pathlib import Path
import pandas as pd
import torch
import pytest
import numpy as np
from p3bind import load_models, predict_pair, predict_pKd_batch
from p3bind.core import load_background_pdzs
from p3bind.model import encode_pdz_batch
from p3bind.networks import build_model, contact_matrix
from p3bind.validation import validate_pair_dataset, validate_split_file
from p3bind.design import optimize_pbm6

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def models():
    return load_models(device="cpu")[0]


def test_full_and_legacy():
    row = pd.read_csv(ROOT / "examples/example_pairs.csv").iloc[0]
    for name, value in [("full", 4.290665), ("legacy", 4.520098)]:
        loaded, files = load_models(name, device="cpu")
        assert len(files) == 5
        result = predict_pair(row.pdz_sequence, row.pbm6, models=loaded)
        assert result["predicted_pKd_mean"] == pytest.approx(value, abs=2e-5)


def test_domain_inputs(models):
    panel = load_background_pdzs()
    long = max(panel.pdz_sequence, key=len)
    assert encode_pdz_batch([long], device="cpu").shape == (1, 110)
    item = predict_pair(long, "YRETRV", models=models)
    batch = predict_pKd_batch(
        [long, panel.pdz_sequence.iloc[0]], ["ABCDYRETRV", "YRETRV"], models
    )
    assert batch[0][0] == pytest.approx(item["predicted_pKd_mean"], abs=2e-5)
    for seq, pbm in [("A" * 40, "AAA"), ("X" * 50, "YRETRV"), ("A" * 40, "YRETRX")]:
        with pytest.raises(ValueError):
            predict_pair(seq, pbm, models=models)


def test_mj():
    table = contact_matrix()
    assert torch.equal(table, table.T) and table.shape == (21, 21)
    assert torch.count_nonzero(table[-1]) == 0
    upper = table[:20, :20][torch.triu_indices(20, 20).unbind()]
    assert abs(upper.mean()) < 1e-6 and abs(upper.std() - 1) < 1e-6


def test_folds():
    table = ROOT / "data/pairs.csv"
    stats = validate_pair_dataset(table)
    assert stats["n_pairs"] == 45595 and stats["n_uncensored"] == 13487
    for setting in ["random", "pdz_heldout", "pbm_heldout"]:
        assert (
            validate_split_file(
                table, ROOT / "data/splits" / f"{setting}_split.csv", setting
            )["n_folds"]
            == 5
        )
    for f in (ROOT / "benchmarks/pbm_fold0").glob("*.pt"):
        model = build_model(f.stem)
        model.load_state_dict(
            torch.load(f, map_location="cpu", weights_only=True), strict=True
        )


def test_thermal_panel(models):
    panel = load_background_pdzs().set_index("pdz_label")
    table = pd.read_csv(ROOT / "benchmarks/thermal_shifts.csv")
    for key, group in table.groupby("Panel"):
        domain = panel.loc["MAST2_PDZ" if key == "C" else "DLG1_PDZ_3", "pdz_sequence"]
        scores, _ = predict_pKd_batch([domain] * len(group), group.PBM6, models)
        np.testing.assert_allclose(scores, group.pKd, atol=2e-5, rtol=0)


def test_panel_summary(models, tmp_path):
    panel = load_background_pdzs().iloc[:4]
    path = tmp_path / "panel.csv"
    panel.to_csv(path, index=False)
    top, _, _ = optimize_pbm6(
        panel.pdz_sequence.iloc[0],
        models=models,
        background_csv=path,
        random_initializations=2,
        steps=2,
        local_refinement_rounds=0,
    )
    assert np.isfinite(top.specificity_score).all()
