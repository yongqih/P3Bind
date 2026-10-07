import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from p3bind.ranking import within_pdz_ranking


def panel():
    return pd.DataFrame(dict(pair_id=range(6), pdz_sequence=['A'] * 3 + ['B'] * 3,
                             pbm6=['AAAAAA', 'CCCCCC', 'DDDDDD'] * 2,
                             y_true=[4., 5., 6., 4., 5., 6.],
                             y_pred=[4., 5., 6., 6., 5., 4.], is_censored_label=[0] * 6))


def test_within_pdz_correlations_and_pairwise_macro():
    frame = panel()
    metrics, table = within_pdz_ranking(frame)
    assert metrics['ranking_macro_spearman'] == 0
    assert metrics['ranking_macro_kendall_tau_b'] == 0
    assert metrics['ranking_macro_pairwise_concordance'] == .5
    assert metrics['ranking_n_comparable_pairs'] == 6
    frame.loc[frame.pdz_sequence == 'B', 'y_pred'] += 100
    shifted, _ = within_pdz_ranking(frame)
    assert shifted == metrics  # Independent PDZ offsets must not affect ranking.
    assert table.n_unique_pbm6.tolist() == [3, 3]


def test_prediction_ties_get_half_credit_and_zero_correlation():
    frame = panel().iloc[:3].copy()
    frame.y_pred = 1.
    metrics, _ = within_pdz_ranking(frame)
    assert metrics['ranking_macro_spearman'] == 0
    assert metrics['ranking_macro_kendall_tau_b'] == 0
    assert metrics['ranking_macro_pairwise_concordance'] == .5


def test_censoring_duplicates_truth_ties_and_gap():
    frame = panel().iloc[:3].copy()
    frame.loc[2, 'is_censored_label'] = 1
    frame.loc[2, 'y_pred'] = -100
    duplicate = frame.iloc[[0]].copy()
    duplicate.pair_id = 100
    duplicate.y_true = 4.2
    frame = pd.concat([frame, duplicate], ignore_index=True)
    metrics, table = within_pdz_ranking(frame)
    assert metrics['ranking_n_exact_rows'] == 3
    assert metrics['ranking_n_unique_exact_pairs'] == 2
    assert metrics['ranking_n_comparable_pairs'] == 1
    assert metrics['ranking_macro_pairwise_concordance'] == 1
    metrics, _ = within_pdz_ranking(frame, min_gap=1)
    assert metrics['ranking_n_comparable_pairs'] == 0
    # Constant truth is undefined, not zero-skill evidence.
    frame.y_true = 4.
    metrics, _ = within_pdz_ranking(frame)
    assert metrics['ranking_n_pdz_correlation'] == 0
    assert np.isnan(metrics['ranking_macro_spearman'])
    frame.is_censored_label = 1
    metrics, table = within_pdz_ranking(frame)
    assert metrics['ranking_n_pdz_with_exact_labels'] == 0 and table.empty


def test_reject_bad_metadata_and_parameters():
    frame = panel()
    with pytest.raises(ValueError):
        within_pdz_ranking(frame, min_gap=-1)
    frame.loc[0, 'y_pred'] = np.nan
    with pytest.raises(ValueError, match='Non-finite'):
        within_pdz_ranking(frame)


def test_training_integration_and_unchanged_checkpoint_selection(tmp_path, monkeypatch):
    from p3bind import benchmark_run as runner
    from p3bind.benchmark_run import TrainingConfig

    base = panel().rename(columns={"y_true": "pKd_label"})
    base.pdz_sequence = ["A" * 30] * 3 + ["C" * 30] * 3
    parts = {name: base.assign(pair_id=base.pair_id + index * 6, split=name)
             for index, name in enumerate(["train", "val", "test"])}
    config = TrainingConfig(batch_size=6, epochs=2)
    torch.set_num_threads(2)
    original = tmp_path / "ranking"
    metrics = runner.train_one(parts, "cnn_concat", "random", 0, original, config, torch.device("cpu"))
    history = pd.read_csv(original / "history.csv")
    assert metrics["best_epoch"] == history.val_rmse.idxmin() + 1
    assert metrics["test"]["ranking_n_comparable_pairs"] == 6
    assert (original / "best.pt").is_file()
    assert pd.read_csv(original / "test_predictions.csv").y_pred.notna().all()
    monkeypatch.setattr(runner, "within_pdz_ranking", lambda *a, **kw: ({}, pd.DataFrame()))
    control = tmp_path / "no_ranking"
    other = runner.train_one(parts, "cnn_concat", "random", 0, control, config, torch.device("cpu"))
    assert other["best_epoch"] == metrics["best_epoch"]
    left = torch.load(original / "best.pt", weights_only=True)
    right = torch.load(control / "best.pt", weights_only=True)
    for key in left:
        torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
