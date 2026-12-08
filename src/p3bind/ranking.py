"""Within-PDZ ranking of distinct PBM6s using uncensored training/evaluation labels.

Censored measurements supply bounds, not exact ranks.
Duplicate (full PDZ sequence, PBM6) observations collapse to median exact pKd;
evaluation predictions collapse to their mean. Ranking does not alter regression.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr


def read_prediction_csv(path):
    """Preserve model-output precision when evaluating serialized predictions."""
    return pd.read_csv(path, dtype={"y_pred": np.float32})


def _validate(frame, target):
    required = {"pdz_sequence", "pbm6", "is_censored_label", target}
    if not required <= set(frame):
        raise ValueError(f"Missing ranking columns: {required - set(frame)}")
    if frame[list(required)].isna().any().any():
        raise ValueError("Missing ranking values")
    if not np.isfinite(frame[target].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite ranking targets")
    if not frame.is_censored_label.isin([0, 1]).all():
        raise ValueError("Censor flags must be 0 or 1")


def _check_gap(min_gap):
    if not math.isfinite(min_gap) or min_gap < 0:
        raise ValueError("Ranking minimum gap must be finite and nonnegative")


def within_pdz_ranking(frame: pd.DataFrame, min_gap: float = 0.0):
    """Return summary and per-PDZ table, with equal-PDZ (macro) primary metrics.

    Spearman/Kendall use all collapsed exact values, including true ties. Pairwise
    concordance excludes true gaps <= min_gap + 1e-6 pKd; predicted ties earn 0.5.
    A constant predictor earns zero correlation for a variable-target PDZ (an
    explicit zero-skill scoring convention), rather than dropping that PDZ.
    Groups with constant truth / <2 distinct PBMs have undefined correlations.
    """
    _check_gap(min_gap)
    _validate(frame, "y_true")
    if not np.isfinite(frame.y_pred.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite ranking predictions")
    exact = frame.loc[frame.is_censored_label == 0]
    collapsed = (
        exact.groupby(["pdz_sequence", "pbm6"], sort=True)
        .agg(y_true=("y_true", "median"), y_pred=("y_pred", "mean"))
        .reset_index()
    )
    rows = []
    for pdz, group in collapsed.groupby("pdz_sequence", sort=True):
        y, p = group.y_true.to_numpy(), group.y_pred.to_numpy()
        variable_truth = len(y) >= 2 and np.unique(y).size > 1
        constant_prediction = np.unique(p).size < 2
        rho = tau = float("nan")
        if variable_truth:
            rho = 0.0 if constant_prediction else float(spearmanr(y, p).statistic)
            tau = (
                0.0
                if constant_prediction
                else float(kendalltau(y, p, variant="b").statistic)
            )
        i, j = np.triu_indices(len(y), k=1)
        gap = y[i] - y[j]
        keep = np.abs(gap) > min_gap + 1e-6
        signed = np.sign(gap[keep]) * (p[i[keep]] - p[j[keep]])
        wins = int((signed > 1e-6).sum())
        ties = int((np.abs(signed) <= 1e-6).sum())
        pairs = len(signed)
        rows.append(
            dict(
                pdz_sequence=pdz,
                n_unique_pbm6=len(y),
                spearman=rho,
                kendall_tau_b=tau,
                constant_prediction=constant_prediction,
                n_comparable_pairs=pairs,
                n_correct_pairs=wins,
                n_prediction_ties=ties,
                pairwise_concordance=(wins + 0.5 * ties) / pairs
                if pairs
                else float("nan"),
            )
        )
    columns = [
        "pdz_sequence",
        "n_unique_pbm6",
        "spearman",
        "kendall_tau_b",
        "constant_prediction",
        "n_comparable_pairs",
        "n_correct_pairs",
        "n_prediction_ties",
        "pairwise_concordance",
    ]
    table = pd.DataFrame(rows, columns=columns)
    total_pairs = int(table.n_comparable_pairs.sum())
    summary = dict(
        ranking_n_pdz_total=int(frame.pdz_sequence.nunique()),
        ranking_n_pdz_with_exact_labels=len(table),
        ranking_n_pdz_correlation=int(table.spearman.notna().sum()),
        ranking_n_pdz_comparable=int((table.n_comparable_pairs > 0).sum()),
        ranking_n_exact_rows=len(exact),
        ranking_n_unique_exact_pairs=len(collapsed),
        ranking_n_comparable_pairs=total_pairs,
        ranking_macro_spearman=float(table.spearman.mean()),
        ranking_macro_kendall_tau_b=float(table.kendall_tau_b.mean()),
        ranking_macro_pairwise_concordance=float(table.pairwise_concordance.mean()),
        ranking_micro_pairwise_concordance=float(
            (table.n_correct_pairs.sum() + 0.5 * table.n_prediction_ties.sum())
            / total_pairs
        )
        if total_pairs
        else float("nan"),
        ranking_min_gap=min_gap,
    )
    return summary, table
