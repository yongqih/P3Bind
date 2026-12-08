"""Recompute held-out regression, within-domain ranking and top-decile yield."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from p3bind.ranking import within_pdz_ranking, read_prediction_csv

ROOT = Path(__file__).resolve().parents[1]
KEY = ["model", "setting", "fold"]
METRICS = [
    "rmse",
    "rmse_uncensored",
    "ranking_macro_spearman",
    "ranking_macro_kendall_tau_b",
    "ranking_macro_pairwise_concordance",
]


def score(frame):
    exact = frame[frame.is_censored_label == 0]

    def rmse(t):
        return float(
            np.sqrt(
                np.mean(
                    (t.y_pred.to_numpy(dtype=float) - t.y_true.to_numpy(dtype=float))
                    ** 2
                )
            )
        )

    ranking, _ = within_pdz_ranking(frame)
    return dict(rmse=rmse(frame), rmse_uncensored=rmse(exact), **ranking)


def screen(frame):
    keys = ["fold", "pdz_sequence"]
    a = (
        frame.groupby(keys + ["pbm6"])
        .agg(
            y=("y_true", "median"), p=("y_pred", "mean"), c=("is_censored_label", "min")
        )
        .reset_index()
    )
    a["strong"] = (a.y >= 5) & (a.c == 0)
    g = a.groupby(keys)
    a = a[(g.y.transform("size") >= 10) & (g.strong.transform("sum") > 0)].copy()
    g = a.groupby(keys)
    n = g.p.transform("size")
    budget = np.ceil(n / 10)
    lo, hi = [g.p.rank(ascending=False, method=method) for method in ("min", "max")]
    chosen = ((budget - lo + 1) / (hi - lo + 1)).clip(0, 1)
    return dict(
        domains=a.pdz_sequence.nunique(),
        selected=round(chosen.sum()),
        strong=a.strong.sum(),
        hits=chosen[a.strong].sum(),
        recall=chosen[a.strong].mean(),
        random_recall=(budget / n)[a.strong].mean(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results/benchmark"))
    args = ap.parse_args()
    root = ROOT / "benchmarks"
    data = read_prediction_csv(root / "heldout_predictions.csv.gz")
    targets = pd.read_csv(ROOT / "data/pairs.csv").set_index("pair_id")
    if (
        len(data) != len(targets) * 15
        or data.duplicated(["model", "setting", "pair_id"]).any()
    ):
        raise ValueError("Incomplete outer-fold assignments")
    for setting, t in data.groupby("setting"):
        split = (
            pd.read_csv(ROOT / f"data/splits/{setting}_split.csv")
            .query("split=='test'")
            .set_index("pair_id")
        )
        assert np.array_equal(t.fold, split.loc[t.pair_id, "fold"])
        expected = targets.loc[t.pair_id]
        for k in ["pdz_sequence", "pbm6", "is_censored_label"]:
            assert np.array_equal(t[k], expected[k])
        np.testing.assert_allclose(t.y_true, expected.pKd_label, atol=1e-6)
    records = [dict(zip(KEY, keys), **score(g)) for keys, g in data.groupby(KEY)]
    folds = pd.DataFrame(records).set_index(KEY).sort_index()
    reference = pd.read_csv(root / "fold_metrics.csv").set_index(KEY).sort_index()
    assert len(folds) == 75 and folds.index.equals(reference.index)
    for k in METRICS:
        np.testing.assert_allclose(folds[k], reference[k], atol=1e-6, rtol=0, err_msg=k)
    summary = folds.groupby(["model", "setting"])[METRICS].agg(["mean", "std"])
    pbm = data[data.setting == "pbm_heldout"]
    screens = pd.DataFrame(
        [dict(model=k, **screen(g)) for k, g in pbm.groupby("model")]
    ).set_index("model")
    known = (
        pd.read_csv(root / "top_decile_pooled.csv")
        .query("setting=='pbm_heldout'")
        .set_index("model")
    )
    for k in ("hits", "selected", "strong", "random_recall"):
        np.testing.assert_allclose(screens[k], known.loc[screens.index, k])
    args.output.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.output / "folds.csv")
    summary.to_csv(args.output / "summary.csv")
    screens.to_csv(args.output / "top_decile.csv")
    print("Recomputed 75 folds and five PBM screen yields.")
    print(screens.to_string())


if __name__ == "__main__":
    main()
