"""Export completed benchmark results, paired fold changes and a concise report."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {"cnn_concat": "CNN-concat", "interaction_map": "Interaction map",
          "interaction_map_mj": "CNN+MJ", "esm2_35m": "ESM2-35M", "prott5": "ProtT5"}
METRICS = {"rmse": "全标签 RMSE", "rmse_uncensored": "未截尾 RMSE", "pearson": "Pearson",
           "ranking_macro_spearman": "PDZ 内 Spearman",
           "ranking_macro_kendall_tau_b": "PDZ 内 Kendall",
           "ranking_macro_pairwise_concordance": "PDZ 内成对一致率"}


def summarize(run, output):
    run, output = Path(run), Path(output)
    if output.exists():
        raise FileExistsError("A new report directory is required")
    manifest = json.loads((run / "manifest.json").read_text())
    completion = json.loads((run / "complete.json").read_text())
    expected = set(product(manifest["settings"], manifest["models"], manifest["folds"]))
    if (completion["completed"] != len(expected) or completion["expected"] != len(expected)
            or manifest["expected_runs"] != len(expected)):
        raise ValueError("The requested benchmark suite is not complete")
    frame = pd.read_csv(run / "neural_metrics.csv")
    keys = ["setting", "model", "fold"]
    if len(frame) != len(expected) or set(frame[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Invalid fold table")
    if not np.isfinite(frame[list(METRICS)].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite benchmark metrics")
    if not frame.seed.eq(manifest["training"]["seed"]).all():
        raise ValueError("Base training seeds do not match the run settings")
    output.mkdir(parents=True)
    frame.to_csv(output / "fold_metrics.csv", index=False)
    long, paired = [], []
    lines = ["# CSBJ benchmark 结果", "", "下表为本次统一协议下的结果；均值 ± 样本标准差按测试折计算。", "",
             "| 划分 | 模型 | " + " | ".join(METRICS.values()) + " |",
             "| --- | --- | " + " | ".join(["---:"] * len(METRICS)) + " |"]
    for (setting, model), group in frame.groupby(["setting", "model"], sort=False):
        values = []
        for metric in METRICS:
            mean, sd = group[metric].mean(), group[metric].std(ddof=1)
            values.append(f"{mean:.4f} ± {sd:.4f}")
            long.append(dict(model=LABELS[model], split=setting, metric=metric, mean=mean, std=sd,
                             n_folds=len(group)))
        lines.append(f"| {setting} | {LABELS[model]} | " + " | ".join(values) + " |")
        base = frame.loc[frame.setting.eq(setting) & frame.model.eq("interaction_map_mj")]
        if model != "interaction_map_mj" and len(base):
            match = group.merge(base, on=["setting", "fold", "seed"], suffixes=("", "_cnn"), validate="one_to_one")
            for _, row in match.iterrows():
                paired.append(dict(setting=setting, model=model, fold=int(row.fold),
                                   **{f"delta_{m}": row[m] - row[f"{m}_cnn"] for m in METRICS}))
    pd.DataFrame(long).to_csv(output / "benchmark_results.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired_changes_vs_cnn_mj.csv", index=False)
    lines += ["", "RMSE 越低越好，相关性与成对一致率越高越好。配对变化方向为模型减 CNN+MJ。",
              "", "原始 Colab 划分固定；所有模型使用相同训练预算与模型选择规则。ESM2 和 ProtT5 均冻结主干。",
              "标准差描述折间变化，不是独立样本置信区间。截尾标签 3.1 是替代值；相对排序仅使用未截尾标签。",
              "实验验证使用另行发布的设计 ensemble，不属于该五模型训练比较。"]
    if len(manifest["folds"]) != 5 or manifest["training"]["epochs"] != 200:
        lines.insert(2, "**短试跑或部分折结果，只验证流程，不用于论文性能结论。**")
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.run, args.output_dir)
