"""Plot the fold-paired comparison and the CRIPT substitution series."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
OUT = ROOT / "results" / "comparisons"
COLORS = {
    "PDZPepInt": "#857295",
    "POW": "#658291",
    "HSM/D": "#af6c40",
    "P3Bind": "#005b67",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#384d58",
            "font.size": 10,
        }
    )
    scores = pd.read_csv(DATA / "external_rankings.csv")
    assert (
        len(scores) == 20
        and scores.groupby("tool").uncensored_records.sum().eq(7293).all()
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), layout="constrained")
    for ax, (metric, title) in zip(
        axes,
        [
            ("concordance", "Pairwise concordance"),
            ("spearman", "Spearman ρ"),
            ("kendall_tau_b", "Kendall τ-b"),
        ],
    ):
        paired = scores.pivot(index="fold", columns="tool", values=metric)[list(COLORS)]
        assert paired.shape == (5, 4) and paired.notna().all().all()
        ax.plot(range(4), paired.values.T, color="#b7c2c8", lw=1, zorder=1)
        for i, name in enumerate(paired):
            ax.scatter(
                [i] * 5,
                paired[name],
                color=COLORS[name],
                s=32,
                edgecolor="white",
                lw=0.6,
                zorder=2,
            )
            ax.scatter(
                i,
                paired[name].mean(),
                color=COLORS[name],
                marker="D",
                s=63,
                edgecolor="#19333c",
                zorder=3,
            )
        ax.set_xticks(range(4), list(paired), rotation=24, ha="right")
        ax.set_title(title, pad=12, weight="bold")
        ax.margins(x=0.14, y=0.12)
    fig.savefig(OUT / "fold_rankings.pdf")
    plt.close(fig)
    variants = pd.read_csv(DATA / "CRIPT_single_substitutions.csv")
    highlight = variants.position.eq(0) & variants.change.eq("V>Y")
    assert len(variants) == 68 and highlight.sum() == 1
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.35), layout="constrained")
    for ax, name, label in zip(
        axes,
        ["P3Bind", "POW", "PDZPepInt", "HSM/D"],
        [
            "Δ predicted pKd",
            "Δ decision score",
            "Δ decision score",
            "Δ binding probability",
        ],
    ):
        x, y = variants.experimental_delta, variants[name + "_delta"]
        rho = spearmanr(x, y).statistic
        print(f"{name}: Spearman rho = {rho:.3f}")
        ax.axhline(0, color="#d6dce0", lw=0.9)
        ax.axvline(0, color="#d6dce0", lw=0.9)
        ax.scatter(
            x, y, s=27, edgecolor="white", lw=0.5, color=COLORS[name], alpha=0.88
        )
        ax.scatter(
            x[highlight],
            y[highlight],
            marker="D",
            s=54,
            edgecolor="white",
            color="#ba502b",
        )
        ax.set_title(f"{name}\nSpearman ρ = {rho:.3f}", pad=10)
        ax.set_ylabel(label)
    fig.supxlabel(
        "Measured change in binding fitness      ◆  P0 Val → Tyr", fontsize=10
    )
    fig.savefig(OUT / "CRIPT_substitutions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
