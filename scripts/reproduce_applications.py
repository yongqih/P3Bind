"""Rescore the paper's examples and optionally reproduce the larger analyses."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from p3bind import load_models, predict_pKd_batch, specificity_profile
from p3bind.core import load_background_pdzs
from p3bind.design import optimize_pbm6
from p3bind.motif import (
    generate_random_pbm6_library,
    score_pbm6_library,
    compute_enrichment,
)
from p3bind.variants import score_variant_effects, summarize_variant_effects

BASE = Path(__file__).resolve().parents[1] / "benchmarks"
LAP2 = "GFSISGGVGGRGNPFRPDDDGIFVTRVQPEGPASKLLQPGDKIIQANGYSFINIEHGQAVSLLKTFQNTVELIIVREV"


def reproduce(models, output):
    panel = load_background_pdzs().set_index("pdz_label")

    def score(label, peptides, expected):
        scores, _ = predict_pKd_batch(
            [panel.loc[label, "pdz_sequence"]] * len(peptides),
            peptides,
            models,
            batch_size=128,
        )
        np.testing.assert_allclose(scores, expected, atol=2e-5, rtol=0)
        return scores

    variants = pd.read_csv(BASE / "CRIPT_single_substitutions.csv")
    wt = score(
        "DLG4_PDZ_3", [variants.reference.iloc[0]], [variants.P3Bind_reference.iloc[0]]
    )[0]
    variants["delta"] = (
        score("DLG4_PDZ_3", variants.variant, variants.P3Bind_variant) - wt
    )
    print(
        "PSD-95 PDZ3, Spearman rho:",
        spearmanr(variants.experimental_delta, variants.delta).statistic,
    )
    variants.to_csv(output / "CRIPT.csv", index=False)
    entry, bg = specificity_profile(LAP2, "FCDSWV", models=models, batch_size=128)
    expected = pd.read_csv(BASE / "FCDSWV_domain_scores.csv")
    np.testing.assert_allclose(
        entry["target_pKd_mean"], expected.predicted_pKd.iloc[0], atol=2e-5, rtol=0
    )
    np.testing.assert_allclose(
        bg.set_index("pdz_id").background_pKd_mean.sort_index(),
        expected.query("role=='panel'")
        .set_index("panel_id")
        .predicted_pKd.sort_index(),
        atol=2e-5,
        rtol=0,
    )
    print("LAP2 target minus panel mean:", entry["specificity_score"])
    bg.to_csv(output / "LAP2_background.csv", index=False)
    effect = score_variant_effects(
        pd.DataFrame([dict(query_gene="CYSLTR2", WT_PBM6="RKETRV", MUT_PBM6="RKETRA")]),
        models=models,
        batch_size=128,
    )
    vals = (
        effect.loc[effect.pdz_label == "MAGI3_PDZ_2", ["WT_pKd_mean", "MUT_pKd_mean"]]
        .iloc[0]
        .values
    )
    np.testing.assert_allclose(vals, [6.036619, 3.622167], atol=2e-5, rtol=0)
    print("CYSLTR2 p.Val346Ala at MAGI3 PDZ2:", vals)
    ref = pd.read_csv(BASE / "CYSLTR2.csv").set_index("pdz_id").sort_index()
    np.testing.assert_allclose(
        effect.set_index("pdz_id").sort_index().delta_pKd,
        ref.delta_pKd,
        atol=2e-5,
        rtol=0,
    )
    effect.to_csv(output / "CYSLTR2.csv", index=False)
    for label, file in [
        ("DLG1_PDZ_3", "FP_summary.csv"),
        ("MAST2_PDZ", "MAST2_external_tool_scores.csv"),
    ]:
        table = pd.read_csv(BASE / file)
        table["predicted_pKd"] = score(label, table.PBM6, table.P3Bind_predicted_pKd)
        table.to_csv(output / file, index=False)
        print(label, table[["PBM6", "predicted_pKd"]].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results/applications"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--motifs",
        action="store_true",
        help="Score the full 100,000-peptide library for each domain",
    )
    ap.add_argument(
        "--design", action="store_true", help="Repeat the complete LAP2 search"
    )
    ap.add_argument(
        "--variants",
        type=Path,
        help="Supplementary Data 2 CSV or another table with WT_PBM6 and MUT_PBM6",
    )
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    models, _ = load_models(device=args.device)
    args.output.mkdir(exist_ok=True, parents=True)
    reproduce(models, args.output)
    if args.variants:
        frame = pd.read_csv(args.variants)
        variants = (
            frame.iloc[:, : frame.columns.get_loc("pdz_id")]
            if "pdz_id" in frame
            else frame
        )
        effects = score_variant_effects(
            variants.drop_duplicates(), models=models, batch_size=260
        )
        effects.to_csv(args.output / "variants.csv.gz", index=False)
        summarize_variant_effects(effects).to_csv(
            args.output / "variant_summary.csv", index=False
        )
    if args.design:
        for df, name in zip(
            optimize_pbm6(LAP2, models=models), ["candidates", "trajectory", "visited"]
        ):
            df.to_csv(args.output / f"design_{name}.csv", index=False)
    if args.motifs:
        peptides = generate_random_pbm6_library(100000, seed=20260608)
        records = []
        for p in load_background_pdzs().itertuples():
            ranked = score_pbm6_library(
                p.pdz_sequence, peptides, models, batch_size=512
            )
            records.append(compute_enrichment(ranked).assign(pdz_id=p.pdz_id))
        pd.concat(records).to_csv(args.output / "motif_enrichment.csv", index=False)


if __name__ == "__main__":
    main()
