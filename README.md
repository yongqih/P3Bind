# P3Bind

P3Bind is an interaction-aware sequence framework for quantitative PDZ–PBM affinity prediction, motif preference analysis, specificity-aware PBM design, and natural PBM variant-effect analysis.

This release is a standard Python project intended to run locally in PyCharm or from a terminal. The historical Colab notebooks are retained as provenance snapshots; Google Drive mounting and notebook state are not required. The CSBJ revision adds frozen ESM2-35M and ProtT5 encoder baselines alongside the manuscript CNN and interaction-map models, including within-PDZ ranking and prediction-time comparisons.

## Install and open in PyCharm

Use Python 3.10–3.13. On Windows, a short project/interpreter path is recommended because PyTorch contains deeply nested package paths.

```powershell
git clone https://github.com/yongqih/P3Bind.git
cd P3Bind
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,plm]"
python scripts/00_check_setup.py
```

In PyCharm, open the repository root, select `.venv\Scripts\python.exe`, and keep the working directory at the repository root. All curated scripts resolve data and checkpoints relative to the repository, so they also work when launched from another working directory.

## Included release assets

- `data/raw/all_data_pair_aggregated.csv`: 45,595 aggregated PDZ–10-aa-peptide measurements; model features use the terminal PBM6.
- `data/splits/{random,pbm_heldout,pdz_heldout}_split.csv`: fixed five-fold assignments.
- `data/processed/background_pdz.csv`: 260-sequence PDZ specificity panel.
- `checkpoints/design_models/best_model_fold_*_design_m.pth`: five-model design ensemble.
- `benchmarks/csbj_20261006/`: fold-level results, paired comparisons and inference measurements used in the manuscript.
- `src/p3bind/`: importable inference, benchmark, training, design, motif, variant, and validation APIs.

Generated outputs under `results/` are ignored by Git.

The pretrained design checkpoints use Git LFS. Install [Git LFS](https://git-lfs.com/) and run `git lfs pull` after cloning if checkpoint files contain text pointers rather than model weights.

## Inference

```powershell
python scripts/01_predict_single.py --pdz-seq <PDZ_SEQUENCE> --pbm YRETRV
python scripts/02_batch_predict.py --input-csv examples/example_pairs.csv
python scripts/03_specificity_profile.py --target-pdz-seq <PDZ_SEQUENCE> --pbm YRETRV
python scripts/04_mutation_scan.py --target-pdz-seq <PDZ_SEQUENCE> --pbm YRETRV
```

Batch input accepts `pdz_sequence` plus any one of `pbm6`, `pbm_sequence_10aa`, or `peptide`.

## Main-text reproduction

Traditional baselines:

```powershell
python scripts/analysis/run_baseline_benchmarks.py
```

Matched CNN-concat, learned interaction-map, interaction-map+MJ, ESM2-35M and ProtT5 benchmarks (GPU recommended):

```powershell
python scripts/prepare_plm_features.py --device cuda
python scripts/train/run_neural_benchmarks.py --device cuda --output-dir results/training/csbj_benchmark
python scripts/analysis/summarize_neural_benchmarks.py --run results/training/csbj_benchmark --output-dir results/analysis/csbj_benchmark
```

Design ensemble training (writes new checkpoints under `results/training/`):

```powershell
python scripts/train/train_design_ensemble.py --device cuda
```

Downstream analyses:

```powershell
python scripts/analysis/run_motif_landscape.py --device cuda
python scripts/analysis/run_design_demo.py --target-pdz-seq <PDZ_SEQUENCE>
python scripts/analysis/run_variant_effect_analysis.py --variants-csv <CLEANED_VARIANTS.csv>
```

The complete neural benchmark has 75 runs: five models, three split settings and five folds. All share batch 512, MSE, AdamW, 200-epoch maximum, patience 20 and float32. Output directories must be new. Feature extraction uses a separate batch of eight sequences; it does not change training batches. See [docs/CSBJ_BENCHMARK.md](docs/CSBJ_BENCHMARK.md) for the exact protocol and model-size distinctions. Reduced-fold or reduced-epoch runs should use separately named output directories.

Prediction time, after completing the benchmark:

```powershell
python scripts/analysis/benchmark_inference.py --run results/training/csbj_benchmark --output results/analysis/inference_repeat/timing.json
python scripts/analysis/append_inference_report.py --run results/training/csbj_benchmark --report results/analysis/csbj_benchmark --timing results/analysis/inference_repeat/timing.json
```

See [docs/CSBJ_INFERENCE_BENCHMARK.md](docs/CSBJ_INFERENCE_BENCHMARK.md) for uncached versus reusable-input workloads. CNN+MJ is used for peptide prioritization because it combines strong held-out-peptide ranking with lightweight new-peptide inference; ProtT5 achieves lower mean regression error across the three split settings.

## Manuscript figures

The current manuscript order is Figure 1 overview, Figure 2 architecture, Figure 3 performance, Figure 4 motif landscape, Figure 5 natural variants, Figure 6 TSA validation, Supplementary Figure S1 dataset, and Supplementary Figure S2 design. Figure 1 and Figure 2 are schematics; computational plotting entry points are under `scripts/figures/`.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [docs/FIGURE_REPRODUCTION.md](docs/FIGURE_REPRODUCTION.md).

## Tests

```powershell
python -m pytest -q
```

The tests validate the released dataset/splits and reproduce the five published DLG1-PDZ3 TSA candidate predictions from the committed ensemble weights.

## Citation

Please cite the P3Bind manuscript and this repository.

> P3Bind: An interaction-aware sequence framework for quantitative PDZ–PBM affinity prediction and motif design
