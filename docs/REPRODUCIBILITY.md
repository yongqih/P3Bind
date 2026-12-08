# Reproducing P3Bind v1.0.0

Run commands from the root of the tagged source tree after installation. Generated files go under `results/` by default.

## Measurements and models

[The pair table](../data/pairs.csv) contains 45,595 aggregated records from the PDZ affinity measurements of [Gogl et al.](https://doi.org/10.1038/s41467-022-33018-0). Join the [five-fold assignments](../data/splits) by `pair_id`. Use `pKd_label` and `is_censored_label` for analysis. The 13,487 uncensored records support within-domain ranking. The all-label regression benchmark retains the 3.1 floor for censored records.

Each fold has train, validation and test assignments. The held-out entity is the terminal six-residue sequence for PBM-held-out tests and the PDZ sequence for PDZ-held-out tests. Validation follows the supplied record-level assignments. The five folds give five paired estimates for each model and split. Summaries use the sample standard deviation across folds.

The package stores the [raw and normalized contact tables](../src/p3bind/data) for the [Miyazawa–Jernigan potential](https://doi.org/10.1006/jmbi.1996.0114). The model uses the same amino acid order for both axes and reserves a separate zero row and column for padding. Full-domain inputs in the dataset span 56–110 residues.

## Benchmark and training

```sh
python scripts/reproduce_benchmark.py
python scripts/train.py --setting pbm_heldout --fold 0 --model interaction_map_mj --output results/mj_fold0
python scripts/train.py --setting full --seed 42 --output results/full42
```

The first command recomputes the fold metrics and pooled screening yields from 683,925 out-of-fold predictions. It checks test assignments, sequences, labels and the reported metrics. For example, the pooled PBM-held-out top-decile screen with CNN+MJ recovered 594 of 930 strong binders (63.9%). The screening rule is implemented in [screen](../scripts/reproduce_benchmark.py).

The other two commands illustrate separate training runs. Give each run a new output directory. To train the full benchmark, combine folds 0–4 with each of the three settings (`random`, `pbm_heldout`, `pdz_heldout`) and five models (`cnn_concat`, `interaction_map`, `interaction_map_mj`, `esm2_35m`, `prott5`). Each fold uses seed 42 + fold, MSE, AdamW (learning rate 0.001, weight decay 0.0001), gradient clipping at 5, batch size 512, dropout 0.25 and float32 with TF32 disabled. Training stops after 20 epochs without improvement in validation RMSE or at epoch 200.

For deployment, repeat the full-data command with seeds 42–46. Each member uses 49 epochs, the median best epoch for CNN+MJ in the PBM-held-out folds. Load the five resulting seed files together from one directory with `load_models(checkpoint_dir=...)`. Hardware and software versions can affect retraining results.

### Optional encoder baselines and timing

```sh
python -m pip install ".[plm]"
python scripts/benchmark_inference.py --output results/timing.json
```

The timing script requires CUDA. It scores 424 peptides against one 94-residue input using one PBM-held-out fold 0 checkpoint per model. It reports fresh and cached input timings separately. The two language-model checkpoints contain the regression heads. The pinned [ESM2-35M and ProtT5 encoders](../src/p3bind/plm.py) download from Hugging Face on first use. Both encoders stay frozen, with separate residue means for the PDZ and PBM.

## From scores to figures

The [figure directory](../figures/manuscript) contains the six main figures and four supplementary figures. The following commands reproduce selected quantitative panels and scores.

| Figure | Source and computation |
| --- | --- |
| 1–2 | Workflow and architectures. See [networks.py](../src/p3bind/networks.py) and [plm.py](../src/p3bind/plm.py). |
| 3 | Run `scripts/reproduce_benchmark.py` for the neural benchmarks. Run `scripts/plot_comparisons.py` for paired P3Bind, POW, PDZPepInt and HSM/D metrics on 7,293 common test records. |
| 4 | [Motif enrichment](../benchmarks/motif_enrichment.csv) and [68 CRIPT substitutions](../benchmarks/CRIPT_single_substitutions.csv). The latter use [GSE265816](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE265816). The plotting script computes Spearman correlations from the per-substitution changes. |
| 5 | [CYSLTR2 variant scores](../benchmarks/CYSLTR2.csv) across 260 domains. For the complete variant set, supply the paper's Supplementary Data 2. |
| 6 | [Thermal shift means](../benchmarks/thermal_shifts.csv), [MAST2 tool scores](../benchmarks/MAST2_external_tool_scores.csv) and [apparent affinity estimates](../benchmarks/FP_summary.csv). Thermal shifts and FP estimates are separate experimental readouts. |

```sh
python scripts/reproduce_applications.py
python scripts/plot_comparisons.py
```

The first command rescores CRIPT substitutions, the LAP2 example, CYSLTR2 p.Val346Ala and the DLG1-PDZ3 and MAST2-PDZ examples, checking predictions against the supplied tables. The second plots the archived external comparisons without calling external servers. P3Bind predicts pKd, POW and PDZPepInt return decision scores, and HSM/D returns a binding probability. Compare their rankings and score changes within a domain.

For larger computations, add `--motifs` for 100,000 six-mers per domain, `--design` to repeat the LAP2 search, or `--variants "Supplementary Data 2.csv"` to rescore the paper's variant inputs. The LAP2 [candidate table](../benchmarks/design_candidates.csv), [trajectory](../benchmarks/design_trajectory.csv) and [domain scores](../benchmarks/FCDSWV_domain_scores.csv) are included so the example can be inspected without rerunning the full search.
