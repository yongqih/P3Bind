# Matched five-model benchmark

Results accompanying the P3Bind CSBJ manuscript: five models × three split settings × five outer folds (75 runs).

| File | Contents |
| --- | --- |
| `fold_metrics.csv` | Test metrics, selected epoch and epochs completed for each run |
| `benchmark_results.csv` | Five-fold means and sample standard deviations |
| `paired_changes_vs_cnn_mj.csv` | Model minus CNN+MJ, paired by split and fold |
| `inference_metrics.csv` | Median and range of fixed-domain, 424-peptide prediction times |
| `inference_repeats.csv` | All individual timing repetitions |
| `inference_settings.json` | Hardware, software, precision and workload definitions |

Lower RMSE is better; higher ranking metrics are better. Within-PDZ ranking uses uncensored labels and equal domain weighting. The `seed` column records the base seed (42); the effective training seed is 42 + fold. Standard deviations describe variation across outer folds, not independent-sample confidence intervals.

CNN+MJ has the highest mean within-PDZ ranking scores under PBM holdout. ProtT5 has the lowest mean all-label and uncensored RMSE in all three settings. For uncached peptides, CNN+MJ is faster than either frozen PLM baseline; cached PLM embeddings make regression-head-only scoring faster than CNN+MJ. The latency comparison uses one checkpoint per model and is separate from the five-member ensemble used for peptide design.

See [the training protocol](../../docs/CSBJ_BENCHMARK.md) and [the timing protocol](../../docs/CSBJ_INFERENCE_BENCHMARK.md). Generate the manuscript benchmark figure with:

```powershell
python scripts/figures/plot_fig3_model_performance.py
```
