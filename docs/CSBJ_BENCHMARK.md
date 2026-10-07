# CSBJ matched benchmark

The matched benchmark compares the manuscript CNN models with frozen protein-language-model baselines. The separately released design ensemble supports the motif, variant and peptide-design applications.

## Models

1. CNN-concat.
2. Learned interaction map.
3. Learned interaction map plus normalized MJ channel.
4. Frozen ESM2-35M with mean pooling and an MLP.
5. Frozen ProtT5-XL-UniRef50 encoder with mean pooling and the same MLP.

Both PLMs encode the PDZ and PBM6 separately. Mean pooling excludes padding and special tokens. Two independent linear projections reduce the PDZ and PBM vectors to 64 dimensions each; concatenation feeds a 128 → 128 → 64 → 1 ReLU regressor with dropout 0.25. The ESM2 input dimension is 480 and the ProtT5 dimension is 1024, so the projection parameter counts differ. Pretrained backbone capacity and pretraining data are intrinsic model differences, not matched experimental hyperparameters. This is a comparison of practical frozen-encoder baselines, not a capacity-matched pretraining ablation or a claim about fully fine-tuned PLMs.

ESM2 is [facebook/esm2_t12_35M_UR50D](https://huggingface.co/facebook/esm2_t12_35M_UR50D), revision `6fbf070e65b0b7291e7bbcd451118c216cff79d8`. ProtT5 is the official [Rostlab encoder-only checkpoint](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc), revision `94a6abc029ae13029317b140b7424e012bf8dfbf`. Although its checkpoint is stored in half precision, it is loaded and executed in float32 here. This does not reconstruct precision discarded when that checkpoint was published. Encoder and trainable-head parameter counts are reported separately.

## Shared protocol

| Setting | All five neural models |
| --- | --- |
| Dataset | Released 45,595 aggregated measurements; unchanged pKd_label and censor flags |
| Splits | Original Colab random, PBM-heldout and PDZ-heldout; all five folds |
| Input | PDZ first 94 residues, PBM last 6 residues |
| Training seeds | Base 42; effective seed 42 + fold, identical across models |
| Shuffle | Independent generator with that effective seed; identical training row order |
| Loss | MSE, including original 3.1 censor replacement labels |
| Optimizer | AdamW, lr 0.001, weight decay 0.0001, default betas/epsilon |
| Batch | 512, including the final partial batch |
| Budget | Maximum 200 epochs, patience 20, no model-specific tuning |
| Selection | Minimum validation all-label RMSE; test evaluated after selection |
| Gradient clipping | Global norm 5, every model |
| Precision | Float32; no autocast; matmul and cuDNN TF32 disabled |
| Dropout | 0.25 in downstream regression branches |

The full suite contains 75 runs. Original inner validation is row-random and can share PDZ/PBM identities with training; the outer held-out groups remain isolated. This protocol restores original test assignments but deliberately standardizes clipping, minibatch seeding and numerical precision across the five models. Historical notebook metrics must therefore remain labelled as historical rather than being inserted into the new comparison.

## Frozen extraction and inference

Only sequences enter the frozen encoders. There is no affinity-label input, fitted global normalization, embedding fine-tuning or train/test-dependent pooling. Encoding a held-out sequence with a fixed external backbone is ordinary inference. Pretraining-corpus overlap is not excluded by these task-specific splits.

Extraction batch size is eight for both encoders and is separate from the training batch of 512. Caches contain sequence-indexed pooled features, pinned revisions and pretrained-file hashes. New sequences can be encoded on demand by `scripts/predict_plm_benchmark.py`; a sequence need not already exist in the cache. The production five-model design ensemble remains separate and unchanged.

## Outputs and metrics

Each run saves `best.pt`, `history.csv`, `metrics.json` and train/validation/test predictions. The suite saves its configuration, fold-level results and mean/sample-standard-deviation summary. Fresh output directories are required.

Report all-label and uncensored RMSE, pooled correlations and uncensored within-PDZ macro Spearman, Kendall tau-b and pairwise concordance. Duplicate PDZ/PBM6 exact labels use their median and predictions their mean; true ties are excluded from concordance and predicted ties receive half credit. Saved predictions retain float32 precision when read for ranking, whose tie tolerance is 1e-6 pKd. Ranking never enters the loss.

Five-fold standard deviations describe fold variation, not independent-sample confidence intervals. The data's censored labels are detection-limit substitutes rather than known affinities. TSA measurements are not read, retrained on or rescored in this benchmark.

## Run locally

```powershell
python -m pip install -e ".[dev,plm]"
python scripts/prepare_plm_features.py --device cuda
python scripts/train/run_neural_benchmarks.py --device cuda --output-dir results/training/csbj_benchmark
python scripts/analysis/summarize_neural_benchmarks.py --run results/training/csbj_benchmark --output-dir results/analysis/csbj_benchmark
```

For a short functionality test use a separate output path with `--settings pdz_heldout --folds 0 --epochs 2`. Such runs do not belong in the full performance comparison.

The ESM2 encoder contains 33,269,521 retained parameters (the model family is named 35M); the ProtT5 encoder contains 1,208,141,824. No backbone parameters are optimized downstream. The completed 75-run result tables are released under `benchmarks/csbj_20261006/`.
