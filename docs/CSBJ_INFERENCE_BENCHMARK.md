# Prediction runtime endpoint

Inference time is now an additional endpoint beside affinity error and within-PDZ ranking. It measures prediction, not training.

The released measurement uses 424 unique PBM6 sequences, one fixed 94-residue PDZ, and each model's PBM-held-out fold 0 checkpoint. It is a warmed single-model microbenchmark, not a five-member design-ensemble benchmark. All five workflows use float32, TF32 disabled, and a batch limit of 512 on the same GPU. The fixed PDZ is encoded once for PLMs. Model loading, one-time PDZ encoding, and disk I/O are excluded.

Two scenarios are mandatory:

1. Uncached peptides: tokenization, PBM feature extraction when applicable, transfer, regression, and return to CPU. Three warmups and five timed repetitions.
2. Reused inputs: PLM pooled vectors or CNN integer tokens already in CPU RAM; transfer and prediction are timed. Twenty warmups and fifty repetitions. This does not cache learned CNN features.

CUDA is synchronized before and after each measurement. Report median, minimum, maximum, all raw repeats, hardware, precision, workload, batch limit and checkpoint identity. Amortized time per peptide must not be called single-pair latency. Feature extraction batch 512 here is distinct from the batch 8 used to prepare the training caches.

The current implementation performs validation and per-sequence feature handling; these results describe the deployed code path, not an optimized architectural lower bound. Cached PLM scoring is faster than CNN+MJ, whereas uncached-peptide scoring includes encoder costs. CNN-concat is the fastest overall model in this workload.

## Reproduce in a fresh directory

```powershell
python scripts/analysis/benchmark_inference.py --run results/training/csbj_benchmark --output results/analysis/inference_repeat/timing.json --encoder-batch 512
python scripts/analysis/append_inference_report.py --run results/training/csbj_benchmark --report results/analysis/csbj_benchmark --timing results/analysis/inference_repeat/timing.json
```

The result tables and individual timing repetitions are included under `benchmarks/csbj_20261006/`. `inference_settings.json` records the hardware, software, numerical precision and workload used for those measurements.
