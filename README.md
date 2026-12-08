# P3Bind

P3Bind estimates the affinity of a PDZ domain for a C-terminal peptide. It scores the last six peptide residues against the complete domain and reports the mean predicted pKd across five CNN+MJ models. Larger values indicate stronger predicted binding. The package also supports specificity profiling, motif analysis, peptide design and variant scoring.

**[Download v1.0.0 wheel](https://github.com/yongqih/P3Bind/raw/main/packages/v1.0.0/p3bind-1.0.0-py3-none-any.whl)** · [SHA-256](packages/v1.0.0/SHA256SUMS) · [Source archive](https://github.com/yongqih/P3Bind/archive/refs/tags/v1.0.0.zip) · [Paper figures](figures/manuscript) · [Benchmark tables](benchmarks) · [Reproduction guide](docs/REPRODUCIBILITY.md)

## Install

Use Python 3.10–3.13 in a fresh environment. For prediction alone, download the wheel above and run `python -m pip install p3bind-1.0.0-py3-none-any.whl`. For the examples, data and analysis scripts, install from the tagged source:

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/yongqih/P3Bind.git
cd P3Bind
python -m pip install .
python scripts/02_batch_predict.py
```

The example writes [the supplied pairs](examples/example_pairs.csv) to `results/predictions/example_predictions.csv` with their predictions. The package includes all ten ensemble members, the MJ matrix and the 260-domain background panel. Inference runs on CPU or CUDA without Git LFS or a separate model download.

## Score one pair

```python
from p3bind import load_models, predict_pair

pdz = "EIRVRVEKDPELGFSISGGVGGRGNPFRPDDDGIFVTRVQPEGPASKLLQPGDKIIQANGYSFINIEHGQAVSLLKTFQNTVELIIVREV"
models, files = load_models(device="cpu")
result = predict_pair(pdz, "YRETRV", models=models)
print(round(result["predicted_pKd_mean"], 4))  # 4.2907
```

Supply the PDZ domain sequence and the peptide in N-to-C order using canonical one-letter amino acid codes. Longer peptides are reduced to their C-terminal six residues. For batches, use columns `pdz_sequence` and `pbm6`, with an optional `pair_id`. The CSV interface also accepts `peptide` or `pbm_sequence_10aa` in place of `pbm6`.

pKd is −log10(Kd in molar units). The model estimates pKd from sequence. Use the scores to prioritize peptides for a given domain. The reported standard deviation describes variation among the five models. It does not quantify experimental uncertainty.

## Which models should I use?

| Purpose | Files | How to use |
| --- | --- | --- |
| New predictions and the paper's application scores | [Full-data ensemble](src/p3bind/weights/full) | Default. Five seeds (42–46), 45,595 records and 49 epochs per member. The model masks padding and uses a normalized Miyazawa–Jernigan contact potential. |
| Reconstruct the initial DLG1-PDZ3 candidate selection | [Original selection ensemble](src/p3bind/weights/legacy) | Use `load_models("legacy", device="cpu")`. These five checkpoints retain their original 100-position representation and compatibility matrix. |
| Estimate performance on unseen examples | [Held-out predictions](benchmarks/heldout_predictions.csv.gz) | Use `python scripts/reproduce_benchmark.py`. Each prediction comes from the corresponding training fold. |

The default changed in v1.0.0. To reproduce an earlier analysis, specify the ensemble explicitly. SHA-256 checksums are checked when either packaged ensemble loads.

## Reproduce the study

```sh
python -m pip install ".[dev,plots]"
python -m pytest -q
python scripts/reproduce_benchmark.py
python scripts/reproduce_applications.py
python scripts/plot_comparisons.py
```

The [guide](docs/REPRODUCIBILITY.md) describes the input data, fixed splits, training, optional protein language models and figure sources. The wheel contains the prediction library and its resources. Scripts, benchmark tables and figures are distributed with the source archive.

## Citation

Yongqi Huang, Yibo Shi, Hanzhi Wang and Parker C. Wilson. **P3Bind: An interaction-aware sequence framework for quantitative PDZ-PBM affinity prediction and motif design.** *Computational and Structural Biotechnology Journal* (accepted).

See [CITATION.cff](CITATION.cff) for software citation metadata. The [MIT license](LICENSE) covers the P3Bind code. Please cite the original sources for the data and third-party methods you use.
