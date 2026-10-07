# Original Colab benchmark splits

These files are the original Colab benchmark assignments. All model comparisons use them without regenerating folds. Pair IDs are zero-based row indices in `data/raw/all_data_pair_aggregated.csv`.

| Setting | SHA256 |
| --- | --- |
| random | e966c4b9a4afbe4567caeae5f8ef350a559e914bd8f291e9c0f1f607e5beaabb |
| pbm_heldout | 6ad41c643c6177449a8d02273e2e74d50d50c7681246fae8766f239142bb42b7 |
| pdz_heldout | 44fff991d2f8dc179696cba17e16c68d310531ca94997453dbd84ae04502b23d |

Provenance: [random](https://drive.google.com/file/d/1zVoKEGhESFNVjz73b4RCfeUi_uP789GT/view), [PBM-heldout](https://drive.google.com/file/d/1ti-dnA_IfX29JVt75SOUtiNN7Y3IYogo/view), [PDZ-heldout](https://drive.google.com/file/d/1JXqZiv3wsLLFs43VZmUNT2QCkSm-BHyD/view).

Each setting has five outer test folds. Inner validation samples 10% of the remaining records, not 10% of PDZ/PBM groups. Outer held-out groups are isolated from both training and validation.
