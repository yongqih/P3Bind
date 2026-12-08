"""P3Bind: PDZ-PBM affinity prediction and motif design utilities."""

from .model import (
    InteractionAwareModel,
    load_design_ensemble_models,
    predict_pKd_ensemble,
    predict_pKd_batch,
    predict_pKd_single_model,
    encode_single_pdz,
    encode_pdz_batch,
    encode_pbm6,
)

__version__ = "1.0.0"

from .core import (
    load_models,
    predict_pair,
    batch_predict,
    specificity_profile,
    mutation_scan,
)
