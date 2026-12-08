"""Prediction with the released full-data and original selection ensembles."""

import hashlib, json
from pathlib import Path
import torch
import numpy as np
from .legacy import (
    AA_ORDER,
    AA_TO_INT,
    PAD_IDX,
    DEVICE,
    InteractionAwareModel,
    encode_pbm6,
    model_device,
)

WEIGHTS = Path(__file__).parent / "weights"


def width_for(models):
    flags = {isinstance(model, InteractionAwareModel) for model in models}
    if len(flags) != 1:
        raise ValueError("Supply one nonempty ensemble")
    return 100 if True in flags else None


def output(pred):
    return pred[0] if isinstance(pred, tuple) else pred


def encode_pdz_batch(seqs, device=DEVICE, max_len=None):
    seqs = [str(s).strip().upper() for s in seqs]
    if not seqs or any(not seq or set(seq) - set(AA_ORDER) for seq in seqs):
        raise ValueError("Expected canonical, nonempty PDZ sequences")
    width = max_len if max_len is not None else max(map(len, seqs))
    return torch.tensor(
        [
            [AA_TO_INT[a] for a in seq[:width]] + [PAD_IDX] * max(0, width - len(seq))
            for seq in seqs
        ],
        dtype=torch.long,
        device=device,
    )


def encode_single_pdz(seq, device=DEVICE, max_len=None):
    return encode_pdz_batch([seq], device=device, max_len=max_len)


def load_design_ensemble_models(model_class=None, model_dir=None, device=DEVICE):
    """Load the five full-data members by default. Pass model_dir="legacy" for historical selection."""
    from .networks import build_model, contact_matrix

    if model_dir is None:
        model_dir = "legacy" if model_class is InteractionAwareModel else "full"
    path = (
        WEIGHTS / str(model_dir)
        if str(model_dir) in ("full", "legacy")
        else Path(model_dir)
    )
    legacy = (
        path.resolve() == (WEIGHTS / "legacy").resolve()
        or model_class is InteractionAwareModel
        or bool(list(path.glob("best_model_fold_*_design_m.pth")))
    )
    expected = sorted(path.glob("*.pth" if legacy else "*.pt"))
    if len(expected) != 5:
        raise ValueError(f"Expected five model files in {path}")
    if path.resolve() in [(WEIGHTS / k).resolve() for k in ("full", "legacy")]:
        digests = json.loads((path / "sha256.json").read_text())
        if any(
            hashlib.sha256(f.read_bytes()).hexdigest() != digests.get(f.name)
            for f in expected
        ):
            raise ValueError("Model checksum mismatch")
    if legacy:
        from .legacy import load_design_ensemble_models as original

        return original(model_dir=path, device=device)
    models = []
    for file in expected:
        model = build_model("interaction_map_mj")
        state = torch.load(file, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        if model.padding_aware_version.item() != 1 or not torch.equal(
            model.mj_matrix, contact_matrix()
        ):
            raise ValueError("Incompatible model version or contact matrix")
        models.append(model.to(device).eval())
    return models, expected


def predict_pKd_single_model(
    model,
    pdz_sequence,
    pbm_or_peptide,
    device=DEVICE,
    return_maps=False,
):
    model.eval()
    device = model_device(model, fallback=device)

    pbm6 = str(pbm_or_peptide).upper()[-6:]
    pdz_sequence = str(pdz_sequence).upper()

    if len(pbm6) != 6:
        raise ValueError(
            f"PBM input must contain at least 6 amino acids. Got: {pbm_or_peptide}"
        )

    invalid_pdz = set(pdz_sequence) - set(AA_ORDER)
    invalid_pbm = set(pbm6) - set(AA_ORDER)

    if len(invalid_pdz) > 0:
        raise ValueError(f"PDZ sequence contains invalid amino acids: {invalid_pdz}")

    if len(invalid_pbm) > 0:
        raise ValueError(f"PBM sequence contains invalid amino acids: {invalid_pbm}")

    pdz_t = encode_single_pdz(pdz_sequence, device=device, max_len=width_for([model]))
    pbm_t = encode_pbm6(pbm6, device=device)

    with torch.no_grad():
        value = model(pdz_t, pbm_t)
        if isinstance(value, tuple):
            pred, learned_map, mj_map = value
        else:
            pred = value
            if return_maps:
                raise ValueError(
                    "Raw interaction maps are available only for the legacy ensemble."
                )

    result = {
        "pdz_sequence": pdz_sequence,
        "input_sequence": str(pbm_or_peptide).upper(),
        "pbm6_used": pbm6,
        "predicted_pKd": float(pred.item()),
    }

    if return_maps:
        result["learned_map"] = learned_map.detach().cpu().numpy()[0]
        result["mj_map"] = mj_map.detach().cpu().numpy()[0]

    return result


def predict_pKd_ensemble(
    pdz_sequence,
    pbm_or_peptide,
    models=None,
    model_class=None,
    model_dir=None,
    device=DEVICE,
    return_individual=False,
):
    if models is None:
        models, model_files = load_design_ensemble_models(
            model_class=model_class,
            model_dir=model_dir,
            device=device,
        )
    else:
        model_files = None

    if not models:
        raise ValueError(
            "At least one trained model is required for ensemble prediction."
        )

    device = model_device(models[0], fallback=device)

    pbm6 = str(pbm_or_peptide).upper()[-6:]
    pdz_sequence = str(pdz_sequence).upper()

    if len(pbm6) != 6:
        raise ValueError(
            f"PBM input must contain at least 6 amino acids. Got: {pbm_or_peptide}"
        )

    invalid_pdz = set(pdz_sequence) - set(AA_ORDER)
    invalid_pbm = set(pbm6) - set(AA_ORDER)

    if len(invalid_pdz) > 0:
        raise ValueError(f"PDZ sequence contains invalid amino acids: {invalid_pdz}")

    if len(invalid_pbm) > 0:
        raise ValueError(f"PBM sequence contains invalid amino acids: {invalid_pbm}")

    individual_preds = []
    for model in models:
        res = predict_pKd_single_model(
            model=model,
            pdz_sequence=pdz_sequence,
            pbm_or_peptide=pbm6,
            device=device,
            return_maps=False,
        )
        individual_preds.append(res["predicted_pKd"])

    pred_mean = float(np.mean(individual_preds))
    pred_std = (
        float(np.std(individual_preds, ddof=1)) if len(individual_preds) > 1 else 0.0
    )

    result = {
        "pdz_sequence": pdz_sequence,
        "input_sequence": str(pbm_or_peptide).upper(),
        "pbm6_used": pbm6,
        "predicted_pKd_mean": pred_mean,
        "predicted_pKd_std": pred_std,
        "n_models": len(models),
    }

    if return_individual:
        result["individual_predictions"] = individual_preds

    return result


def predict_pKd_batch(
    pdz_sequences,
    pbm_sequences,
    models,
    batch_size=512,
    device=None,
):
    """Vectorized ensemble prediction for aligned PDZ/PBM sequence pairs."""
    pdz_sequences = [str(seq).strip().upper() for seq in pdz_sequences]
    pbm6_sequences = [str(seq).strip().upper()[-6:] for seq in pbm_sequences]
    if len(pdz_sequences) != len(pbm6_sequences):
        raise ValueError("pdz_sequences and pbm_sequences must have the same length.")
    if not models:
        raise ValueError("At least one trained model is required for batch prediction.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if not pdz_sequences:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    invalid_pdz = [
        i for i, seq in enumerate(pdz_sequences) if not seq or set(seq) - set(AA_ORDER)
    ]
    invalid_pbm = [
        i
        for i, seq in enumerate(pbm6_sequences)
        if len(seq) != 6 or set(seq) - set(AA_ORDER)
    ]
    if invalid_pdz:
        raise ValueError(f"Invalid PDZ sequences at row indices: {invalid_pdz[:10]}")
    if invalid_pbm:
        raise ValueError(f"Invalid PBM sequences at row indices: {invalid_pbm[:10]}")

    if device is None:
        device = model_device(models[0])
    device = torch.device(device)
    model_predictions = [[] for _ in models]

    for start in range(0, len(pdz_sequences), batch_size):
        stop = min(start + batch_size, len(pdz_sequences))
        pdz_t = encode_pdz_batch(
            pdz_sequences[start:stop], device=device, max_len=width_for(models)
        )
        pbm_t = torch.cat(
            [encode_pbm6(seq, device=device) for seq in pbm6_sequences[start:stop]],
            dim=0,
        )
        for model_index, model in enumerate(models):
            model.eval()
            with torch.no_grad():
                pred = output(model(pdz_t, pbm_t))
            model_predictions[model_index].extend(
                pred.detach().cpu().reshape(-1).tolist()
            )

    pred_array = np.asarray(model_predictions, dtype=float)
    means = pred_array.mean(axis=0)
    stds = (
        pred_array.std(axis=0, ddof=1)
        if pred_array.shape[0] > 1
        else np.zeros(pred_array.shape[1], dtype=float)
    )
    return means, stds


def score_sequence_with_ensemble(
    seq,
    target_t,
    bg_t,
    models,
    alpha=1.0,
    device=DEVICE,
):
    if not models:
        raise ValueError("At least one trained model is required for ensemble scoring.")
    device = target_t.device
    seq_t = encode_pbm6(seq, device=device)

    # Score target and background together, as in the LAP2 analysis.
    width = max(target_t.size(1), bg_t.size(1))
    x = torch.cat(
        [
            torch.nn.functional.pad(t, (0, width - t.size(1)), value=PAD_IDX)
            for t in (target_t, bg_t)
        ]
    )
    with torch.inference_mode():
        scores = (
            torch.stack(
                [output(m(x, seq_t.expand(len(x), -1))).reshape(-1) for m in models]
            )
            .cpu()
            .numpy()
        )
    target_scores = scores[:, 0]
    background_scores = scores[:, 1:].mean(axis=1)
    target_mean = float(np.mean(target_scores))
    target_std = float(np.std(target_scores, ddof=1)) if len(target_scores) > 1 else 0.0

    background_mean = float(np.mean(background_scores))
    background_std = (
        float(np.std(background_scores, ddof=1)) if len(background_scores) > 1 else 0.0
    )

    specificity_score = target_mean - alpha * background_mean

    return {
        "pbm6": str(seq).upper()[-6:],
        "target_pKd_mean": target_mean,
        "target_pKd_std": target_std,
        "background_pKd_mean": background_mean,
        "background_pKd_std": background_std,
        "specificity_score": float(specificity_score),
    }
