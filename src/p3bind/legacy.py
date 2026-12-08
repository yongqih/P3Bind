"""Design-ensemble architecture and inference helpers.

The architecture is kept checkpoint-compatible with the Colab training
workflow used for the manuscript's design-oriented ensemble.
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# Amino acid vocabulary
# =========================
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INT = {aa: i for i, aa in enumerate(AA_ORDER)}
PAD_IDX = len(AA_ORDER)
VOCAB_SIZE = len(AA_ORDER)
MAX_PDZ_LEN = 100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_valid_aa_sequence(seq: str) -> bool:
    seq = str(seq).upper()
    return set(seq).issubset(set(AA_ORDER))


# =========================
# Legacy design compatibility matrix; preserve for released checkpoint inference.
# This is NOT the canonical MJ contact-energy table. See
# README.md for the original ensemble and its scope.
# =========================
COMPATIBILITY_RAW = np.array(
    [
        [-43, -4, 0, 1, 2, 14, 33, 8, 20, 12, 5, 3, 17, 0, 6, -4, 3, -9, 6, 23],
        [
            2,
            -31,
            -30,
            -22,
            -15,
            -14,
            -2,
            3,
            3,
            22,
            11,
            41,
            11,
            11,
            6,
            16,
            -2,
            4,
            -5,
            -14,
        ],
        [
            -2,
            -28,
            -42,
            -30,
            -30,
            -22,
            -9,
            -20,
            -8,
            18,
            11,
            36,
            27,
            23,
            12,
            22,
            12,
            11,
            3,
            -6,
        ],
        [
            -7,
            -19,
            -34,
            -43,
            -29,
            -25,
            -13,
            -18,
            -1,
            18,
            4,
            41,
            19,
            25,
            -6,
            26,
            24,
            23,
            6,
            10,
        ],
        [
            -4,
            -6,
            -26,
            -26,
            -56,
            -28,
            -24,
            -19,
            -5,
            14,
            11,
            21,
            11,
            23,
            -1,
            29,
            14,
            3,
            3,
            40,
        ],
        [
            28,
            -13,
            -13,
            -30,
            -35,
            -57,
            -51,
            -49,
            -13,
            6,
            -18,
            39,
            30,
            13,
            13,
            26,
            46,
            19,
            -5,
            -10,
        ],
        [
            22,
            20,
            -16,
            -14,
            -12,
            -29,
            -83,
            -34,
            -30,
            -5,
            -39,
            41,
            18,
            5,
            1,
            21,
            49,
            20,
            -30,
            37,
        ],
        [
            20,
            3,
            -26,
            -16,
            -27,
            -34,
            -41,
            -44,
            -15,
            6,
            -14,
            31,
            21,
            22,
            -8,
            22,
            23,
            8,
            -10,
            0,
        ],
        [18, 1, 2, -4, -16, -23, -22, -16, -46, 22, 1, -9, 0, 2, 8, 2, 18, 7, -10, -1],
        [8, 7, 8, 7, 16, 12, -2, -6, 16, 40, 57, -44, -54, 1, 0, 5, 4, 4, 18, 31],
        [4, 3, 3, -1, 9, -11, -17, -7, 5, 67, 26, -33, -45, 14, 2, 7, 11, 11, -5, 14],
        [
            5,
            33,
            32,
            31,
            12,
            24,
            38,
            33,
            -7,
            -51,
            -33,
            7,
            25,
            -25,
            0,
            -25,
            -13,
            8,
            9,
            35,
        ],
        [12, 6, 7, 7, 9, 25, 20, 19, 0, -60, -43, 29, 30, 3, 9, -8, -10, 26, -9, 55],
        [
            3,
            17,
            27,
            23,
            29,
            10,
            17,
            13,
            -4,
            1,
            8,
            -31,
            -0,
            -26,
            -12,
            -11,
            -13,
            -0,
            7,
            34,
        ],
        [5, 3, 3, -16, -13, 10, -15, 3, 10, -1, 4, 5, 12, -1, -13, -1, -4, 8, -11, 15],
        [-2, 12, 22, 18, 24, 22, 26, 27, -2, 3, 5, -26, -16, -6, -3, -16, -7, -0, 1, 6],
        [
            1,
            4,
            14,
            25,
            24,
            31,
            32,
            30,
            14,
            5,
            15,
            -11,
            -16,
            -15,
            -12,
            -13,
            -24,
            -12,
            4,
            23,
        ],
        [
            -12,
            -8,
            -2,
            13,
            4,
            -1,
            12,
            -1,
            13,
            10,
            11,
            20,
            35,
            -5,
            15,
            5,
            8,
            -50,
            -2,
            -39,
        ],
        [
            8,
            -9,
            2,
            7,
            -2,
            -23,
            -43,
            -22,
            -18,
            17,
            -7,
            21,
            -1,
            13,
            -10,
            5,
            13,
            -4,
            -10,
            -10,
        ],
        [
            16,
            2,
            6,
            0,
            -9,
            -3,
            52,
            -10,
            -31,
            48,
            23,
            47,
            62,
            60,
            17,
            34,
            35,
            11,
            -5,
            -254,
        ],
    ],
    dtype=np.float32,
)

mj_mean, mj_std = COMPATIBILITY_RAW.mean(), COMPATIBILITY_RAW.std()
COMPATIBILITY_NORMALIZED = -1 * (COMPATIBILITY_RAW - mj_mean) / mj_std
COMPATIBILITY_TENSOR = torch.tensor(COMPATIBILITY_NORMALIZED, dtype=torch.float32)


# =========================
# Encoding functions
# =========================
def encode_single_pdz(seq, device=DEVICE, max_len=MAX_PDZ_LEN):
    seq = str(seq).upper()
    idx = [AA_TO_INT.get(aa, PAD_IDX) for aa in seq]
    idx = idx[:max_len]
    idx = idx + [PAD_IDX] * max(0, max_len - len(idx))
    return torch.tensor(idx, dtype=torch.long).unsqueeze(0).to(device)


def encode_pdz_batch(seqs, device=DEVICE, max_len=MAX_PDZ_LEN):
    encoded = []
    for seq in seqs:
        seq = str(seq).upper()
        idx = [AA_TO_INT.get(aa, PAD_IDX) for aa in seq]
        idx = idx[:max_len]
        idx = idx + [PAD_IDX] * max(0, max_len - len(idx))
        encoded.append(idx)
    return torch.tensor(encoded, dtype=torch.long).to(device)


def encode_pbm6(seq, device=DEVICE):
    seq = str(seq).upper()[-6:]
    if len(seq) != 6:
        raise ValueError(f"PBM input must contain at least 6 amino acids. Got: {seq}")
    idx = [AA_TO_INT.get(aa, PAD_IDX) for aa in seq]
    return torch.tensor(idx, dtype=torch.long).unsqueeze(0).to(device)


# =========================
# Model architecture
# =========================
class InteractionAwareModel(nn.Module):
    def __init__(self, emb_dim=64, compatibility_matrix=None, dropout=0.2):
        super().__init__()
        if compatibility_matrix is not None:
            matrix = torch.as_tensor(compatibility_matrix, dtype=torch.float32).clone()
            if matrix.shape != (20, 20) or not torch.isfinite(matrix).all():
                raise ValueError(
                    "A finite 20 by 20 design compatibility matrix is required"
                )
            self.register_buffer("compatibility_matrix", matrix)

        self.embedding = nn.Embedding(VOCAB_SIZE + 1, emb_dim, padding_idx=PAD_IDX)

        # Trainable fusion weights
        self.w_learned = nn.Parameter(torch.tensor(1.5))
        self.w_mj = nn.Parameter(torch.tensor(0.5))

        self.pdz_cnn = nn.Sequential(
            nn.Conv1d(emb_dim, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.pep_cnn = nn.Sequential(
            nn.Conv1d(emb_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.interaction_conv2d = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=(5, 3), padding=(2, 1)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((1, 1)),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, pdz, pep):
        # pdz: [B, L_pdz], pep: [B, 6]

        pdz_emb = self.embedding(pdz).permute(0, 2, 1)
        pep_emb = self.embedding(pep).permute(0, 2, 1)

        pdz_feat = self.pdz_cnn(pdz_emb)  # [B, 32, L]
        pep_feat = self.pep_cnn(pep_emb)  # [B, 32, 6]

        learned_map = torch.bmm(pdz_feat.permute(0, 2, 1), pep_feat)
        learned_map = learned_map / (pdz_feat.shape[1] ** 0.5)

        # Historical compatibility channel
        pdz_onehot = F.one_hot(pdz, VOCAB_SIZE + 1)[:, :, :VOCAB_SIZE].float()
        pep_onehot = F.one_hot(pep, VOCAB_SIZE + 1)[:, :, :VOCAB_SIZE].float()

        mj_tensor = getattr(self, "compatibility_matrix", COMPATIBILITY_TENSOR).to(
            pdz.device
        )
        mj_transformed = torch.matmul(pdz_onehot, mj_tensor)
        mj_map = torch.matmul(mj_transformed, pep_onehot.permute(0, 2, 1))

        interaction_image = torch.stack(
            [self.w_learned * learned_map, self.w_mj * mj_map], dim=1
        )

        out = self.interaction_conv2d(interaction_image)
        pred = self.fc(out)

        return pred, learned_map, mj_map


# =========================
# Model loading and prediction helpers
# =========================
def load_design_ensemble_models(
    model_class=InteractionAwareModel,
    model_dir=Path(__file__).parent / "weights" / "legacy",
    device=DEVICE,
):
    model_dir = Path(model_dir)
    device = torch.device(device)

    model_files = sorted(list(model_dir.glob("best_model_fold_*_design_m.pth")))
    if len(model_files) == 0:
        # fallback: accept any .pth or .pt files
        model_files = sorted(
            list(model_dir.glob("*.pth")) + list(model_dir.glob("*.pt"))
        )

    if len(model_files) == 0:
        raise FileNotFoundError(
            f"No model checkpoints found in {model_dir}. "
            "Expected files like best_model_fold_0_design_m.pth, or any .pth/.pt files."
        )

    models = []
    for path in model_files:
        model = model_class().to(device)
        state = torch.load(path, map_location=device, weights_only=True)

        # The original release saved raw model.state_dict(), but this also handles wrapped checkpoints.
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        elif isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]

        # Remove common prefixes if present.
        cleaned_state = {}
        for k, v in state.items():
            new_k = k
            if new_k.startswith("module."):
                new_k = new_k[len("module.") :]
            if new_k.startswith("model."):
                new_k = new_k[len("model.") :]
            cleaned_state[new_k] = v

        model.load_state_dict(cleaned_state, strict=True)
        model.eval()
        models.append(model)

    return models, model_files


def model_device(model, fallback=DEVICE):
    """Return the device holding a model's parameters."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device(fallback)
