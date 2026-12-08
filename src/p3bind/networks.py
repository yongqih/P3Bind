"""Masked convolutions for full-length PDZ inputs."""

from pathlib import Path
import torch
import pandas as pd
from torch import nn
from torch.nn import functional as F
from .model import AA_ORDER, PAD_IDX


def contact_matrix():
    table = pd.read_csv(
        Path(__file__).parent / "data/mj1996_normalized.csv", index_col=0
    )
    order = list(AA_ORDER) + ["PAD"]
    if list(table.columns) != order or list(table.index) != order:
        raise ValueError("Inconsistent residue order")
    return torch.tensor(table.to_numpy(), dtype=torch.float32)


class CNNConcatModel(nn.Module):
    def __init__(self, embed_dim=32, dropout=0.25):
        super().__init__()
        self.embedding = nn.Embedding(21, embed_dim, padding_idx=PAD_IDX)
        self.pdz_cnn = nn.Sequential(
            nn.Conv1d(embed_dim, 64, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Conv1d(64, 64, 5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.AdaptiveMaxPool1d(1),
        )
        self.pbm_mlp = nn.Sequential(
            nn.Linear(6 * embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.regressor = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, pdz, pbm):
        pdz_feature = self.pdz_cnn(self.embedding(pdz).transpose(1, 2)).squeeze(-1)
        pbm_feature = self.pbm_mlp(self.embedding(pbm).flatten(1))
        return self.regressor(torch.cat([pdz_feature, pbm_feature], 1)).squeeze(-1)


class InteractionMapModel(nn.Module):
    def __init__(self, use_mj=False, embed_dim=32, hidden_dim=64, dropout=0.25):
        super().__init__()
        self.use_mj = use_mj
        self.embedding = nn.Embedding(21, embed_dim, padding_idx=PAD_IDX)
        self.pdz_proj, self.pbm_proj = (
            nn.Linear(embed_dim, hidden_dim),
            nn.Linear(embed_dim, hidden_dim),
        )
        if use_mj:
            self.register_buffer("mj_matrix", contact_matrix())
        channels = 2 if use_mj else 1
        self.map_cnn = nn.Sequential(
            nn.Conv2d(channels, 32, (5, 3), padding=(2, 1)),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, (5, 3), padding=(2, 1)),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.AdaptiveMaxPool2d((1, 1)),
        )
        self.pdz_cnn = nn.Sequential(
            nn.Conv1d(embed_dim, 64, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.AdaptiveMaxPool1d(1),
        )
        self.pbm_mlp = nn.Sequential(
            nn.Linear(6 * embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.regressor = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, pdz, pbm):
        pdz_embedding, pbm_embedding = self.embedding(pdz), self.embedding(pbm)
        learned = (
            torch.einsum(
                "blh,bmh->blm",
                self.pdz_proj(pdz_embedding),
                self.pbm_proj(pbm_embedding),
            )
            / self.pdz_proj.out_features**0.5
        )
        mask = (pdz != PAD_IDX).float().unsqueeze(-1) * (
            pbm != PAD_IDX
        ).float().unsqueeze(1)
        learned = learned * mask
        maps = [learned]
        if self.use_mj:
            maps.append(self.mj_matrix[pdz.unsqueeze(-1), pbm.unsqueeze(1)] * mask)
        map_feature = self.map_cnn(torch.stack(maps, 1)).flatten(1)
        pdz_feature = self.pdz_cnn(pdz_embedding.transpose(1, 2)).squeeze(-1)
        pbm_feature = self.pbm_mlp(pbm_embedding.flatten(1))
        return self.regressor(
            torch.cat([map_feature, pdz_feature, pbm_feature], 1)
        ).squeeze(-1)


class MaskedBatchNorm(nn.BatchNorm1d):
    def forward(self, x, mask):
        # Gather valid positions: identical statistical population regardless of
        # padding size. Native BN retains biased batch/unbiased running variance.
        positions = x.movedim(1, -1)
        valid = positions[mask[:, 0]]
        if valid.shape[0] < 2 and self.training:
            raise ValueError("BatchNorm requires at least two valid positions")
        normalized = super().forward(valid)
        result = torch.zeros_like(positions)
        result[mask[:, 0]] = normalized
        return result.movedim(-1, 1)


def replace_bn(module):
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d)):
            replacement = MaskedBatchNorm(
                child.num_features,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )
            replacement.load_state_dict(child.state_dict())
            setattr(module, name, replacement)
        else:
            replace_bn(child)


def canonical_tokens(tokens):
    if tokens.ndim != 2:
        raise ValueError("Expected batch by residue token array")
    valid = tokens.ne(PAD_IDX)
    lengths = valid.sum(1)
    if (lengths == 0).any():
        raise ValueError("Empty sequence is not allowed")
    expected = (
        torch.arange(tokens.shape[1], device=tokens.device)[None, :] < lengths[:, None]
    )
    if not torch.equal(valid, expected):
        raise ValueError("Padding must be a suffix, not internal residues")
    # Remove redundant whole-batch padding for stable kernels and efficiency;
    # per-sequence masking below is still essential for mixed-length batches.
    tokens = tokens[:, : int(lengths.max())]
    return tokens, tokens.ne(PAD_IDX).unsqueeze(1)


def masked_stack(stack, x, mask):
    x = x.masked_fill(~mask, 0)
    for layer in stack:
        if isinstance(layer, MaskedBatchNorm):
            x = layer(x, mask)
        elif isinstance(layer, (nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d)):
            # Global pooling only; padding must not compete with valid negatives.
            x = x.masked_fill(~mask, float("-inf"))
            x = layer(x)
            mask = (
                mask.flatten(2).any(-1).reshape(mask.shape[0], 1, *([1] * (x.ndim - 2)))
            )
        elif isinstance(layer, nn.MaxPool2d):
            # Include a final partial window for odd true lengths. Empty windows
            # are zeroed before the next convolution, never propagated as -inf.
            x = F.max_pool2d(
                x.masked_fill(~mask, float("-inf")),
                layer.kernel_size,
                layer.stride,
                layer.padding,
                layer.dilation,
                ceil_mode=True,
            )
            mask = F.max_pool2d(
                mask.float(),
                layer.kernel_size,
                layer.stride,
                layer.padding,
                layer.dilation,
                ceil_mode=True,
            ).bool()
        else:
            x = layer(x)
        x = x.masked_fill(~mask, 0)
    return x


def version(model):
    replace_bn(model)
    model.register_buffer("padding_aware_version", torch.tensor(1, dtype=torch.int64))


class PaddingAwareCNNConcat(CNNConcatModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        version(self)

    def forward(self, pdz, pbm):
        pdz, mask = canonical_tokens(pdz)
        if pbm.shape[1] != 6 or (pbm == PAD_IDX).any():
            raise ValueError("Six valid PBM residues required")
        p = masked_stack(
            self.pdz_cnn, self.embedding(pdz).transpose(1, 2), mask
        ).squeeze(-1)
        b = self.pbm_mlp(self.embedding(pbm).flatten(1))
        return self.regressor(torch.cat([p, b], 1)).squeeze(-1)


class PaddingAwareInteractionMap(InteractionMapModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        version(self)

    def forward(self, pdz, pbm):
        pdz, mask = canonical_tokens(pdz)
        if pbm.shape[1] != 6 or (pbm == PAD_IDX).any():
            raise ValueError("Six valid PBM residues required")
        a, b = self.embedding(pdz), self.embedding(pbm)
        pairmask = mask.unsqueeze(-1).expand(-1, 1, -1, 6)
        learned = (
            torch.einsum("blh,bmh->blm", self.pdz_proj(a), self.pbm_proj(b))
            / self.pdz_proj.out_features**0.5
        )
        maps = [learned]
        if self.use_mj:
            maps.append(self.mj_matrix[pdz.unsqueeze(-1), pbm.unsqueeze(1)])
        p = masked_stack(self.map_cnn, torch.stack(maps, 1), pairmask).flatten(1)
        a = masked_stack(self.pdz_cnn, a.transpose(1, 2), mask).squeeze(-1)
        b = self.pbm_mlp(b.flatten(1))
        return self.regressor(torch.cat([p, a, b], 1)).squeeze(-1)


def build_model(name):
    if name == "cnn_concat":
        return PaddingAwareCNNConcat()
    if name in ("interaction_map", "interaction_map_mj"):
        return PaddingAwareInteractionMap(use_mj=name == "interaction_map_mj")
    from .plm import PLM_SPECS, ProteinLMRegressor

    return ProteinLMRegressor(PLM_SPECS[name]["dimension"])
