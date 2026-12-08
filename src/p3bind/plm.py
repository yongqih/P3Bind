"""Standard frozen protein-language-model baselines; no learned attention pooling."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from .model import AA_ORDER


PLM_SPECS = {
    "esm2_35m": {
        "model_id": "facebook/esm2_t12_35M_UR50D",
        "revision": "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
        "dimension": 480,
        "files": [
            "config.json",
            "model.safetensors",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    },
    "prott5": {
        "model_id": "Rostlab/prot_t5_xl_half_uniref50-enc",
        "revision": "94a6abc029ae13029317b140b7424e012bf8dfbf",
        "dimension": 1024,
        "files": [
            "config.json",
            "pytorch_model.bin",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "spiece.model",
        ],
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(sequence, *, pbm=False):
    sequence = str(sequence).strip().upper()
    if not sequence or not set(sequence) <= set(AA_ORDER):
        raise ValueError("Only nonempty canonical amino-acid sequences are accepted")
    if pbm and len(sequence) < 6:
        raise ValueError("PBM must contain at least six residues")
    return sequence[-6:] if pbm else sequence


class FrozenProteinEncoder:
    """Sequence-only inference, pinned checkpoints, float32 and residue-only mean pooling."""

    def __init__(self, name, model_root, device="cpu", *, local_files_only=False):
        from huggingface_hub import snapshot_download
        from transformers import EsmModel, EsmTokenizer, T5EncoderModel, T5Tokenizer

        self.name, self.device = name, torch.device(device)
        self.spec = PLM_SPECS[name]
        self.directory = Path(model_root) / name / self.spec["revision"]
        if not all((self.directory / f).is_file() for f in self.spec["files"]):
            if local_files_only:
                raise FileNotFoundError(
                    f"Missing pretrained snapshot: {self.directory}"
                )
            snapshot_download(
                self.spec["model_id"],
                revision=self.spec["revision"],
                local_dir=self.directory,
                allow_patterns=self.spec["files"],
                max_workers=1,
            )
        if name == "esm2_35m":
            self.tokenizer = EsmTokenizer.from_pretrained(
                self.directory, local_files_only=True
            )
            self.backbone = EsmModel.from_pretrained(
                self.directory,
                local_files_only=True,
                add_pooling_layer=False,
                use_safetensors=True,
                torch_dtype=torch.float32,
                attn_implementation="eager",
            )
        else:
            self.tokenizer = T5Tokenizer.from_pretrained(
                self.directory, local_files_only=True, do_lower_case=False, legacy=True
            )
            self.backbone = T5EncoderModel.from_pretrained(
                self.directory,
                local_files_only=True,
                torch_dtype=torch.float32,
                attn_implementation="eager",
            )
        self.backbone.requires_grad_(False).to(self.device).eval()
        self.file_hashes = {f: sha256(self.directory / f) for f in self.spec["files"]}

    @torch.inference_mode()
    def encode(self, sequences, batch_size=8):
        if batch_size < 1 or not sequences:
            raise ValueError(
                "Nonempty sequences and positive extraction batch size required"
            )
        if any(canonical(s) != s for s in sequences):
            raise ValueError("Canonical full-length sequences required")
        self.backbone.eval()
        result = []
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            text = [" ".join(s) for s in batch] if self.name == "prott5" else batch
            tokens = self.tokenizer(
                text,
                padding=True,
                truncation=False,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )
            keep = (
                tokens["attention_mask"].bool() & ~tokens["special_tokens_mask"].bool()
            )
            for i, seq in enumerate(batch):
                observed = self.tokenizer.convert_ids_to_tokens(
                    tokens["input_ids"][i, keep[i]].tolist()
                )
                # ProtT5 uses one SentencePiece whitespace-prefixed token per residue.
                observed = [t.removeprefix("\u2581") for t in observed]
                if observed != list(seq):
                    raise ValueError("Protein tokenizer/residue alignment mismatch")
            hidden = self.backbone(
                input_ids=tokens["input_ids"].to(self.device),
                attention_mask=tokens["attention_mask"].to(self.device),
            ).last_hidden_state
            for i in range(len(batch)):
                result.append(hidden[i, keep[i].to(self.device)].float().mean(0).cpu())
            print(
                f"{self.name}: encoded {min(start + batch_size, len(sequences))}/{len(sequences)}",
                flush=True,
            )
        output = torch.stack(result)
        if (
            output.shape != (len(sequences), self.spec["dimension"])
            or not torch.isfinite(output).all()
        ):
            raise ValueError("Invalid or non-finite pretrained features")
        return output


class ProteinLMRegressor(nn.Module):
    """Same two projections and MLP for both PLMs; only input dimension differs."""

    def __init__(self, dimension, dropout=0.25):
        super().__init__()
        self.pdz_projection = nn.Sequential(nn.Linear(dimension, 64), nn.ReLU())
        self.pbm_projection = nn.Sequential(nn.Linear(dimension, 64), nn.ReLU())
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
        return self.regressor(
            torch.cat([self.pdz_projection(pdz), self.pbm_projection(pbm)], 1)
        ).squeeze(-1)
