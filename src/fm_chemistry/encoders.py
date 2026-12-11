"""A single interface for every molecular representation.

Fingerprints, descriptors and foundation-model embeddings all reduce to
``SMILES -> (n_molecules, dim) float matrix``. Code written against
:class:`MolecularEncoder` (similarity, projection, baselines, benchmarks)
works unchanged when a fingerprint is swapped for ChemBERTa or MolFormer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from fm_chemistry.descriptors import DEFAULT_DESCRIPTORS, compute_descriptors
from fm_chemistry.fingerprints import morgan_fingerprints
from fm_chemistry.molecules import canonicalize, to_mols


@runtime_checkable
class MolecularEncoder(Protocol):
    """Anything that turns SMILES into a fixed-width numeric matrix."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def encode(self, smiles: Sequence[str]) -> np.ndarray:
        """Return a ``(len(smiles), dim)`` float32 matrix."""
        ...


@dataclass(frozen=True)
class FingerprintEncoder:
    """Morgan fingerprint encoder (ECFP4 by default)."""

    radius: int = 2
    n_bits: int = 2048
    counts: bool = False

    @property
    def name(self) -> str:
        kind = "count" if self.counts else "bit"
        return f"morgan_r{self.radius}_{self.n_bits}_{kind}"

    @property
    def dim(self) -> int:
        return self.n_bits

    def encode(self, smiles: Sequence[str]) -> np.ndarray:
        fps = morgan_fingerprints(smiles, self.radius, self.n_bits, counts=self.counts)
        return fps.astype(np.float32)


@dataclass(frozen=True)
class DescriptorEncoder:
    """RDKit physicochemical descriptor encoder."""

    names: tuple[str, ...] = DEFAULT_DESCRIPTORS

    @property
    def name(self) -> str:
        return f"rdkit_descriptors_{len(self.names)}"

    @property
    def dim(self) -> int:
        return len(self.names)

    def encode(self, smiles: Sequence[str]) -> np.ndarray:
        return compute_descriptors(smiles, self.names).to_numpy(dtype=np.float32)


#: Known chemistry foundation models on the Hugging Face Hub.
#: ``dim`` is the model's hidden size, declared up front so that reading
#: ``encoder.dim`` (or an ``isinstance`` check, which reads it on Python 3.11)
#: never triggers a download. It is verified against the config on load.
PRETRAINED_PRESETS: dict[str, dict[str, Any]] = {
    "chemberta": {
        "model_id": "seyonec/ChemBERTa-zinc-base-v1",
        "dim": 768,
        "trust_remote_code": False,
    },
    "chemberta-77m-mlm": {
        "model_id": "DeepChem/ChemBERTa-77M-MLM",
        "dim": 384,
        "trust_remote_code": False,
    },
    "molformer": {
        "model_id": "ibm/MoLFormer-XL-both-10pct",
        "dim": 768,
        "trust_remote_code": True,
    },
}


class HuggingFaceEncoder:
    """Adapter for transformer chemistry models (ChemBERTa, MolFormer).

    Embeddings are the attention-masked mean of the last hidden state.
    ``transformers``/``torch`` are imported and weights downloaded only on the
    first :meth:`encode` call, so constructing the object is free and the
    core package never requires the ``fm`` extra.

    Install with ``uv sync --extra fm``. ``trust_remote_code`` must be enabled
    explicitly for models that ship custom code (MolFormer); review that code
    before enabling it.
    """

    def __init__(
        self,
        model_id: str,
        *,
        dim: int | None = None,
        batch_size: int = 32,
        max_length: int = 256,
        device: str | None = None,
        trust_remote_code: bool = False,
        canonicalize_input: bool = True,
    ) -> None:
        self.model_id = model_id
        self._dim = dim
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self.trust_remote_code = trust_remote_code
        self.canonicalize_input = canonicalize_input
        self._tokenizer: Any = None
        self._model: Any = None

    @classmethod
    def from_preset(cls, preset: str, **kwargs: Any) -> HuggingFaceEncoder:
        """Build from a short name in :data:`PRETRAINED_PRESETS`."""
        if preset not in PRETRAINED_PRESETS:
            raise KeyError(f"Unknown preset {preset!r}; choose from {sorted(PRETRAINED_PRESETS)}")
        config = {**PRETRAINED_PRESETS[preset], **kwargs}
        return cls(config.pop("model_id"), **config)

    @property
    def name(self) -> str:
        return f"hf:{self.model_id}"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def dim(self) -> int:
        """Embedding width. Loads the model only if it was not declared."""
        if self._dim is None:
            self._load()
        if self._dim is None:  # pragma: no cover - _load always sets it
            raise RuntimeError("Model loaded without a hidden size")
        return self._dim

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch  # optional 'fm' extra, imported lazily
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Foundation-model encoders need the optional 'fm' extra: uv sync --extra fm"
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=self.trust_remote_code
        )
        model = AutoModel.from_pretrained(self.model_id, trust_remote_code=self.trust_remote_code)
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        hidden_size = int(model.config.hidden_size)
        if self._dim is not None and self._dim != hidden_size:
            raise ValueError(
                f"{self.model_id} has hidden size {hidden_size}, but dim={self._dim} was declared"
            )
        self._dim = hidden_size
        self._model = model.to(self.device).eval()

    def encode(self, smiles: Sequence[str]) -> np.ndarray:
        to_mols(smiles)  # validate everything before spending GPU time
        inputs = [canonicalize(s) for s in smiles] if self.canonicalize_input else list(smiles)
        self._load()
        import torch

        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(inputs), self.batch_size):
                batch = inputs[start : start + self.batch_size]
                tokens = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self._model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                chunks.append(pooled.float().cpu().numpy())
        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack(chunks).astype(np.float32)
