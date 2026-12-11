"""Tanimoto similarity and nearest-neighbour search over a molecule library."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from rdkit import DataStructs

from fm_chemistry.fingerprints import morgan_bitvects
from fm_chemistry.molecules import MolLike, canonicalize


def tanimoto_matrix(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Pairwise Tanimoto similarity between rows of two binary matrices.

    ``T(x, y) = |x AND y| / |x OR y|``. Pairs where both vectors are empty get 0.
    Works on any fingerprint matrix, not only Morgan, so it also serves
    binarised learned embeddings.
    """
    a_bin = np.asarray(a) > 0
    b_bin = a_bin if b is None else np.asarray(b) > 0
    if a_bin.ndim != 2 or b_bin.ndim != 2 or a_bin.shape[1] != b_bin.shape[1]:
        raise ValueError(
            f"Expected two 2-D arrays of equal width, got {a_bin.shape} and {b_bin.shape}"
        )
    a_f = a_bin.astype(np.float64)
    b_f = b_bin.astype(np.float64)
    intersection = a_f @ b_f.T
    union = a_f.sum(axis=1)[:, None] + b_f.sum(axis=1)[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, intersection / union, 0.0)
    return sim


@dataclass(frozen=True)
class SimilarityHit:
    """One search result."""

    index: int
    smiles: str
    similarity: float
    label: str | None = None


class SimilarityIndex:
    """In-memory Tanimoto search over Morgan fingerprints.

    Uses RDKit's ``BulkTanimotoSimilarity`` (C++), which handles tens of
    thousands of molecules per query in milliseconds. For millions of
    molecules, swap in an approximate index (see ROADMAP).

    >>> index = SimilarityIndex(["CCO", "CCCO", "c1ccccc1"])
    >>> index.query("CCO", k=1)[0].similarity
    1.0
    """

    def __init__(
        self,
        smiles: Sequence[MolLike],
        labels: Sequence[str] | None = None,
        radius: int = 2,
        n_bits: int = 2048,
    ) -> None:
        if labels is not None and len(labels) != len(smiles):
            raise ValueError("labels must have the same length as smiles")
        self.radius = radius
        self.n_bits = n_bits
        self.smiles = [canonicalize(s) for s in smiles]
        self.labels = list(labels) if labels is not None else None
        self._fps = morgan_bitvects(self.smiles, radius=radius, n_bits=n_bits)

    def __len__(self) -> int:
        return len(self.smiles)

    def similarities(self, query: MolLike) -> np.ndarray:
        """Tanimoto similarity of ``query`` to every molecule in the index."""
        (fp,) = morgan_bitvects([query], radius=self.radius, n_bits=self.n_bits)
        return np.asarray(DataStructs.BulkTanimotoSimilarity(fp, self._fps), dtype=np.float64)

    def query(self, query: MolLike, k: int = 5, threshold: float = 0.0) -> list[SimilarityHit]:
        """Return up to ``k`` most similar molecules with similarity >= ``threshold``.

        Ties are broken by library order, so results are deterministic.
        """
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        sims = self.similarities(query)
        order = np.argsort(-sims, kind="stable")[:k]
        return [
            SimilarityHit(
                index=int(i),
                smiles=self.smiles[i],
                similarity=float(sims[i]),
                label=self.labels[i] if self.labels is not None else None,
            )
            for i in order
            if sims[i] >= threshold
        ]
