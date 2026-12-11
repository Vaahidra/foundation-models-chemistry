"""Morgan (ECFP-like) fingerprints built on RDKit's ``rdFingerprintGenerator`` API.

The legacy ``AllChem.GetMorganFingerprintAsBitVect`` family is deprecated; the
generator API is faster, configurable and returns NumPy arrays directly.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

from fm_chemistry.molecules import MolLike, to_mol, to_mols


@lru_cache(maxsize=32)
def morgan_generator(
    radius: int = 2, n_bits: int = 2048, include_chirality: bool = False
) -> rdFingerprintGenerator.FingerprintGenerator64:
    """Return a cached Morgan generator (radius 2 is ECFP4, radius 3 is ECFP6)."""
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    if n_bits <= 0:
        raise ValueError(f"n_bits must be > 0, got {n_bits}")
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=include_chirality
    )


def morgan_fingerprint(
    mol: MolLike,
    radius: int = 2,
    n_bits: int = 2048,
    counts: bool = False,
    include_chirality: bool = False,
) -> np.ndarray:
    """Fingerprint a single molecule as a 1-D array of length ``n_bits``.

    Bit vectors are ``uint8`` (0/1); count vectors are ``uint32``.
    """
    generator = morgan_generator(radius, n_bits, include_chirality)
    m = to_mol(mol)
    if counts:
        return generator.GetCountFingerprintAsNumPy(m)
    return generator.GetFingerprintAsNumPy(m)


def morgan_fingerprints(
    mols: Iterable[MolLike],
    radius: int = 2,
    n_bits: int = 2048,
    counts: bool = False,
    include_chirality: bool = False,
) -> np.ndarray:
    """Fingerprint a batch of molecules as an ``(n_molecules, n_bits)`` matrix."""
    rows = [morgan_fingerprint(m, radius, n_bits, counts, include_chirality) for m in to_mols(mols)]
    dtype = np.uint32 if counts else np.uint8
    if not rows:
        return np.zeros((0, n_bits), dtype=dtype)
    return np.vstack(rows).astype(dtype, copy=False)


def morgan_bitvects(
    mols: Iterable[MolLike],
    radius: int = 2,
    n_bits: int = 2048,
    include_chirality: bool = False,
) -> list[DataStructs.ExplicitBitVect]:
    """Return RDKit bit vectors, the fastest input for RDKit's bulk Tanimoto."""
    generator = morgan_generator(radius, n_bits, include_chirality)
    return [generator.GetFingerprint(m) for m in to_mols(mols)]
