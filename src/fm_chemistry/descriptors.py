"""Physicochemical descriptors computed with RDKit."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from fm_chemistry.molecules import MolLike, to_mols

#: Every descriptor RDKit exposes, by name (about 200 of them).
ALL_DESCRIPTORS: dict[str, Callable[[Chem.Mol], float]] = dict(Descriptors.descList)

#: A compact, interpretable set: size, lipophilicity, polarity, flexibility, rings.
DEFAULT_DESCRIPTORS: tuple[str, ...] = (
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "NumAromaticRings",
    "FractionCSP3",
    "HeavyAtomCount",
)


def compute_descriptors(
    mols: Iterable[MolLike], names: Sequence[str] | None = None
) -> pd.DataFrame:
    """Compute descriptors for each molecule, one row per molecule.

    Args:
        mols: SMILES strings or RDKit molecules.
        names: descriptor names from :data:`ALL_DESCRIPTORS`; defaults to
            :data:`DEFAULT_DESCRIPTORS`. Pass ``list(ALL_DESCRIPTORS)`` for all.

    Raises:
        KeyError: if a requested descriptor does not exist.
        InvalidSmilesError: if a SMILES cannot be parsed.
    """
    selected = list(DEFAULT_DESCRIPTORS if names is None else names)
    unknown = [n for n in selected if n not in ALL_DESCRIPTORS]
    if unknown:
        raise KeyError(f"Unknown RDKit descriptor(s): {unknown}")
    functions = [ALL_DESCRIPTORS[n] for n in selected]
    rows = [[float(fn(mol)) for fn in functions] for mol in to_mols(mols)]
    return pd.DataFrame(rows, columns=selected, dtype=float)
