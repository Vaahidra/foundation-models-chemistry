"""SMILES parsing, validation and canonicalization.

Every other module goes through :func:`to_mol`, so invalid input is rejected in
exactly one place, with an error that says which SMILES failed and where.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from rdkit import Chem, rdBase

MolLike = str | Chem.Mol


class InvalidSmilesError(ValueError):
    """Raised when a SMILES string cannot be parsed into a non-empty molecule."""

    def __init__(self, smiles: str, index: int | None = None) -> None:
        self.smiles = smiles
        self.index = index
        where = f" at index {index}" if index is not None else ""
        super().__init__(f"Invalid SMILES{where}: {smiles!r}")


def try_parse_smiles(smiles: str) -> Chem.Mol | None:
    """Parse a SMILES string, returning ``None`` instead of raising.

    Empty or whitespace-only strings are rejected even though RDKit would
    happily return an empty molecule for them. RDKit's own error logging is
    silenced: callers decide how to report failures.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol


def parse_smiles(smiles: str, index: int | None = None) -> Chem.Mol:
    """Parse a SMILES string or raise :class:`InvalidSmilesError`."""
    mol = try_parse_smiles(smiles)
    if mol is None:
        raise InvalidSmilesError(smiles, index)
    return mol


def to_mol(mol: MolLike, index: int | None = None) -> Chem.Mol:
    """Accept either a SMILES string or an RDKit molecule and return a molecule."""
    if isinstance(mol, Chem.Mol):
        return mol
    return parse_smiles(mol, index)


def to_mols(mols: Iterable[MolLike]) -> list[Chem.Mol]:
    """Vectorised :func:`to_mol`; the error carries the index of the first failure."""
    return [to_mol(m, i) for i, m in enumerate(mols)]


def is_valid_smiles(smiles: str) -> bool:
    """Return ``True`` if ``smiles`` parses into a non-empty molecule."""
    return try_parse_smiles(smiles) is not None


def canonicalize(smiles: MolLike, isomeric: bool = True) -> str:
    """Return RDKit's canonical SMILES, so equivalent inputs compare equal.

    >>> canonicalize("OCC") == canonicalize("C(O)C")
    True
    """
    mol = to_mol(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=isomeric, canonical=True)


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of validating a batch of SMILES."""

    canonical: list[str | None]
    invalid_indices: list[int] = field(default_factory=list)

    @property
    def n_valid(self) -> int:
        return len(self.canonical) - len(self.invalid_indices)

    @property
    def all_valid(self) -> bool:
        return not self.invalid_indices


def validate_smiles(smiles: Sequence[str], isomeric: bool = True) -> ValidationReport:
    """Canonicalize a batch, recording invalid entries instead of raising."""
    canonical: list[str | None] = []
    invalid: list[int] = []
    for i, s in enumerate(smiles):
        mol = try_parse_smiles(s)
        if mol is None:
            canonical.append(None)
            invalid.append(i)
        else:
            canonical.append(Chem.MolToSmiles(mol, isomericSmiles=isomeric))
    return ValidationReport(canonical=canonical, invalid_indices=invalid)
