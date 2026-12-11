import pytest
from rdkit import Chem

from fm_chemistry import (
    InvalidSmilesError,
    canonicalize,
    is_valid_smiles,
    parse_smiles,
    try_parse_smiles,
    validate_smiles,
)
from fm_chemistry.molecules import to_mol, to_mols


@pytest.mark.parametrize("smiles", ["CCO", "c1ccccc1", "CC#N", "O=[N+]([O-])c1ccccc1", " CCO "])
def test_valid_smiles(smiles):
    assert is_valid_smiles(smiles)
    assert parse_smiles(smiles).GetNumAtoms() > 0


@pytest.mark.parametrize("smiles", ["", "   ", "C1CC", "c1cccc1", "not-a-smiles", "C(C"])
def test_invalid_smiles(smiles):
    assert not is_valid_smiles(smiles)
    assert try_parse_smiles(smiles) is None
    with pytest.raises(InvalidSmilesError):
        parse_smiles(smiles)


def test_non_string_is_invalid():
    assert try_parse_smiles(None) is None  # type: ignore[arg-type]


def test_canonicalize_equivalent_inputs():
    assert canonicalize("OCC") == canonicalize("C(O)C") == "CCO"
    assert canonicalize("C1=CC=CC=C1") == "c1ccccc1"


def test_canonicalize_isomeric_flag():
    chiral = "C[C@H](N)C(=O)O"
    assert "@" in canonicalize(chiral)
    assert "@" not in canonicalize(chiral, isomeric=False)


def test_canonicalize_accepts_mol():
    assert canonicalize(Chem.MolFromSmiles("OCC")) == "CCO"


def test_error_reports_index():
    with pytest.raises(InvalidSmilesError) as info:
        to_mols(["CCO", "CCC", "C1CC"])
    assert info.value.index == 2
    assert info.value.smiles == "C1CC"
    assert "index 2" in str(info.value)


def test_to_mol_passthrough():
    mol = Chem.MolFromSmiles("CCO")
    assert to_mol(mol) is mol


def test_validate_smiles_report():
    report = validate_smiles(["OCC", "bad", "c1ccccc1", ""])
    assert report.canonical == ["CCO", None, "c1ccccc1", None]
    assert report.invalid_indices == [1, 3]
    assert report.n_valid == 2
    assert not report.all_valid
