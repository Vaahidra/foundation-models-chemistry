from fm_chemistry import load_esol_sample, validate_smiles


def test_esol_sample_loads(esol):
    assert list(esol.columns) == ["name", "smiles", "logS"]
    assert 45 <= len(esol) <= 80
    assert esol["logS"].between(-9, 2).all()
    assert esol["name"].is_unique


def test_esol_sample_smiles_are_valid_and_unique(esol):
    report = validate_smiles(esol["smiles"].tolist())
    assert report.all_valid
    assert len(set(report.canonical)) == len(esol)


def test_triple_bond_smiles_survive_comment_stripping():
    df = load_esol_sample()
    assert "CC#N" in set(df["smiles"])
    assert "1,2-dichlorobenzene" in set(df["name"])
