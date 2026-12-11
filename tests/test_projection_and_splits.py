import numpy as np
import pytest

from fm_chemistry import (
    compute_descriptors,
    morgan_fingerprints,
    murcko_scaffold,
    reduce_dimensions,
    scaffold_groups,
    scaffold_split,
)


def test_pca_projection(esol_smiles):
    fps = morgan_fingerprints(esol_smiles, n_bits=512)
    proj = reduce_dimensions(fps, n_components=2)
    assert proj.coords.shape == (len(esol_smiles), 2)
    assert proj.method == "pca"
    assert proj.explained_variance_ratio is not None
    assert proj.explained_variance_ratio[0] >= proj.explained_variance_ratio[1] > 0


def test_pca_is_reproducible_and_scaled(esol_smiles):
    desc = compute_descriptors(esol_smiles).to_numpy()
    a = reduce_dimensions(desc, scale=True).coords
    b = reduce_dimensions(desc, scale=True).coords
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a.mean(axis=0), 0.0, atol=1e-9)


def test_projection_validation():
    with pytest.raises(ValueError):
        reduce_dimensions(np.ones(5))
    with pytest.raises(ValueError):
        reduce_dimensions(np.ones((3, 4)), n_components=10)
    with pytest.raises(ValueError):
        reduce_dimensions(np.random.default_rng(0).random((5, 4)), method="tsne")  # type: ignore[arg-type]


def test_umap_missing_gives_helpful_error(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "umap", None)
    with pytest.raises(ImportError, match="extra umap"):
        reduce_dimensions(np.random.default_rng(0).random((10, 4)), method="umap")


@pytest.mark.parametrize(
    ("smiles", "scaffold"),
    [
        ("Cc1ccccc1", "c1ccccc1"),
        ("CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1"),
        ("CCCCO", ""),
        ("CCc1ccc(cc1)C1CCCCC1", "c1ccc(C2CCCCC2)cc1"),
    ],
)
def test_murcko_scaffold(smiles, scaffold):
    assert murcko_scaffold(smiles) == scaffold


def test_scaffold_groups_cover_all_indices(esol_smiles):
    groups = scaffold_groups(esol_smiles)
    flat = sorted(i for idx in groups.values() for i in idx)
    assert flat == list(range(len(esol_smiles)))


@pytest.mark.parametrize("seed", [None, 0, 1, 42])
def test_scaffold_split_has_no_scaffold_leakage(esol_smiles, seed):
    train, test = scaffold_split(esol_smiles, test_size=0.2, seed=seed)
    assert len(set(train) & set(test)) == 0
    assert len(train) + len(test) == len(esol_smiles)
    train_scaffolds = {murcko_scaffold(esol_smiles[i]) for i in train}
    test_scaffolds = {murcko_scaffold(esol_smiles[i]) for i in test}
    assert train_scaffolds.isdisjoint(test_scaffolds)
    assert 0.1 <= len(test) / len(esol_smiles) <= 0.35


def test_scaffold_split_deterministic_puts_largest_group_in_train(esol_smiles):
    train, _ = scaffold_split(esol_smiles)
    train_again, _ = scaffold_split(esol_smiles)
    np.testing.assert_array_equal(train, train_again)
    benzene_members = scaffold_groups(esol_smiles)["c1ccccc1"]
    assert set(benzene_members) <= set(train.tolist())


def test_scaffold_split_seed_changes_split(esol_smiles):
    splits = {tuple(scaffold_split(esol_smiles, seed=s)[1]) for s in range(5)}
    assert len(splits) > 1


def test_scaffold_split_errors():
    with pytest.raises(ValueError):
        scaffold_split(["CCO", "CCC"], test_size=0)
    with pytest.raises(ValueError):
        scaffold_split(["CCO"])
    with pytest.raises(ValueError, match="empty test set"):
        scaffold_split(["Cc1ccccc1", "CCc1ccccc1", "Oc1ccccc1"])
