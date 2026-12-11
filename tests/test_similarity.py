import numpy as np
import pytest
from rdkit import DataStructs

from fm_chemistry import SimilarityIndex, morgan_bitvects, morgan_fingerprints, tanimoto_matrix


def test_tanimoto_matrix_known_values():
    a = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]])
    sim = tanimoto_matrix(a)
    assert sim[0, 0] == 1.0
    assert sim[0, 1] == pytest.approx(1 / 3)
    assert sim[2, 2] == 0.0  # empty vs empty is defined as 0
    np.testing.assert_allclose(sim, sim.T)


def test_tanimoto_matrix_shape_check():
    with pytest.raises(ValueError):
        tanimoto_matrix(np.ones((2, 3)), np.ones((2, 4)))


def test_tanimoto_matrix_matches_rdkit(esol_smiles):
    smiles = esol_smiles[:15]
    fps = morgan_fingerprints(smiles)
    bvs = morgan_bitvects(smiles)
    expected = np.array([DataStructs.BulkTanimotoSimilarity(bv, bvs) for bv in bvs])
    np.testing.assert_allclose(tanimoto_matrix(fps), expected, atol=1e-12)


def test_index_finds_itself_first(esol):
    index = SimilarityIndex(esol["smiles"], labels=esol["name"])
    hits = index.query("Cc1ccccc1", k=3)
    assert len(hits) == 3
    assert hits[0].label == "toluene"
    assert hits[0].similarity == pytest.approx(1.0)
    assert [h.similarity for h in hits] == sorted((h.similarity for h in hits), reverse=True)


def test_index_query_is_canonicalization_invariant(esol_smiles):
    index = SimilarityIndex(esol_smiles)
    assert index.query("C(C)O", k=1)[0].smiles == "CCO"


def test_index_nearest_neighbour_is_chemically_sensible(esol):
    index = SimilarityIndex(esol["smiles"], labels=esol["name"])
    # Ethyl salicylate is not in the library; its closest relatives should be
    # salicylic acid / aspirin / methyl benzoate, not alkanes.
    top = {h.label for h in index.query("CCOC(=O)c1ccccc1O", k=3)}
    assert "salicylic acid" in top


def test_index_threshold_and_k(esol_smiles):
    index = SimilarityIndex(esol_smiles)
    assert len(index) == len(esol_smiles)
    hits = index.query("CCO", k=100, threshold=0.5)
    assert all(h.similarity >= 0.5 for h in hits)
    with pytest.raises(ValueError):
        index.query("CCO", k=0)


def test_index_labels_length_mismatch():
    with pytest.raises(ValueError):
        SimilarityIndex(["CCO", "CCC"], labels=["only-one"])
