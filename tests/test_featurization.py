import numpy as np
import pytest

from fm_chemistry import (
    ALL_DESCRIPTORS,
    DEFAULT_DESCRIPTORS,
    InvalidSmilesError,
    compute_descriptors,
    morgan_bitvects,
    morgan_fingerprint,
    morgan_fingerprints,
)


def test_fingerprint_shape_and_dtype():
    fp = morgan_fingerprint("c1ccccc1O", n_bits=1024)
    assert fp.shape == (1024,)
    assert fp.dtype == np.uint8
    assert set(np.unique(fp)) <= {0, 1}
    assert fp.sum() > 0


def test_fingerprint_is_deterministic_and_input_order_independent():
    a = morgan_fingerprint("OCC")
    b = morgan_fingerprint("C(O)C")
    np.testing.assert_array_equal(a, b)


def test_count_fingerprint_counts_repeated_environments():
    counts = morgan_fingerprint("CCCCCCCC", counts=True)
    assert counts.dtype == np.uint32
    assert counts.max() > 1


def test_larger_radius_sets_at_least_as_many_bits():
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    assert morgan_fingerprint(smiles, radius=3).sum() >= morgan_fingerprint(smiles, radius=1).sum()


def test_batch_fingerprints(esol_smiles):
    fps = morgan_fingerprints(esol_smiles, n_bits=512)
    assert fps.shape == (len(esol_smiles), 512)
    np.testing.assert_array_equal(fps[0], morgan_fingerprint(esol_smiles[0], n_bits=512))


def test_empty_batch():
    assert morgan_fingerprints([], n_bits=64).shape == (0, 64)


def test_bitvects_match_numpy():
    (bv,) = morgan_bitvects(["CCO"], n_bits=256)
    on_bits = np.flatnonzero(morgan_fingerprint("CCO", n_bits=256))
    assert list(bv.GetOnBits()) == on_bits.tolist()


@pytest.mark.parametrize("kwargs", [{"radius": -1}, {"n_bits": 0}])
def test_invalid_generator_params(kwargs):
    with pytest.raises(ValueError):
        morgan_fingerprint("CCO", **kwargs)


def test_invalid_smiles_raises():
    with pytest.raises(InvalidSmilesError):
        morgan_fingerprints(["CCO", "C1CC"])


def test_default_descriptors():
    df = compute_descriptors(["CCO", "c1ccccc1"])
    assert list(df.columns) == list(DEFAULT_DESCRIPTORS)
    assert df.shape == (2, len(DEFAULT_DESCRIPTORS))
    assert df.loc[0, "HeavyAtomCount"] == 3
    assert df.loc[1, "NumAromaticRings"] == 1
    assert df.loc[0, "MolWt"] == pytest.approx(46.07, abs=0.01)


def test_custom_and_unknown_descriptors():
    assert list(compute_descriptors(["CCO"], ["TPSA"]).columns) == ["TPSA"]
    with pytest.raises(KeyError):
        compute_descriptors(["CCO"], ["NotADescriptor"])


def test_all_descriptors_available():
    assert len(ALL_DESCRIPTORS) > 150
