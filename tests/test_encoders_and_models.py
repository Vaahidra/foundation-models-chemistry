import sys

import numpy as np
import pytest

from fm_chemistry import (
    PRETRAINED_PRESETS,
    DescriptorEncoder,
    FingerprintEncoder,
    HuggingFaceEncoder,
    MolecularEncoder,
    PropertyBaseline,
    RegressionMetrics,
    run_baseline,
)


@pytest.mark.parametrize("encoder", [FingerprintEncoder(n_bits=256), DescriptorEncoder()])
def test_encoders_follow_protocol(encoder, esol_smiles):
    assert isinstance(encoder, MolecularEncoder)
    x = encoder.encode(esol_smiles[:7])
    assert x.shape == (7, encoder.dim)
    assert x.dtype == np.float32
    assert encoder.name


def test_fingerprint_encoder_name():
    assert FingerprintEncoder(radius=3, n_bits=1024, counts=True).name == "morgan_r3_1024_count"


def test_hf_encoder_is_lazy_and_needs_no_network():
    enc = HuggingFaceEncoder.from_preset("chemberta")
    assert isinstance(enc, MolecularEncoder)
    assert enc.model_id == PRETRAINED_PRESETS["chemberta"]["model_id"]
    assert enc.name.startswith("hf:")
    assert not enc.is_loaded


def test_molformer_preset_requires_remote_code_flag():
    assert HuggingFaceEncoder.from_preset("molformer").trust_remote_code is True
    assert HuggingFaceEncoder("some/model").trust_remote_code is False


def test_hf_encoder_unknown_preset():
    with pytest.raises(KeyError):
        HuggingFaceEncoder.from_preset("does-not-exist")


def test_hf_encoder_without_extra_raises_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    enc = HuggingFaceEncoder.from_preset("chemberta")
    with pytest.raises(ImportError, match="extra fm"):
        enc.encode(["CCO"])


def test_hf_encoder_validates_before_loading(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    from fm_chemistry import InvalidSmilesError

    with pytest.raises(InvalidSmilesError):
        HuggingFaceEncoder("x/y").encode(["C1CC"])


def test_regression_metrics_perfect():
    y = np.array([1.0, 2.0, 3.0])
    m = RegressionMetrics.compute(y, y)
    assert m.rmse == 0.0 and m.mae == 0.0 and m.r2 == 1.0


def test_property_baseline_fit_predict(esol):
    model = PropertyBaseline(DescriptorEncoder(), n_estimators=50)
    with pytest.raises(RuntimeError):
        model.predict(["CCO"])
    model.fit(esol["smiles"].tolist(), esol["logS"])
    preds = model.predict(["CCO", "c1ccc2cc3ccccc3cc2c1"])
    assert preds.shape == (2,)
    assert preds[0] > preds[1]  # ethanol is far more soluble than anthracene
    assert model.evaluate(esol["smiles"].tolist(), esol["logS"]).r2 > 0.8  # train fit


def test_property_baseline_length_mismatch():
    with pytest.raises(ValueError):
        PropertyBaseline().fit(["CCO"], [1.0, 2.0])


@pytest.mark.parametrize("split", ["scaffold", "random"])
def test_run_baseline(esol, split):
    report = run_baseline(
        esol["smiles"], esol["logS"], encoder=DescriptorEncoder(), split=split, n_estimators=100
    )
    assert report.split == split
    assert len(report.predictions) == len(report.test_indices)
    assert set(report.train_indices).isdisjoint(report.test_indices)
    # Descriptors should beat predicting the training mean, even on 64 molecules.
    assert report.test_metrics.rmse < report.mean_predictor_metrics.rmse


def test_run_baseline_unknown_split(esol):
    with pytest.raises(ValueError):
        run_baseline(esol["smiles"], esol["logS"], split="temporal")  # type: ignore[arg-type]


def test_hf_encoder_dim_from_preset_does_not_load():
    enc = HuggingFaceEncoder.from_preset("chemberta-77m-mlm")
    assert enc.dim == 384
    assert not enc.is_loaded


def test_hf_encoder_unknown_dim_tries_to_load(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError):
        _ = HuggingFaceEncoder("x/y").dim
