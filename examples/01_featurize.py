"""Validate, canonicalize and featurize molecules (fingerprints + descriptors).

Run: uv run examples/01_featurize.py
"""

from fm_chemistry import (
    FingerprintEncoder,
    canonicalize,
    compute_descriptors,
    morgan_fingerprint,
    validate_smiles,
)

RAW = ["OCC", "C1=CC=CC=C1O", "CC(=O)Oc1ccccc1C(=O)O", "C1CC", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"]


def main() -> None:
    report = validate_smiles(RAW)
    print(f"{report.n_valid}/{len(RAW)} valid; invalid indices: {report.invalid_indices}")
    for raw, canon in zip(RAW, report.canonical, strict=True):
        print(f"  {raw:<28} -> {canon}")

    valid = [s for s in report.canonical if s is not None]

    fp = morgan_fingerprint(valid[2], radius=2, n_bits=2048)
    print(f"\nECFP4 of aspirin: {fp.shape[0]} bits, {int(fp.sum())} set")

    encoder = FingerprintEncoder(radius=2, n_bits=1024)
    matrix = encoder.encode(valid)
    print(f"Encoder {encoder.name!r} -> matrix {matrix.shape}")

    print("\nRDKit descriptors:")
    print(compute_descriptors(valid).round(2).assign(smiles=valid).to_string(index=False))

    assert canonicalize("C(O)C") == canonicalize("OCC")


if __name__ == "__main__":
    main()
