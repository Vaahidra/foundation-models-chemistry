# Architecture

## Goal

Compare molecular representations, from classic fingerprints to chemistry
foundation models, under one fair protocol. The library is built so that the
only thing that changes between experiments is the **encoder**.

## Data flow

```mermaid
flowchart LR
    S[SMILES] --> M[molecules<br/>parse, validate, canonicalize]
    M --> E{MolecularEncoder}
    E --> FP[FingerprintEncoder<br/>Morgan / ECFP]
    E --> DE[DescriptorEncoder<br/>RDKit descriptors]
    E --> HF[HuggingFaceEncoder<br/>ChemBERTa / MolFormer<br/>optional, lazy]
    FP --> X[(feature matrix<br/>n x dim)]
    DE --> X
    HF --> X
    X --> SIM[similarity<br/>Tanimoto search]
    X --> PROJ[projection<br/>PCA / UMAP]
    X --> MOD[models<br/>RandomForest baseline]
    M --> SPL[splits<br/>Bemis-Murcko scaffold]
    SPL --> MOD
    MOD --> R[BaselineReport<br/>RMSE, MAE, R2 vs mean predictor]
```

## Modules

| Module | Responsibility | Key API |
|---|---|---|
| `molecules` | Single entry point for turning input into RDKit molecules. Rejects empty and unparsable SMILES, silences RDKit's stderr logging, reports the failing index. | `parse_smiles`, `canonicalize`, `validate_smiles`, `InvalidSmilesError` |
| `fingerprints` | Morgan fingerprints via `rdFingerprintGenerator` (the deprecated `AllChem` functions are not used). Generators are cached per configuration. | `morgan_fingerprint(s)`, `morgan_bitvects` |
| `descriptors` | RDKit descriptor table, curated default set of 10, access to all ~200. | `compute_descriptors` |
| `similarity` | Tanimoto search with RDKit's C++ bulk routine; NumPy Tanimoto matrix for any binary features. | `SimilarityIndex`, `tanimoto_matrix` |
| `projection` | PCA (scikit-learn) and optional UMAP, reproducible via `random_state`. | `reduce_dimensions` |
| `splits` | Bemis-Murcko scaffolds and leakage-free scaffold splits. | `murcko_scaffold`, `scaffold_split` |
| `encoders` | `MolecularEncoder` protocol and its implementations. | `FingerprintEncoder`, `DescriptorEncoder`, `HuggingFaceEncoder` |
| `models` | RandomForest on any encoder, with a mean-predictor reference. | `PropertyBaseline`, `run_baseline` |
| `datasets` | Bundled offline demo data. | `load_esol_sample` |

## Design decisions

- **One protocol for every representation.** `MolecularEncoder` is a
  structural `Protocol` (`name`, `dim`, `encode`). Fingerprints, descriptors
  and transformer embeddings are interchangeable, so a benchmark is a loop
  over encoders with the model and split held fixed.
- **Foundation models are optional and lazy.** `transformers` and `torch` live
  in the `fm` extra. `HuggingFaceEncoder` imports them and downloads weights
  only on the first `encode` call; presets declare the hidden size so reading
  `dim` (which `isinstance` does on Python 3.11) never triggers a download.
  The core install and the whole test suite stay offline and light.
- **Remote code is opt-in.** MolFormer ships custom modelling code, so its
  preset sets `trust_remote_code=True` explicitly; custom models default to
  `False`.
- **Scaffold split by default.** Random splits put close analogues on both
  sides and flatter the model. The baseline report always includes a
  mean-predictor score so a number is never read without its floor.
- **Validation in one place.** Every module goes through `molecules.to_mol`,
  so error handling and logging behaviour are uniform.
- **Bundled data is a fixture, not a benchmark.** The ~60-molecule ESOL subset
  has rounded, approximate values (see the CSV header, citing Delaney 2004). It
  makes examples and CI run offline; Phase 2 adds the full datasets.

## Testing

`uv run pytest -q` runs unit tests for every module plus a smoke test that
executes each script in `examples/`. Tests never touch the network: the
foundation-model adapter is tested for laziness, presets and error messages,
with `transformers` masked out of `sys.modules`.

## Extending

- **New representation:** implement `name`, `dim`, `encode(smiles) -> (n, dim)`
  float32 array. It then works with `PropertyBaseline`, `run_baseline` and
  `reduce_dimensions` unchanged.
- **New split:** return `(train_indices, test_indices)` as sorted NumPy arrays
  and add it to `run_baseline`.
