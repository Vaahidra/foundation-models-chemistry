# Foundation Models for Chemistry

[![CI](https://github.com/Vaahidra/foundation-models-chemistry/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaahidra/foundation-models-chemistry/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Do chemistry foundation models actually beat a fingerprint?** This project
builds the toolkit to answer that fairly: one interface for every molecular
representation (Morgan fingerprints, RDKit descriptors, ChemBERTa, MolFormer),
then the same split, model and metrics for all of them.

Phase 1, the representation core, is complete and tested. The full
foundation-model benchmark is the next milestone (see [ROADMAP.md](ROADMAP.md)).

## Features

- **SMILES handling**: parsing, batch validation with failing indices, canonicalization.
- **Morgan fingerprints** on RDKit's current `rdFingerprintGenerator` API (bit and count vectors, ECFP4/6).
- **RDKit descriptors**: a curated default set of 10, or all ~200.
- **Similarity search**: Tanimoto nearest neighbours via RDKit's C++ bulk routine, plus a NumPy Tanimoto matrix.
- **Chemical-space maps**: PCA with scikit-learn, optional UMAP.
- **Scaffold-aware splits**: Bemis-Murcko grouping, so no ring system leaks between train and test.
- **`MolecularEncoder` protocol**: fingerprints, descriptors and transformer embeddings are interchangeable.
- **Foundation-model adapter**: ChemBERTa / MolFormer via Hugging Face, lazy and optional (no download unless you ask).
- **Property baseline**: RandomForest on any encoder, always reported next to a predict-the-mean reference.
- **Offline by default**: bundled demo data, examples and tests need no network.

## How it fits together

```mermaid
flowchart LR
    S[SMILES] --> V[validate +<br/>canonicalize]
    V --> E{MolecularEncoder}
    E --> FP[Morgan<br/>fingerprints]
    E --> D[RDKit<br/>descriptors]
    E -.optional.-> FM[ChemBERTa /<br/>MolFormer]
    FP --> X[(feature<br/>matrix)]
    D --> X
    FM -.-> X
    X --> SS[Tanimoto<br/>search]
    X --> P[PCA / UMAP<br/>chemical space]
    X --> RF[RandomForest<br/>baseline]
    V --> SC[Bemis-Murcko<br/>scaffold split] --> RF
```

Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). RDKit installs from PyPI wheels (macOS arm64/x86_64, Linux, Windows).

```bash
git clone https://github.com/Vaahidra/foundation-models-chemistry.git
cd foundation-models-chemistry
uv sync                      # Python 3.11 + core dependencies
uv run pytest -q             # offline test suite
uv run examples/02_similarity_search.py
```

Optional extras:

```bash
uv sync --extra umap         # UMAP projections
uv sync --extra fm           # transformers + torch for ChemBERTa / MolFormer
```

### Use it as a library

```python
from fm_chemistry import DescriptorEncoder, SimilarityIndex, load_esol_sample, run_baseline

df = load_esol_sample()

index = SimilarityIndex(df["smiles"], labels=df["name"])
for hit in index.query("CCOC(=O)c1ccccc1O", k=3):  # ethyl salicylate
    print(f"{hit.similarity:.2f} {hit.label}")

report = run_baseline(df["smiles"], df["logS"], encoder=DescriptorEncoder(), split="scaffold")
print(report.test_metrics, "vs mean predictor", report.mean_predictor_metrics.rmse)
```

Swapping in a foundation model is one line (after `uv sync --extra fm`):

```python
from fm_chemistry import HuggingFaceEncoder

encoder = HuggingFaceEncoder.from_preset("chemberta-77m-mlm")  # weights load on first encode()
report = run_baseline(df["smiles"], df["logS"], encoder=encoder)
```

## Examples

All examples run offline on the bundled data.

| Script | What it shows |
|---|---|
| `examples/01_featurize.py` | Validation, canonicalization, fingerprints, descriptor table |
| `examples/02_similarity_search.py` | Top-k Tanimoto neighbours for unseen query molecules |
| `examples/03_chemical_space_pca.py` | 2-D PCA of fingerprint vs descriptor space |
| `examples/04_train_baseline.py` | Same RandomForest, three encoders, random vs scaffold split |

Output of `04_train_baseline.py` (aqueous solubility, logS, 64 molecules, 13 in test):

| Encoder | Split | RMSE | R2 |
|---|---|---|---|
| Morgan bits (2048) | random | 1.71 | 0.03 |
| RDKit descriptors (10) | random | 0.67 | 0.85 |
| Morgan bits (2048) | scaffold | 1.98 | -0.24 |
| Morgan counts (2048) | scaffold | 1.48 | 0.31 |
| RDKit descriptors (10) | scaffold | 1.20 | 0.54 |
| Predict train mean | scaffold | 1.90 | |

Two takeaways, already visible at toy scale: sparse fingerprints need far more
data than 50 training molecules, and the scaffold split is clearly harder than
the random one. Whether learned embeddings close that gap is exactly what
Phase 2 measures on the full ESOL and Lipophilicity sets. These numbers come
from a tiny demo set and are not a benchmark.

## Data

`src/fm_chemistry/data/esol_sample.csv` holds 64 common molecules with real
SMILES and **approximate** aqueous solubility values (log mol/L), following
Delaney, *ESOL: Estimating Aqueous Solubility Directly from Molecular
Structure*, J. Chem. Inf. Comput. Sci. 2004, 44(3), 1000-1005. Values are
rounded for demo purposes; use the full dataset for any real evaluation.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

CI runs the same commands on Ubuntu and macOS with Python 3.11.

## Roadmap

Next: full-dataset benchmark of foundation-model embeddings against
fingerprints, UMAP chemical-space plots, uncertainty estimation, active
learning, an MCP tool exposing similarity search, and a Streamlit demo. See
[ROADMAP.md](ROADMAP.md).

## License

[MIT](LICENSE)
