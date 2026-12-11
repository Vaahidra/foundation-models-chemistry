# Roadmap

Each task is scoped to roughly one day of focused work. Priority: **P1** (core
value), **P2** (strong addition), **P3** (nice to have).

## Phase 1: Representation core (done)

- [x] SMILES parsing, validation and canonicalization with indexed errors (P1)
- [x] Morgan fingerprints on the `rdFingerprintGenerator` API, bit and count variants (P1)
- [x] RDKit descriptor table with a curated default set (P1)
- [x] Tanimoto similarity index and vectorised Tanimoto matrix (P1)
- [x] PCA chemical-space projection with optional UMAP backend (P1)
- [x] Bemis-Murcko scaffold split (deterministic and seeded balanced modes) (P1)
- [x] `MolecularEncoder` protocol, fingerprint/descriptor encoders, lazy ChemBERTa/MolFormer adapter (P1)
- [x] RandomForest baseline with mean-predictor reference, bundled ESOL demo subset, offline examples, CI (P1)

## Phase 2: Foundation models vs fingerprints

- [ ] Dataset loader for full ESOL and Lipophilicity (MoleculeNet CSVs) with checksum and local cache (P1)
- [ ] Embedding cache on disk (Parquet keyed by canonical SMILES and model id) so models run once per molecule (P1)
- [ ] Benchmark runner: encoders x datasets x 5 scaffold seeds, results table with mean and std (P1)
- [ ] Run ChemBERTa-77M and MolFormer embeddings through the benchmark and publish the results table in the README (P1)
- [ ] UMAP chemical-space plots coloured by property and scaffold, saved by a `plots` command (P2)
- [ ] Linear-probe and ridge heads alongside RandomForest, to separate representation quality from model capacity (P2)

## Phase 3: Uncertainty, active learning, delivery

- [ ] Uncertainty estimation: RandomForest tree variance and conformal prediction intervals, with calibration plot (P2)
- [ ] Active-learning loop (uncertainty and diversity acquisition) simulated on ESOL, learning curves vs random picking (P2)
- [ ] MCP server exposing `similarity_search` and `predict_solubility` tools for AI assistants (P2)
- [ ] Streamlit demo: draw or paste a molecule, see neighbours, prediction and chemical-space position (P3)
- [ ] Approximate nearest-neighbour backend (FAISS or Annoy) for libraries above one million molecules (P3)
