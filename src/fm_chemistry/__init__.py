"""fm_chemistry: molecular representations from fingerprints to foundation models."""

from fm_chemistry.datasets import load_esol_sample
from fm_chemistry.descriptors import ALL_DESCRIPTORS, DEFAULT_DESCRIPTORS, compute_descriptors
from fm_chemistry.encoders import (
    PRETRAINED_PRESETS,
    DescriptorEncoder,
    FingerprintEncoder,
    HuggingFaceEncoder,
    MolecularEncoder,
)
from fm_chemistry.fingerprints import morgan_bitvects, morgan_fingerprint, morgan_fingerprints
from fm_chemistry.models import (
    BaselineReport,
    PropertyBaseline,
    RegressionMetrics,
    run_baseline,
)
from fm_chemistry.molecules import (
    InvalidSmilesError,
    ValidationReport,
    canonicalize,
    is_valid_smiles,
    parse_smiles,
    try_parse_smiles,
    validate_smiles,
)
from fm_chemistry.projection import Projection, reduce_dimensions
from fm_chemistry.similarity import SimilarityHit, SimilarityIndex, tanimoto_matrix
from fm_chemistry.splits import murcko_scaffold, scaffold_groups, scaffold_split

__version__ = "0.1.0"

__all__ = [
    "ALL_DESCRIPTORS",
    "DEFAULT_DESCRIPTORS",
    "PRETRAINED_PRESETS",
    "BaselineReport",
    "DescriptorEncoder",
    "FingerprintEncoder",
    "HuggingFaceEncoder",
    "InvalidSmilesError",
    "MolecularEncoder",
    "Projection",
    "PropertyBaseline",
    "RegressionMetrics",
    "SimilarityHit",
    "SimilarityIndex",
    "ValidationReport",
    "__version__",
    "canonicalize",
    "compute_descriptors",
    "is_valid_smiles",
    "load_esol_sample",
    "morgan_bitvects",
    "morgan_fingerprint",
    "morgan_fingerprints",
    "murcko_scaffold",
    "parse_smiles",
    "reduce_dimensions",
    "run_baseline",
    "scaffold_groups",
    "scaffold_split",
    "tanimoto_matrix",
    "try_parse_smiles",
    "validate_smiles",
]
