"""Bundled demo dataset (offline, no download)."""

from __future__ import annotations

import io
from importlib import resources

import pandas as pd

ESOL_SAMPLE_FILE = "esol_sample.csv"


def load_esol_sample() -> pd.DataFrame:
    """Load ~60 common molecules with approximate aqueous solubility (logS, mol/L).

    Values follow the ESOL dataset (Delaney, 2004) and are rounded and
    approximate: they exist to make the examples and tests run offline, not to
    benchmark models. Use the full ESOL set for real evaluations.

    Returns:
        DataFrame with columns ``name``, ``smiles``, ``logS``.
    """
    text = resources.files("fm_chemistry.data").joinpath(ESOL_SAMPLE_FILE).read_text("utf-8")
    # Strip the comment header by hand: pandas' ``comment="#"`` would also cut
    # SMILES containing '#' (triple bonds such as nitriles).
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    return pd.read_csv(io.StringIO(body), dtype={"name": str, "smiles": str, "logS": float})
