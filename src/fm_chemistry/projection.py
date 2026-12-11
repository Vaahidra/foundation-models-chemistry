"""Dimensionality reduction for chemical-space maps (PCA, optional UMAP)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

Method = Literal["pca", "umap"]


@dataclass(frozen=True)
class Projection:
    """Low-dimensional coordinates plus what is known about the fit."""

    coords: np.ndarray
    method: Method
    explained_variance_ratio: np.ndarray | None = None


def reduce_dimensions(
    features: np.ndarray,
    method: Method = "pca",
    n_components: int = 2,
    scale: bool = False,
    random_state: int = 0,
    **kwargs: object,
) -> Projection:
    """Project a feature matrix to ``n_components`` dimensions.

    Args:
        features: ``(n_samples, n_features)`` matrix (fingerprints, descriptors,
            or foundation-model embeddings).
        method: ``"pca"`` (always available) or ``"umap"`` (needs the ``umap``
            extra: ``uv sync --extra umap``).
        scale: standardise columns first; recommended for descriptors, not for
            binary fingerprints.
        random_state: seed, so maps are reproducible.
        **kwargs: forwarded to the underlying estimator.
    """
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"features must be 2-D, got shape {x.shape}")
    if n_components < 1 or n_components > min(x.shape):
        raise ValueError(
            f"n_components must be between 1 and min(n_samples, n_features)={min(x.shape)}"
        )
    if scale:
        x = StandardScaler().fit_transform(x)

    if method == "pca":
        pca = PCA(n_components=n_components, random_state=random_state, **kwargs)
        coords = pca.fit_transform(x)
        return Projection(coords, "pca", pca.explained_variance_ratio_)
    if method == "umap":
        try:
            import umap  # optional 'umap' extra, imported lazily
        except ImportError as exc:
            raise ImportError("UMAP is optional. Install it with: uv sync --extra umap") from exc
        reducer = umap.UMAP(n_components=n_components, random_state=random_state, **kwargs)
        return Projection(reducer.fit_transform(x), "umap")
    raise ValueError(f"Unknown method {method!r}; expected 'pca' or 'umap'")
