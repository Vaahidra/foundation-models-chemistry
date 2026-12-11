"""Project the library into 2-D chemical space with PCA.

Run: uv run examples/03_chemical_space_pca.py
Swap ``method="umap"`` after ``uv sync --extra umap`` for a non-linear map.
"""

import numpy as np

from fm_chemistry import (
    DescriptorEncoder,
    FingerprintEncoder,
    load_esol_sample,
    reduce_dimensions,
)


def main() -> None:
    df = load_esol_sample()
    smiles = df["smiles"].tolist()

    for encoder, scale in [(FingerprintEncoder(n_bits=2048), False), (DescriptorEncoder(), True)]:
        proj = reduce_dimensions(encoder.encode(smiles), method="pca", scale=scale)
        assert proj.explained_variance_ratio is not None
        evr = proj.explained_variance_ratio
        print(f"{encoder.name}: PC1 {evr[0]:.1%}, PC2 {evr[1]:.1%} of variance")
        # How well does PC1 alone track solubility? (no plotting dependency needed)
        corr = np.corrcoef(proj.coords[:, 0], df["logS"])[0, 1]
        print(f"  |corr(PC1, logS)| = {abs(corr):.2f}")

    coords = reduce_dimensions(DescriptorEncoder().encode(smiles), scale=True).coords
    df = df.assign(pc1=coords[:, 0].round(2), pc2=coords[:, 1].round(2))
    print("\nExtremes along PC1 (descriptor space):")
    ordered = df.sort_values("pc1")
    print(ordered.head(3)[["name", "pc1", "pc2", "logS"]].to_string(index=False))
    print("...")
    print(ordered.tail(3)[["name", "pc1", "pc2", "logS"]].to_string(index=False))


if __name__ == "__main__":
    main()
