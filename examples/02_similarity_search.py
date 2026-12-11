"""Tanimoto nearest-neighbour search over the bundled library.

Run: uv run examples/02_similarity_search.py
"""

from fm_chemistry import SimilarityIndex, load_esol_sample

QUERIES = {
    "ethyl salicylate": "CCOC(=O)c1ccccc1O",
    "ibuprofen methyl ester": "CC(C)Cc1ccc(cc1)C(C)C(=O)OC",
    "2-naphthol": "Oc1ccc2ccccc2c1",
}


def main() -> None:
    library = load_esol_sample()
    index = SimilarityIndex(library["smiles"], labels=library["name"])
    print(f"Indexed {len(index)} molecules (Morgan r=2, 2048 bits)\n")
    for name, smiles in QUERIES.items():
        print(f"Query: {name} ({smiles})")
        for hit in index.query(smiles, k=3):
            print(f"  {hit.similarity:.3f}  {hit.label:<22} {hit.smiles}")
        print()


if __name__ == "__main__":
    main()
