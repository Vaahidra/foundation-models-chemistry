"""Bemis-Murcko scaffold splits.

A random split lets near-duplicate analogues sit on both sides, which inflates
test scores. Grouping by scaffold forces the model to generalise to unseen
ring systems, a closer proxy for prospective use.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from rdkit.Chem.Scaffolds import MurckoScaffold

from fm_chemistry.molecules import MolLike, to_mol

#: Scaffold key used for acyclic molecules (they have no ring system).
ACYCLIC_SCAFFOLD = ""


def murcko_scaffold(mol: MolLike, include_chirality: bool = False) -> str:
    """Return the canonical Bemis-Murcko scaffold SMILES ("" for acyclic molecules)."""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=to_mol(mol), includeChirality=include_chirality)


def scaffold_groups(mols: Sequence[MolLike]) -> dict[str, list[int]]:
    """Map each scaffold to the indices of the molecules that share it."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(mols):
        groups[murcko_scaffold(to_mol(m, i))].append(i)
    return dict(groups)


def scaffold_split(
    mols: Sequence[MolLike],
    test_size: float = 0.2,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices so that no scaffold appears in both train and test.

    Deterministic mode (``seed=None``) follows the common DeepChem convention:
    largest scaffold groups fill the training set first, the rarest scaffolds
    end up in test. With a ``seed``, groups larger than half the test budget
    still go to train first (so one huge group cannot swallow the test set),
    and the remaining groups are shuffled, giving a "balanced" scaffold split.

    Returns:
        ``(train_indices, test_indices)``, each sorted ascending.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    n = len(mols)
    if n < 2:
        raise ValueError("Need at least two molecules to split")

    groups = list(scaffold_groups(mols).values())
    n_test_target = max(1, round(n * test_size))
    n_train_target = n - n_test_target

    if seed is None:
        # Largest first; ties broken by first index for determinism.
        ordered = sorted(groups, key=lambda g: (-len(g), g[0]))
    else:
        rng = np.random.default_rng(seed)
        big = [g for g in groups if len(g) > n_test_target / 2]
        small = [g for g in groups if len(g) <= n_test_target / 2]
        rng.shuffle(small)
        ordered = sorted(big, key=lambda g: (-len(g), g[0])) + small

    train: list[int] = []
    test: list[int] = []
    for group in ordered:
        if len(train) + len(group) <= n_train_target or not train:
            train.extend(group)
        else:
            test.extend(group)

    if not test:
        raise ValueError(
            "Scaffold split produced an empty test set: all molecules share one scaffold "
            "group or the dataset is too small for this test_size."
        )
    return np.array(sorted(train), dtype=int), np.array(sorted(test), dtype=int)
