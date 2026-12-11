import pandas as pd
import pytest

from fm_chemistry import load_esol_sample


@pytest.fixture(scope="session")
def esol() -> pd.DataFrame:
    return load_esol_sample()


@pytest.fixture(scope="session")
def esol_smiles(esol: pd.DataFrame) -> list[str]:
    return esol["smiles"].tolist()
