from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[1]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(project_root / path)
