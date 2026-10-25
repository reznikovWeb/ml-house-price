from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[2]
csv_path = project_root / "data" / "train.csv"


def prepare_data():
    print(csv_path)
    df = pd.read_csv(csv_path)
    df.head()
    return df
