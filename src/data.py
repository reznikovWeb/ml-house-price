from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]
csv_path = project_root / "data" / "train.csv"


class DataLoader:
    def __init__(self):
        self.data = pd.read_csv(csv_path)

    def prepare_data(self):
        self._remove_outliers()
        self.add_title_feature()
        self.fill_age_feature()

    def fill_age_feature(self):
        title_mean_age = self.data.groupby("Title")["Age"].transform("mean")
        self.data["Age"] = self.data["Age"].fillna(title_mean_age)

    def add_title_feature(self):

        self.data["Title"] = [
            i.split(".")[0].split(",")[-1].strip() for i in self.data["Name"]
        ]

    def _remove_outliers(self):
        outliers = self._detect_outliers(self.data, ["Age", "SibSp", "Parch", "Fare"])
        self.data = self.data.drop(outliers, axis=0).reset_index(drop=True)

    @staticmethod
    def _detect_outliers(df, features):
        outlier_indices = []

        for c in features:
            # 1st quartile
            Q1 = np.percentile(df[c], 25)
            # 3rd quartile
            Q3 = np.percentile(df[c], 75)
            # IQR
            IQR = Q3 - Q1
            # Outlier step
            outlier_step = IQR * 1.5
            # detect outlier and their indeces
            outlier_list_col = df[
                (df[c] < Q1 - outlier_step) | (df[c] > Q3 + outlier_step)
            ].index
            # store indeces
            outlier_indices.extend(outlier_list_col)

        outlier_indices = Counter(outlier_indices)

        multiple_outliers = list(i for i, v in outlier_indices.items() if v > 2)

        return multiple_outliers


if __name__ == "__main__":
    data_loader = DataLoader()
    data_loader.prepare_data()
    data = data_loader.data
