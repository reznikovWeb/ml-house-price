from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parents[1]


class DataLoader:
    def __init__(self, path: str):
        csv_path = project_root / path
        self.data = pd.read_csv(csv_path)
        self.row = pd.read_csv(csv_path)
        self.passenger_ids = self.data["PassengerId"]

    def prepare_data(self):
        self._remove_outliers()
        self._add_new_features()
        self._fill_na_features()
        self._drop_useless_features()
        self._one_hot_encoding()

        return self.data

    def _one_hot_encoding(self):
        self._convert_title_to_categorical()

        self.data = pd.get_dummies(
            self.data,
            columns=["Title", "Family_size", "Embarked", "Pclass", "Sex"],
            drop_first=True,
            dtype=int,
        )

    def _fill_na_features(self):
        # Age ------
        title_mean_age = self.data.groupby("Title")["Age"].transform("mean")
        self.data["Age"] = self.data["Age"].fillna(title_mean_age)
        # Если по Title не будет хватать записей, заполним средним
        self.data["Age"] = self.data["Age"].fillna(self.data["Age"].mean())
        # Embarked ------
        self.data["Embarked"] = self.data["Embarked"].fillna("S")
        # Fare ------
        self.data["Fare"] = self.data["Fare"].fillna(self.data["Fare"].mean())

    def _drop_useless_features(self):
        self.data = self.data.drop(["Cabin", "Name", "Ticket", "PassengerId"], axis=1)

    def _add_new_features(self):
        # Title
        self.data["Title"] = [
            i.split(".")[0].split(",")[-1].strip() for i in self.data["Name"]
        ]
        # Fsize and family_size; small < 5 ; big >= 5
        self.data["Fsize"] = self.data["SibSp"] + self.data["Parch"] + 1
        self.data["Family_size"] = [1 if i < 5 else 0 for i in self.data["Fsize"]]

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

    def _convert_title_to_categorical(self):
        self.data["Title"] = self.data["Title"].replace(
            [
                "Lady",
                "the Countess",
                "Capt",
                "Col",
                "Don",
                "Dr",
                "Major",
                "Rev",
                "Sir",
                "Jonkheer",
                "Dona",
            ],
            "other",
        )
        self.data["Title"] = [
            0
            if i == "Master"
            else 1
            if i == "Miss" or i == "Ms" or i == "Mlle" or i == "Mrs"
            else 2
            if i == "Mr"
            else 3
            for i in self.data["Title"]
        ]


if __name__ == "__main__":
    data_loader = DataLoader()
    data_loader.prepare_data()
    data = data_loader.data
