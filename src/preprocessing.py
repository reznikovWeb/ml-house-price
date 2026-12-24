from typing import ClassVar

import numpy as np
import pandas as pd
from scipy.special import boxcox1p
from scipy.stats import boxcox_normmax, skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted


def with_log_target(regressor) -> TransformedTargetRegressor:
    """Принимает SalePrice в долларах, обучает на log1p и возвращает прогноз в долларах."""
    return TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1
    )


class Preprocessor(TransformerMixin, BaseEstimator):
    """Подготовка признаков House Prices для sklearn Pipeline."""

    ORDINAL_NUMERIC: ClassVar = ["OverallCond", "OverallQual"]
    TEMPORAL: ClassVar = [
        "YrSold",
        "YearRemodAdd",
        "GarageYrBlt",
        "YearBuilt",
        "MoSold",
    ]
    PRESENCE_FEATURES: ClassVar = {
        "HasGarage": "GarageArea",
        "HasBasement": "TotalBsmtSF",
        "HasSecondFloor": "2ndFlrSF",
        "HasFireplace": "Fireplaces",
        "HasPorchOrDeck": "TotalPorchSF",
    }
    # В тестовой выборке могут отсутствовать и другие характеристики гаража и подвала.
    ZERO_FILL: ClassVar = [
        "GarageYrBlt",
        "GarageArea",
        "GarageCars",
        "MasVnrArea",
        "TotalBsmtSF",
        "BsmtFinSF1",
        "BsmtFinSF2",
        "BsmtUnfSF",
        "BsmtFullBath",
        "BsmtHalfBath",
    ]

    def __init__(self, skew_threshold: float = 0.5):
        self.skew_threshold = skew_threshold

    def fit(self, X: pd.DataFrame, y=None):
        """Определяем статистики, преобразования и категории только по train."""
        data = X.drop(columns=["Id", "SalePrice"], errors="ignore")
        self.input_columns_ = data.columns.tolist()
        self.ohe_features_ = data.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()
        if "MSSubClass" not in self.ohe_features_:
            self.ohe_features_.append("MSSubClass")

        self.frontage_by_neighborhood_ = data.groupby("Neighborhood")[
            "LotFrontage"
        ].median()
        self.frontage_median_ = data["LotFrontage"].median()
        if pd.isna(self.frontage_median_):
            raise ValueError("Для fit нужны известные значения LotFrontage.")

        data = self._prepare_features(data)
        self.numeric_features_ = data.columns.drop(self.ohe_features_).tolist()
        self.boxcox_lambdas_ = self._fit_boxcox(data)
        self.encoder_ = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.int8
        ).fit(data[self.ohe_features_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "encoder_")
        data = self._prepare_features(X)
        for col, lmbda in self.boxcox_lambdas_.items():
            data[col] = boxcox1p(data[col], lmbda)

        encoded = pd.DataFrame(
            self.encoder_.transform(data[self.ohe_features_]),
            columns=self.encoder_.get_feature_names_out(),
            index=data.index,
        )
        numeric = data[self.numeric_features_]
        invalid = numeric.isna() | ~np.isfinite(numeric)
        if invalid.any().any():
            cols = numeric.columns[invalid.any()].tolist()
            raise ValueError(f"Пропуски или бесконечности в признаках: {cols}")
        return pd.concat([numeric, encoded], axis=1)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "encoder_")
        return np.array(
            [*self.numeric_features_, *self.encoder_.get_feature_names_out()],
            dtype=object,
        )

    def _prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X[self.input_columns_].copy()
        for col in self.ohe_features_:
            if col != "MSSubClass":
                fill = "SBrkr" if col == "Electrical" else "None"
                data[col] = data[col].astype("string").fillna(fill)

        frontage = data["Neighborhood"].map(self.frontage_by_neighborhood_)
        data["LotFrontage"] = (
            data["LotFrontage"].fillna(frontage).fillna(self.frontage_median_)
        )
        data[self.ZERO_FILL] = data[self.ZERO_FILL].fillna(0)

        # Суммируем площади в исходных единицах до преобразования Бокса — Кокса.
        data["TotalSF"] = data["GrLivArea"] + data["TotalBsmtSF"]
        data["TotalFinishedSF"] = (
            data["GrLivArea"] + data["BsmtFinSF1"] + data["BsmtFinSF2"]
        )
        data["TotalPorchSF"] = data[
            ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"]
        ].sum(axis=1)
        data["TotalBathrooms"] = (
            data["FullBath"]
            + data["BsmtFullBath"]
            + 0.5 * (data["HalfBath"] + data["BsmtHalfBath"])
        )
        data["HouseAge"] = data["YrSold"] - data["YearBuilt"]
        data["YearsSinceRemodel"] = (data["YrSold"] - data["YearRemodAdd"]).clip(
            lower=0
        )
        for flag, col in self.PRESENCE_FEATURES.items():
            data[flag] = (data[col] > 0).astype("int8")
        return data

    def _fit_boxcox(self, data: pd.DataFrame) -> dict[str, float]:
        excluded = (
            set(self.ORDINAL_NUMERIC + self.TEMPORAL) | self.PRESENCE_FEATURES.keys()
        )
        lambdas = {}
        for col in self.numeric_features_:
            if col in excluded or data[col].nunique() < 3:
                continue
            values = data[col]
            before = skew(values)
            if before <= self.skew_threshold:
                continue
            try:
                lmbda = boxcox_normmax(values + 1, brack=(0, 1))
            except ValueError:
                # На малых фолдах поиск оптимума может не сойтись.
                continue
            if abs(skew(boxcox1p(values, lmbda))) < abs(before):
                lambdas[col] = lmbda
        return lambdas
