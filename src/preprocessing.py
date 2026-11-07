import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class TitanicPreprocessor(TransformerMixin, BaseEstimator):
    """Построение признаков и заполнение пропусков статистиками train.

    Кодирование категорий добавляется следующим шагом. Текущий результат
    ещё содержит строки и не готов для передачи в модель.
    """

    def fit(self, X: pd.DataFrame, y=None):
        data = self._build_features(X)

        age_mean = data["Age"].mean()
        fare_mean = data["Fare"].mean()
        if pd.isna(age_mean) or pd.isna(fare_mean):
            raise ValueError("Для fit нужны известные значения Age и Fare в train.")

        self.age_mean_ = age_mean
        self.age_by_title_ = data.groupby("Title")["Age"].mean()
        self.fare_mean_ = fare_mean
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["age_mean_", "age_by_title_", "fare_mean_"])
        data = self._build_features(X)

        age_by_title = data["Title"].map(self.age_by_title_)
        data["Age"] = data["Age"].fillna(age_by_title).fillna(self.age_mean_)
        data["Fare"] = data["Fare"].fillna(self.fare_mean_)
        data["Embarked"] = data["Embarked"].astype("string").fillna("S")

        return data

    @staticmethod
    def _build_features(X: pd.DataFrame) -> pd.DataFrame:
        data = X.copy()

        # Например, "Braund, Mr. Owen Harris" -> "Mr".
        data["Title"] = (
            data["Name"]
            .str.split(",", regex=False)
            .str[-1]
            .str.split(".", regex=False)
            .str[0]
            .str.strip()
        )

        data["Fsize"] = data["SibSp"] + data["Parch"] + 1
        data["Family_size"] = (data["Fsize"] < 5).astype(int)

        return data
