import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class TitanicPreprocessor(TransformerMixin, BaseEstimator):
    """Подготовка Titanic: пока только признаки из отдельных строк.

    Заполнение пропусков и кодирование категорий добавляются следующими
    шагами. Текущий результат ещё не готов для передачи в модель.
    """

    def fit(self, X: pd.DataFrame, y=None):
        # Пока все преобразования не требуют обучения на данных.
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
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
