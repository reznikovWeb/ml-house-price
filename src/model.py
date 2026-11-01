from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from const import Models


def get_model(config):
    if config.general.experiment_name == Models.LG_REGRESSION:
        return LogisticRegression()

    elif config.general.experiment_name == Models.KNN:
        return KNeighborsClassifier()

    elif config.general.experiment_name == Models.DECISION_TREE:
        return DecisionTreeClassifier()

    elif config.general.experiment_name == Models.RANDOM_FOREST:
        return RandomForestClassifier()

    elif config.general.experiment_name == Models.CATBOOST:
        return CatBoostClassifier()
