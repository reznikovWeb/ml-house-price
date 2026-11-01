from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from const import Models


def get_model(config):
    if config.general.experiment_name == Models.LG_REGRESSION:
        return LogisticRegression()

    elif config.general.experiment_name == Models.KNN:
        return KNeighborsClassifier()
