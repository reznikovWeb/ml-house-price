from sklearn.linear_model import LogisticRegression

from const import Models


def get_model(config):
    if config.general.experiment_name == Models.LG_REGRESSION:
        return LogisticRegression(**config.model.parameters)
