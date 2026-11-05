from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from torch import nn

from const import Models


class DlModel1(nn.Module):
    def __init__(self, input_features, output_features, hidden_units=8):
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_features),
        )

    def forward(self, x):
        return self.linear_layer_stack(x)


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
