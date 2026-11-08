from catboost import CatBoostClassifier
from omegaconf import OmegaConf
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
    if config.model.backend != "sklearn":
        raise NotImplementedError(
            f"Backend {config.model.backend!r} пока не поддерживается; используйте 'sklearn'."
        )

    name = Models(config.model.name)
    params = OmegaConf.to_container(config.model.params, resolve=True)
    factories = {
        Models.LG_REGRESSION: LogisticRegression,
        Models.KNN: KNeighborsClassifier,
        Models.DECISION_TREE: DecisionTreeClassifier,
        Models.RANDOM_FOREST: RandomForestClassifier,
        Models.CATBOOST: CatBoostClassifier,
    }

    if name in (Models.LG_REGRESSION, Models.DECISION_TREE, Models.RANDOM_FOREST):
        params.setdefault("random_state", config.general.seed)
    elif name == Models.CATBOOST:
        params.setdefault("random_seed", config.general.seed)

    return factories[name](**params)
