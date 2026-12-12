from catboost import CatBoostClassifier
from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from const import Models
from src.dl import DlModel1, TorchClassifier


def get_model(config):
    name = Models(config.model.name)
    params = OmegaConf.to_container(config.model.params, resolve=True)
    if config.model.backend == "pytorch":
        if name != Models.DL_MODEL1:
            raise ValueError("Backend 'pytorch' поддерживает model.name='dl_model1'")
        training = OmegaConf.to_container(config.training, resolve=True)
        params.setdefault("random_state", config.general.seed)
        return TorchClassifier(**params, **training)

    if name == Models.VOTING:
        rf_params = params.pop("random_forest", {})
        lr_params = params.pop("logistic_regression", {})
        rf_params.setdefault("random_state", config.general.seed)
        lr_params.setdefault("random_state", config.general.seed)
        lr_params.setdefault("max_iter", 1000)
        params.setdefault("voting", "soft")
        return VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(**rf_params)),
                ("lr", LogisticRegression(**lr_params)),
            ],
            **params,
        )

    factories = {
        Models.LG_REGRESSION: LogisticRegression,
        Models.KNN: KNeighborsClassifier,
        Models.DECISION_TREE: DecisionTreeClassifier,
        Models.RANDOM_FOREST: RandomForestClassifier,
        Models.CATBOOST: CatBoostClassifier,
        Models.XGBOOST: XGBClassifier,
    }
    if name not in factories:
        raise ValueError(f"Модель {name.value!r} не поддерживает backend 'sklearn'")

    if name in (
        Models.LG_REGRESSION,
        Models.DECISION_TREE,
        Models.RANDOM_FOREST,
        Models.XGBOOST,
    ):
        params.setdefault("random_state", config.general.seed)
    elif name == Models.CATBOOST:
        params.setdefault("random_seed", config.general.seed)

    return factories[name](**params)
print('asdas')