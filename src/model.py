from catboost import CatBoostClassifier, CatBoostRegressor
from omegaconf import OmegaConf
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier

from src.const import ClassicModels, NNModel
from src.dl import MLP, TorchClassifier


def get_nn_model(config) -> TorchClassifier:
    return TorchClassifier(
        model_class=MLP,
        model_params=config.model.params,
        batch_size=config.training.batch_size,
        epochs=config.training.epochs,
        learning_rate=config.training.learning_rate,
        random_state=config.general.seed,
    )


def get_voting_model(config) -> VotingClassifier:
    params = OmegaConf.to_container(config.model.params, resolve=True)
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


def get_model(config):
    model_name = config.model.name

    if isinstance(model_name, NNModel):
        return get_nn_model(config)
    elif isinstance(model_name, ClassicModels):
        if model_name == ClassicModels.VOTING:
            return get_voting_model(config)

        params = OmegaConf.to_container(config.model.params, resolve=True)

        factories = {
            ClassicModels.LG_REGRESSION: LogisticRegression,
            ClassicModels.LINEAR_REGRESSION: LinearRegression,
            ClassicModels.RIDGE: Ridge,
            ClassicModels.KNN: KNeighborsClassifier,
            ClassicModels.DECISION_TREE: DecisionTreeClassifier,
            ClassicModels.DECISION_TREE_REGRESSOR: DecisionTreeRegressor,
            ClassicModels.RANDOM_FOREST: RandomForestClassifier,
            ClassicModels.RANDOM_FOREST_REGRESSOR: RandomForestRegressor,
            ClassicModels.CATBOOST: CatBoostClassifier,
            ClassicModels.CATBOOST_REGRESSOR: CatBoostRegressor,
            ClassicModels.XGBOOST: XGBClassifier,
        }

        if model_name in (
            ClassicModels.LG_REGRESSION,
            ClassicModels.DECISION_TREE,
            ClassicModels.DECISION_TREE_REGRESSOR,
            ClassicModels.RANDOM_FOREST,
            ClassicModels.RANDOM_FOREST_REGRESSOR,
            ClassicModels.XGBOOST,
        ):
            params.setdefault("random_state", config.general.seed)
        elif model_name in (ClassicModels.CATBOOST, ClassicModels.CATBOOST_REGRESSOR):
            params.setdefault("random_seed", config.general.seed)
            if model_name == ClassicModels.CATBOOST_REGRESSOR:
                params.setdefault("verbose", False)
                params.setdefault("allow_writing_files", False)

        return factories[model_name](**params)
    else:
        raise TypeError(f"Unknown model: {model_name!r}")
