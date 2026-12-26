from catboost import CatBoostRegressor
from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from src.const import ClassicModels, NNModel
from src.dl import MLP, TorchRegressor


def get_nn_model(config) -> TorchRegressor:
    return TorchRegressor(
        model_class=MLP,
        model_params=OmegaConf.to_container(config.model.params, resolve=True),
        batch_size=config.training.batch_size,
        epochs=config.training.epochs,
        learning_rate=config.training.learning_rate,
        random_state=config.general.seed,
    )


def get_model(config):
    model_name = config.model.name
    if model_name == NNModel.MLP_REGRESSOR:
        return get_nn_model(config)
    if not isinstance(model_name, ClassicModels):
        raise TypeError(f"Unknown model: {model_name!r}")

    params = OmegaConf.to_container(config.model.params, resolve=True)
    return _classic_model(model_name, params, config.general.seed)


def _classic_model(model_name, params, seed):
    if model_name == ClassicModels.VOTING_REGRESSOR:
        members = [
            ("ridge", ClassicModels.RIDGE),
            ("random_forest", ClassicModels.RANDOM_FOREST_REGRESSOR),
            ("catboost", ClassicModels.CATBOOST_REGRESSOR),
        ]
        estimators = [
            (name, _classic_model(model, params.pop(name, {}), seed))
            for name, model in members
        ]
        return VotingRegressor(estimators=estimators, **params)

    factories = {
        ClassicModels.LINEAR_REGRESSION: LinearRegression,
        ClassicModels.RIDGE: Ridge,
        ClassicModels.DECISION_TREE_REGRESSOR: DecisionTreeRegressor,
        ClassicModels.RANDOM_FOREST_REGRESSOR: RandomForestRegressor,
        ClassicModels.CATBOOST_REGRESSOR: CatBoostRegressor,
    }
    if model_name in (
        ClassicModels.DECISION_TREE_REGRESSOR,
        ClassicModels.RANDOM_FOREST_REGRESSOR,
    ):
        params.setdefault("random_state", seed)
    elif model_name == ClassicModels.CATBOOST_REGRESSOR:
        params.setdefault("random_seed", seed)
        params.setdefault("verbose", False)
        params.setdefault("allow_writing_files", False)

    return factories[model_name](**params)
