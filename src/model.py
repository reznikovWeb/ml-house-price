from catboost import CatBoostRegressor
from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestRegressor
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

    factories = {
        ClassicModels.LINEAR_REGRESSION: LinearRegression,
        ClassicModels.RIDGE: Ridge,
        ClassicModels.DECISION_TREE_REGRESSOR: DecisionTreeRegressor,
        ClassicModels.RANDOM_FOREST_REGRESSOR: RandomForestRegressor,
        ClassicModels.CATBOOST_REGRESSOR: CatBoostRegressor,
    }
    params = OmegaConf.to_container(config.model.params, resolve=True)
    if model_name in (
        ClassicModels.DECISION_TREE_REGRESSOR,
        ClassicModels.RANDOM_FOREST_REGRESSOR,
    ):
        params.setdefault("random_state", config.general.seed)
    elif model_name == ClassicModels.CATBOOST_REGRESSOR:
        params.setdefault("random_seed", config.general.seed)
        params.setdefault("verbose", False)
        params.setdefault("allow_writing_files", False)

    return factories[model_name](**params)
