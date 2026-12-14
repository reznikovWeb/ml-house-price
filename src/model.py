from catboost import CatBoostClassifier
from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.const import ClassicModels, NNModel
from src.dl import MLP, DlModel1, TorchClassifier


def get_nn_model(config) -> TorchClassifier:
    model_classes = {
        NNModel.DL_MODEL1: DlModel1,
        NNModel.MLP: MLP,
    }
    return TorchClassifier(
        model_class=model_classes[config.model.name],
        model_params=config.model.params,
        batch_size=config.training.batch_size,
        epochs=config.training.epochs,
        learning_rate=config.training.learning_rate,
        random_state=config.general.seed,
    )


def get_voting_model(config):
    params = {}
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
            ClassicModels.KNN: KNeighborsClassifier,
            ClassicModels.DECISION_TREE: DecisionTreeClassifier,
            ClassicModels.RANDOM_FOREST: RandomForestClassifier,
            ClassicModels.CATBOOST: CatBoostClassifier,
            ClassicModels.XGBOOST: XGBClassifier,
        }

        if model_name in (
            ClassicModels.LG_REGRESSION,
            ClassicModels.DECISION_TREE,
            ClassicModels.RANDOM_FOREST,
            ClassicModels.XGBOOST,
        ):
            params.setdefault("random_state", config.general.seed)
        elif model_name == ClassicModels.CATBOOST:
            params.setdefault("random_seed", config.general.seed)

        return factories[model_name](**params)
    else:
        raise TypeError(f"Unknown model: {model_name!r}")
