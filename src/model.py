from src.const import ClassicModels, NNModel
from src.dl import DlModel1, MLP, TorchClassifier
from omegaconf import OmegaConf
from catboost import CatBoostClassifier
from xgboost import XGBClassifier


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


def get_model(config):
    model_name = config.model.name
    model_params = config.model.params
    training_params = config.training

    if isinstance(model_name, NNModel):
        return get_nn_model(config)
    elif isinstance(model_name, ClassicModels):
        pass
    else:
        raise TypeError(f"Unknown model: {model_name!r}")

    # params = OmegaConf.to_container(config.model.params, resolve=True)
    # if config.model.backend == "pytorch":
    #     if name != ClassicModels.DL_MODEL1:
    #         raise ValueError("Backend 'pytorch' поддерживает model.name='dl_model1'")
    #     training = OmegaConf.to_container(config.training, resolve=True)
    #     params.setdefault("random_state", config.general.seed)
    #     return TorchClassifier(**params, **training)

    # if name == ClassicModels.VOTING:
    #     rf_params = params.pop("random_forest", {})
    #     lr_params = params.pop("logistic_regression", {})
    #     rf_params.setdefault("random_state", config.general.seed)
    #     lr_params.setdefault("random_state", config.general.seed)
    #     lr_params.setdefault("max_iter", 1000)
    #     params.setdefault("voting", "soft")
    #     return VotingClassifier(
    #         estimators=[
    #             ("rf", RandomForestClassifier(**rf_params)),
    #             ("lr", LogisticRegression(**lr_params)),
    #         ],
    #         **params,
    #     )

    # factories = {
    #     ClassicModels.LG_REGRESSION: LogisticRegression,
    #     ClassicModels.KNN: KNeighborsClassifier,
    #     ClassicModels.DECISION_TREE: DecisionTreeClassifier,
    #     ClassicModels.RANDOM_FOREST: RandomForestClassifier,
    #     ClassicModels.CATBOOST: CatBoostClassifier,
    #     ClassicModels.XGBOOST: XGBClassifier,
    # }
    # if name not in factories:
    #     raise ValueError(f"Модель {name.value!r} не поддерживает backend 'sklearn'")

    # if name in (
    #     ClassicModels.LG_REGRESSION,
    #     ClassicModels.DECISION_TREE,
    #     ClassicModels.RANDOM_FOREST,
    #     ClassicModels.XGBOOST,
    # ):
    #     params.setdefault("random_state", config.general.seed)
    # elif name == ClassicModels.CATBOOST:
    #     params.setdefault("random_seed", config.general.seed)

    # return factories[name](**params)
