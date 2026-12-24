from copy import deepcopy

from omegaconf import OmegaConf

from src.const import ClassicModels, NNModel

# ========================================
# Настройка конфигов обучения
# ========================================


base_config = {
    "general": {
        "experiment_name": "test",
        "seed": 42,
    },
    "paths": {
        "path_to_train_csv": "./data/train.csv",
        "path_to_test_csv": "./data/test.csv",
    },
    "cross_val": {
        "k": 5,
        "scoring": "neg_root_mean_squared_log_error",
        "shuffle": True,
    },
    "evaluation": {
        "test_size": 0.2,
    },
    "model": {
        "name": ClassicModels.DECISION_TREE_REGRESSOR,
        "params": {},
    },
}

config_training = {
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.01,
}

model_grids = {
    ClassicModels.RIDGE: {
        "alpha": [0.01, 0.1, 1, 3, 10, 30, 50, 100, 150, 200, 300, 500, 1000, 3000],
    },
    ClassicModels.DECISION_TREE_REGRESSOR: {
        "max_depth": [4, 6, 8, 10, None],
        "min_samples_leaf": [1, 2, 4, 8, 16],
        "min_samples_split": [2, 10, 30],
    },
    ClassicModels.RANDOM_FOREST_REGRESSOR: {
        "n_estimators": [300],
        "max_features": [0.5, 1.0],
        "min_samples_leaf": [1, 2],
        "n_jobs": [4],
    },
    ClassicModels.CATBOOST_REGRESSOR: {
        "iterations": [800],
        "depth": [4, 6],
        "learning_rate": [0.05],
        "l2_leaf_reg": [3, 10],
        "thread_count": [4],
    },
}

config_grid_search = {"search": {}}


# ========================================
# Создание конфигов
# ========================================
def create_config(
    base_config: dict,
    config_training: dict | None = None,
    config_grid_search: dict | None = None,
):
    config = deepcopy(base_config)
    model_name = config["model"]["name"]

    # Добавляем config_training, если DL
    if isinstance(model_name, NNModel):
        if config_training is None:
            raise ValueError("Для нейросети необходимо передать config_training")

        required_fields = ("batch_size", "epochs", "learning_rate")

        for req_el in required_fields:
            if config_training.get(req_el) is None:
                raise ValueError(
                    f"Заполните обязательное поле config_training: {req_el}"
                )

        config["training"] = deepcopy(config_training)

    # Добавляем grid_search
    if config_grid_search is not None:
        config["search"] = deepcopy(config_grid_search["search"])
    else:
        config.setdefault("search", {"param_grid": {}})

    config["search"].setdefault("param_grid", deepcopy(model_grids.get(model_name, {})))
    return OmegaConf.create(config)


config = create_config(base_config, config_training, config_grid_search)
