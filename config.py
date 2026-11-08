from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": "random_forest_default",
        "seed": 42,
    },
    "paths": {
        "path_to_train_csv": "./data/train.csv",
        "path_to_test_csv": "./data/test.csv",
    },
    "cross_val": {
        "k": 5,
        "scoring": "f1",
        "shuffle": True,
    },
    "evaluation": {
        "test_size": 0.2,
    },
    "model": {
        "name": Models.RANDOM_FOREST,
        "backend": "sklearn",
        "params": {
            "n_jobs": -1,
        },
    },
    "training": {},  # Настройки цикла обучения появятся при подключении PyTorch.
    "search": {
        "param_grid": {
            "n_estimators": [100, 300],
            "max_depth": [4, 8, None],
            "min_samples_leaf": [1, 3],
            "max_features": ["sqrt", 0.7],
            "class_weight": [None, "balanced"],
        },
    },
}


config = OmegaConf.create(config)
