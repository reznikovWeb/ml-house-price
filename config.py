from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": "logistic_regression_baseline",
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
        "name": Models.LG_REGRESSION,
        "backend": "sklearn",
        "params": {
            "max_iter": 1000,
        },
    },
    "training": {},  # Настройки цикла обучения появятся при подключении PyTorch.
    "search": {
        "param_grid": {
            "C": [0.1, 1.0, 10.0],
        },
    },
}


config = OmegaConf.create(config)
