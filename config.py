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
            "C": [0.001, 0.01, 0.1, 0.5, 1.0, 10.0, 100.0],
            "solver": ["liblinear"],
            "l1_ratio": [0.0, 1.0],  # L2 и L1 соответственно.
            "class_weight": [None, "balanced"],
            "fit_intercept": [True, False],
        },
    },
}


config = OmegaConf.create(config)
