from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": "voting_rf_lr",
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
        "name": Models.VOTING,
        "backend": "sklearn",
        "params": {
            "voting": "soft",
            "random_forest": {"n_estimators": 200, "n_jobs": -1},
            "logistic_regression": {"max_iter": 1000},
        },
    },
    "training": {},
    "search": {
        "param_grid": {
            "rf__max_depth": [4, 6],
            "lr__C": [0.1, 1.0],
        },
    },
}


config = OmegaConf.create(config)
