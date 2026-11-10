from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": "xgboost_default",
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
        "name": Models.XGBOOST,
        "backend": "sklearn",
        "params": {
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 1,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "eval_metric": "logloss",
            "tree_method": "hist",
            "n_jobs": -1,
        },
    },
    "training": {},
    "search": {
        "param_grid": {
            "n_estimators": [100, 200, 300],
            "max_depth": [2, 3, 4],
            "learning_rate": [0.03, 0.05, 0.1],
        },
    },
}


config = OmegaConf.create(config)
