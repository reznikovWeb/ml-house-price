from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": Models.CATBOOST,
        "seed": 42,
    },
    "paths": {
        "path_to_train_csv": "./data/train.csv",
        "path_to_test_csv": "./data/test.csv",
    },
    "cross_val": {
        "k": 5,
        "scoring": "accuracy",
        "shuffle": True,
    },
    "model": {
        "parameters": {
            "iterations": [500, 1000],
            "depth": [4, 6, 8],
            "learning_rate": [0.01, 0.05, 0.1],
        },
    },
}


config = OmegaConf.create(config)
