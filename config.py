from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": Models.LG_REGRESSION,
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
        "parameters": {
            "iterations": [500, 1000],
            "depth": [4, 6, 8],
            "learning_rate": [0.01, 0.05, 0.1],
        },
    },
}


config = OmegaConf.create(config)
