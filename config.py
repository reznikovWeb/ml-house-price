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
        "scoring": "accuracy",
        "shuffle": True,
    },
    "training": {"lr": 1e-4},
    "model": {
        "parameters": {
            "C": [0.1, 1, 10],
            "penalty": ["l1", "l2"],
            "l1_ratio": [0.1, 0.5, 0.8, 0.9],
        },
    },
}


config = OmegaConf.create(config)
