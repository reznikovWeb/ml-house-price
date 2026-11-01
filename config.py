from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": Models.DECISION_TREE,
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
            "criterion": ["gini", "entropy"],
            "max_leaf_nodes": [3, 4, 5, 6, 7],
            "max_depth": [3, 4, 5, 6, 7],
        },
    },
}


config = OmegaConf.create(config)
