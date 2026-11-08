from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": "nn_model_default",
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
        "name": Models.DL_MODEL1,
        "backend": "pytorch",
        "params": {
            "hidden_units": 8,
        },
    },
    "training": {
        "epochs": 100,
        "batch_size": 32,
        "learning_rate": 0.01,
    },
    "search": {
        "param_grid": {},
    },
}


config = OmegaConf.create(config)
