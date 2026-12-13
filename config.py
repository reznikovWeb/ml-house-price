from omegaconf import OmegaConf

from src.const import ClassicModels, NNModel

config = {
    "general": {
        "experiment_name": "test",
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
        "name": NNModel.DL_MODEL1,
        "params": {
            "hidden_units": 1,
        },
    },
    "training": {
        "batch_size": 2,
        "epochs": 2,
        "learning_rate": 0.01,
    },
    "search": {
        "param_grid": {},
    },
}


config = OmegaConf.create(config)
