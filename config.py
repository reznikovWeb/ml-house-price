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
        "name": NNModel.MLP,
        "params": {"hidden": (128, 64), "out_features": 1},
    },
    "training": {
        "batch_size": 32,
        "epochs": 100,
        "learning_rate": 0.01,
    },
    "search": {
        "param_grid": {},
    },
}
# Если хотим перебирать параметры для DL, то в param_grid нужно передать такую же структуру как и в TorchClassifier.

config = OmegaConf.create(config)
