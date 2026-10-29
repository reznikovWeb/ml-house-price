from omegaconf import OmegaConf

config = {
    "general": {
        "seed": 42,
    },
    "paths": {
        "path_to_train_csv": "./data/train.csv",
        "path_to_test_csv": "./data/test.csv",
    },
    "cross_val": {"k": 5, "scoring": "accuracy"},
    "training": {"lr": 1e-4},
}


config = OmegaConf.create(config)
