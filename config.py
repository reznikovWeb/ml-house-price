from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": "catboost_default",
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
        "name": Models.CATBOOST,
        "backend": "sklearn",
        "params": {
            "verbose": False,
            "allow_writing_files": False,
            "thread_count": 4,
        },
    },
    "training": {},  # Настройки цикла обучения появятся при подключении PyTorch.
    "search": {
        "param_grid": {
            "iterations": [300, 700],
            "depth": [4, 6],
            "learning_rate": [0.03, 0.1],
            "l2_leaf_reg": [3, 10],
            "auto_class_weights": ["None", "Balanced"],
        },
    },
}


config = OmegaConf.create(config)
