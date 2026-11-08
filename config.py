from omegaconf import OmegaConf

from const import Models

config = {
    "general": {
        "experiment_name": "knn_default",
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
        "name": Models.KNN,
        "backend": "sklearn",
        "params": {},
    },
    "training": {},  # Настройки цикла обучения появятся при подключении PyTorch.
    "search": {
        "param_grid": {
            "n_neighbors": [3, 5, 7, 9, 11, 15, 21],
            "weights": ["uniform", "distance"],
            "p": [1, 2],  # Manhattan и Euclidean соответственно.
        },
    },
}


config = OmegaConf.create(config)
