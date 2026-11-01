import json
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import config
from src.data import DataLoader
from src.model import get_model


def get_pipeline(model):
    # Need for scaler in order not to get data leak
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def cross_validation(config, X, y):
    cv = StratifiedKFold(
        n_splits=config.cross_val.k,
        shuffle=config.cross_val.shuffle,
        random_state=config.general.seed,
    )

    model = get_model(config)

    if model is None:
        return

    # Pipeline
    pipeline = get_pipeline(model)
    param_grid = OmegaConf.to_container(config.model.parameters, resolve=True)
    param_grid = {f"model__{key}": value for key, value in param_grid.items()}

    # Init GridSearch
    grid_model = GridSearchCV(
        estimator=pipeline,
        cv=cv,
        param_grid=param_grid,
        refit=True,  # Будет финальное обучение на всей выборке
    )
    grid_model.fit(X, y)

    return {
        "best_params": grid_model.best_params_,
        "best_train_score": grid_model.best_score_,
        "best_pipeline": grid_model.best_estimator_,
    }


def train(config):
    # Load data
    train_data = DataLoader(config.paths.path_to_train_csv).prepare_data()
    X_train = train_data.drop("Survived", axis=1)
    y_train = train_data["Survived"]

    # Cross validation
    cv_results = cross_validation(config, X_train, y_train)

    if cv_results is None:
        return

    return cv_results


def test(config, model):
    # Load data
    data_loader = DataLoader(config.paths.path_to_test_csv)
    passenger_ids = data_loader.passenger_ids
    passenger_ids
    test_data = data_loader.prepare_data()

    # Predictions
    y_pred = model.predict(test_data)

    return pd.DataFrame(
        {
            "PassengerId": passenger_ids,
            "Survived": y_pred,
        }
    )


def save_results(config, predictions, cv_results):
    experiment_name = config.general.experiment_name

    result_dir = Path("result") / str(experiment_name)
    result_dir.mkdir(parents=True, exist_ok=True)

    # Save submission
    predictions.to_csv(result_dir / "submission.csv", index=False)

    # Save experiment metrics
    metrics = {
        "experiment_name": str(experiment_name),
        "best_train_score": float(cv_results["best_train_score"]),
        "best_params": cv_results["best_params"],
        "config": OmegaConf.to_container(config, resolve=True, enum_to_str=True),
    }

    with open(result_dir / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)


def run(config):
    cv_results = train(config)

    if cv_results is None:
        return

    model = cv_results["best_pipeline"]
    predictions = test(config, model)

    save_results(
        config=config,
        predictions=predictions,
        cv_results=cv_results,
    )


if __name__ == "__main__":
    train(config)
