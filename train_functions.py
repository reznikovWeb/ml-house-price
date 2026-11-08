import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
from omegaconf import OmegaConf
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import config
from const import Models
from src.data import load_data
from src.dl import train_dl
from src.model import get_model
from src.preprocessing import TitanicPreprocessor


def make_cv(config):
    return StratifiedKFold(
        n_splits=config.cross_val.k,
        shuffle=config.cross_val.shuffle,
        random_state=config.general.seed if config.cross_val.shuffle else None,
    )


def make_pipeline(model):
    """Общая обработка сырых признаков перед обучением любой модели."""
    return Pipeline(
        [
            ("preprocessor", TitanicPreprocessor()),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def cross_validation(config, X, y):
    pipeline = make_pipeline(get_model(config))
    param_grid = OmegaConf.to_container(config.search.param_grid, resolve=True)
    param_grid = {f"model__{key}": value for key, value in param_grid.items()}

    # Init GridSearch
    grid_model = GridSearchCV(
        estimator=pipeline,
        cv=make_cv(config),
        param_grid=param_grid,
        scoring=config.cross_val.scoring,
        refit=True,  # Обучение лучшего pipeline на всех данных, переданных в поиск.
    )
    grid_model.fit(X, y)

    best_index = grid_model.best_index_
    return {
        "best_params": grid_model.best_params_,
        "best_cv_score": grid_model.best_score_,
        "best_pipeline": grid_model.best_estimator_,
        "cv_fold_scores": [
            {
                "fold": fold + 1,
                "score": float(
                    grid_model.cv_results_[f"split{fold}_test_score"][best_index]
                ),
            }
            for fold in range(grid_model.n_splits_)
        ],
    }


def train(config):
    """Общие данные, подбор, независимая оценка и обучение для submission."""
    # Load data
    train_data = load_data(config.paths.path_to_train_csv)
    X_train = train_data.drop("Survived", axis=1)
    y_train = train_data["Survived"]

    # Тестовая выборка не участвует в подборе параметров и обучении preprocessing.
    X_search, X_test, y_search, y_test = train_test_split(
        X_train,
        y_train,
        test_size=config.evaluation.test_size,
        random_state=config.general.seed,
        stratify=y_train,
    )
    cv_results = cross_validation(config, X_search, y_search)

    if cv_results is None:
        return

    scorer = get_scorer(config.cross_val.scoring)
    cv_results["test_score"] = scorer(cv_results["best_pipeline"], X_test, y_test)

    # После независимой оценки обучаем новый pipeline для submission на всём train.
    final_pipeline = clone(cv_results["best_pipeline"])
    final_pipeline.fit(X_train, y_train)
    cv_results["best_pipeline"] = final_pipeline

    return cv_results


def test(config, model):
    # Load data
    test_data = load_data(config.paths.path_to_test_csv)
    passenger_ids = test_data["PassengerId"]

    # Predictions
    y_pred = model.predict(test_data)

    return pd.DataFrame(
        {
            "PassengerId": passenger_ids,
            "Survived": y_pred,
        }
    )


def save_results(config, predictions, cv_results):
    model_name = Models(config.model.name).value
    experiment_name = config.general.experiment_name
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{uuid4().hex}"

    result_dir = Path("result") / model_name / str(experiment_name) / run_id
    result_dir.mkdir(parents=True, exist_ok=False)

    config_snapshot = OmegaConf.to_container(config, resolve=True, enum_to_str=True)
    with open(result_dir / "config.json", "w", encoding="utf-8") as file:
        json.dump(config_snapshot, file, indent=4, ensure_ascii=False)

    # Финальный pipeline включает обученные preprocessing, scaler и модель.
    with open(result_dir / "pipeline.pkl", "wb") as file:
        pickle.dump(cv_results["best_pipeline"], file, protocol=pickle.HIGHEST_PROTOCOL)

    # Save submission
    predictions.to_csv(result_dir / "submission.csv", index=False)

    # Save experiment metrics
    metrics = {
        "experiment_name": str(experiment_name),
        "run_id": run_id,
        "scoring": config.cross_val.scoring,
        "best_cv_score": float(cv_results["best_cv_score"]),
        "cv_fold_scores": cv_results["cv_fold_scores"],
        "test_score": float(cv_results["test_score"]),
        "best_params": cv_results["best_params"],
    }

    with open(result_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    return result_dir


def run(config):
    cv_results = train(config)

    if cv_results is None:
        return

    model = cv_results["best_pipeline"]
    predictions = test(config, model)

    return save_results(
        config=config,
        predictions=predictions,
        cv_results=cv_results,
    )


if __name__ == "__main__":
    run(config)
