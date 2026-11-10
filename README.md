# Titanic

Запуск: `.venv/bin/python main.py`. Настройки находятся в `config.py`.

| Поле | Назначение |
| --- | --- |
| `general.experiment_name` | Имя эксперимента; запуски сохраняются в `result/<model>/<experiment_name>/<run_id>` |
| `general.seed` | Seed разбиений и значение по умолчанию для случайности моделей |
| `model.name` | Алгоритм: `lg_regression`, `knn`, `decision_tree`, `random_forest`, `catboost`, `xgboost`, `dl_model1` (строка или `Models`) |
| `model.backend` | `sklearn` (включая CatBoost и XGBoost) или `pytorch` (для `dl_model1`) |
| `model.params` | Параметры конструктора модели с одиночными значениями |
| `search.param_grid` | Перебираемые параметры модели со списками значений, без префикса `model__` |
| `training` | Для PyTorch: `epochs`, `batch_size`, `learning_rate`; для sklearn — `{}` |
| `cross_val` | Количество фолдов, перемешивание и метрика подбора |
| `evaluation.test_size` | Доля отдельной тестовой выборки для итоговой оценки |

Например, `model.params = {"max_iter": 1000}` задаёт число итераций
LogisticRegression, а `search.param_grid = {"C": [0.1, 1.0, 10.0]}` подбирает
регуляризацию. Значения из поиска имеют приоритет над одноимёнными
параметрами из `model.params`. Пустая сетка `{}` оценивает одну конфигурацию.

Для другого алгоритма нужно изменить `model.name`, `model.params` и
`search.param_grid`. Чтобы провести ещё один эксперимент с тем же алгоритмом,
достаточно поменять имя эксперимента и нужные настройки. Например:

```python
config.general.experiment_name = "random_forest_depth_search"
config.model.name = Models.RANDOM_FOREST
config.model.params = {"n_estimators": 100}
config.search.param_grid = {"max_depth": [4, 6, 8]}
```

LogisticRegression, DecisionTree, RandomForest и XGBoost получают `random_state`,
CatBoost — `random_seed` из `general.seed` в фабрике `src/model.py`, если
соответствующий параметр явно не задан в `model.params`.
KNN не имеет параметра случайности.

Для XGBoost на macOS требуется OpenMP: `brew install libomp`.
Пример настройки:

```python
config.model = {
    "name": Models.XGBOOST,
    "backend": "sklearn",
    "params": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
}
config.training = {}
config.search.param_grid = {}
```

Подбор параметров использует обучающую часть данных. `best_cv_score` — оценка
при подборе, `test_score` — оценка на отдельной тестовой части с той же метрикой.
После оценки новый pipeline обучается на всём train для submission.
Каждое сохранение создаёт уникальный `run_id` (время UTC и UUID). Результаты
находятся в `result/<model>/<experiment_name>/<run_id>/`; предыдущие запуски сохраняются.
Папка `<model>` определяется значением `model.name`: например, `lg_regression`
или `knn`. Внутри неё каждый эксперимент имеет отдельную папку, а каждый
повторный запуск — собственный `run_id`.
Функция `run(config)` возвращает путь к папке запуска.

Общий `train(config)` загружает данные, выделяет тестовую часть, вызывает
`cross_validation()`, оценивает выбранный pipeline и переобучает его на всём train.
Фабрика `get_model()` выбирает модель по `model.backend`.
Для обоих backend используются общий поиск и CV; `TorchClassifier`
адаптирует нейросеть к интерфейсу pipeline.
Общие функции `make_pipeline()` и `make_cv()` задают обработку признаков и разбиения.
Отдельный `train_dl(config, model, X, y, criterion)` в `src/dl.py` содержит цикл
обучения PyTorch с SGD: ему нужны преобразованные признаки, целевые значения в форме,
ожидаемой функцией потерь, и настройки `training.epochs`, `training.batch_size`,
`training.learning_rate`. Адаптер вызывает этот цикл внутри `fit()`.

Пример переключения на PyTorch (текущий `config.py` использует XGBoost):

```python
config.general.experiment_name = "dl_model1_baseline"
config.model = {
    "name": Models.DL_MODEL1,
    "backend": "pytorch",
    "params": {"hidden_units": 8},
}
config.training = {"epochs": 100, "batch_size": 32, "learning_rate": 0.01}
config.search.param_grid = {"hidden_units": [8, 16]}
```

Результаты сохраняются в `result/dl_model1/<experiment_name>/<run_id>/`
в том же формате, что и для sklearn. `pipeline.pkl` содержит preprocessing,
scaler и адаптер с обученными весами на CPU.

Сеть получает признаки `float32` и возвращает один логит на строку.
`BCEWithLogitsLoss` получает логиты и target формы `(batch_size, 1)`.
Каждый фолд обучает собственные preprocessing, сеть и SGD; финальное обучение
также начинается с новой сети. При обучении включён `train()`, при предсказании —
`eval()` и `torch.no_grad()`. `predict_proba()` применяет sigmoid, а `predict()`
выдаёт метки 0/1 с порогом 0.5.

| Файл | Содержимое |
| --- | --- |
| `pipeline.pkl` | Финальный pipeline: обученные preprocessing, scaler и модель |
| `config.json` | Полная конфигурация с разрешёнными значениями интерполяций |
| `metrics.json` | `run_id`, название метрики, CV/test score, оценки каждого фолда лучшего кандидата и выбранные параметры |
| `submission.csv` | Предсказания с исходными PassengerId |

Оценки фолдов берутся из подбора на обучающей части до финального обучения
на всём train. Ноутбук `notebooks/03_result_analysis.ipynb` читает как новые
папки запусков, так и старые результаты без `run_id`.

Загрузка pipeline в окружении проекта и предсказание по сырым данным:

```python
import pickle
from src.data import load_data

with open("result/<model>/<experiment_name>/<run_id>/pipeline.pkl", "rb") as file:
    pipeline = pickle.load(file)
predictions = pipeline.predict(load_data("data/test.csv"))
```

Проверки форм тензоров, режимов сети, независимости фолдов и восстановления артефактов:
`.venv/bin/python -m unittest discover -s tests -v`.
