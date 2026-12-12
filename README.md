# Titanic

## Запуск

```bash
.venv/bin/python main.py
```

Настройки находятся в `config.py`.

## Настройка эксперимента

### Основные параметры

| Поле | Назначение |
| --- | --- |
| `general.experiment_name` | Имя эксперимента; запуски сохраняются в `result/<model>/<experiment_name>/<run_id>` |
| `general.seed` | Seed разбиений и значение по умолчанию для случайности моделей |
| `model.name` | Алгоритм: `lg_regression`, `knn`, `decision_tree`, `random_forest`, `voting`, `catboost`, `xgboost`, `dl_model1` (строка или `Models`) |
| `model.backend` | `sklearn` (включая CatBoost и XGBoost) или `pytorch` (для `dl_model1`) |
| `model.params` | Параметры конструктора модели с одиночными значениями |
| `search.param_grid` | Перебираемые параметры модели со списками значений, без префикса `model__` |
| `training` | Для PyTorch: `epochs`, `batch_size`, `learning_rate`; для sklearn — `{}` |
| `cross_val` | Количество фолдов, перемешивание и метрика подбора |
| `evaluation.test_size` | Доля отдельной тестовой выборки для итоговой оценки |

### Параметры модели и поиск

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

### Воспроизводимость

LogisticRegression, DecisionTree, RandomForest и XGBoost получают `random_state`,
CatBoost — `random_seed` из `general.seed` в фабрике `src/model.py`, если
соответствующий параметр явно не задан в `model.params`.
KNN не имеет параметра случайности.

## Модели

Enum `Models` определён в `src/const.py` и перечисляет доступные модели.
В `model.name` можно передать элемент enum или его строковое значение.

| Элемент enum | Значение | Модель |
| --- | --- | --- |
| `Models.LG_REGRESSION` | `lg_regression` | Логистическая регрессия |
| `Models.KNN` | `knn` | Метод ближайших соседей |
| `Models.DECISION_TREE` | `decision_tree` | Дерево решений |
| `Models.RANDOM_FOREST` | `random_forest` | Случайный лес |
| `Models.VOTING` | `voting` | Ансамбль RandomForest и LogisticRegression |
| `Models.CATBOOST` | `catboost` | Градиентный бустинг CatBoost |
| `Models.XGBOOST` | `xgboost` | Градиентный бустинг XGBoost |
| `Models.DL_MODEL1` | `dl_model1` | Нейронная сеть на PyTorch |

## Обучение и оценка

Подбор параметров использует обучающую часть данных. `best_cv_score` — оценка
при подборе, `test_score` — оценка на отдельной тестовой части с той же метрикой.
После оценки новый pipeline обучается на всём train для submission.

## Результаты запусков

Каждое сохранение создаёт уникальный `run_id` (время UTC и UUID). Результаты
находятся в `result/<model>/<experiment_name>/<run_id>/`; предыдущие запуски сохраняются.
Папка `<model>` определяется значением `model.name`: например, `lg_regression`
или `knn`. Внутри неё каждый эксперимент имеет отдельную папку, а каждый
повторный запуск — собственный `run_id`.
Функция `run(config)` возвращает путь к папке запуска.

### Сохраняемые файлы

| Файл | Содержимое |
| --- | --- |
| `pipeline.pkl` | Финальный pipeline: обученные preprocessing, scaler и модель |
| `config.json` | Полная конфигурация с разрешёнными значениями интерполяций |
| `metrics.json` | `run_id`, название метрики, CV/test score, оценки каждого фолда лучшего кандидата и выбранные параметры |
| `submission.csv` | Предсказания с исходными PassengerId |
