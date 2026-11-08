# Titanic

Запуск: `.venv/bin/python main.py`. Настройки находятся в `config.py`.

| Поле | Назначение |
| --- | --- |
| `general.experiment_name` | Имя эксперимента; запуски сохраняются в `result/<model>/<experiment_name>/<run_id>` |
| `general.seed` | Seed разбиений и значение по умолчанию для случайности моделей |
| `model.name` | Алгоритм: `lg_regression`, `knn`, `decision_tree`, `random_forest`, `catboost` (строка или `Models`) |
| `model.backend` | Сейчас поддерживается `sklearn`, включая sklearn-интерфейс CatBoost |
| `model.params` | Параметры конструктора модели с одиночными значениями |
| `search.param_grid` | Перебираемые параметры модели со списками значений, без префикса `model__` |
| `training` | Пока пустой раздел; настройки цикла обучения появятся при подключении PyTorch |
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

LogisticRegression, DecisionTree и RandomForest получают `random_state`,
CatBoost — `random_seed` из `general.seed` в фабрике `src/model.py`, если
соответствующий параметр явно не задан в `model.params`.
KNN не имеет параметра случайности.
Другие backend пока завершаются с сообщением о том, что они не поддерживаются.

Подбор параметров использует обучающую часть данных. `best_cv_score` — оценка
при подборе, `test_score` — оценка на отдельной тестовой части с той же метрикой.
После оценки новый pipeline обучается на всём train для submission.
Каждое сохранение создаёт уникальный `run_id` (время UTC и UUID). Результаты
находятся в `result/<model>/<experiment_name>/<run_id>/`; предыдущие запуски сохраняются.
Папка `<model>` определяется значением `model.name`: например, `lg_regression`
или `knn`. Внутри неё каждый эксперимент имеет отдельную папку, а каждый
повторный запуск — собственный `run_id`.
Функция `run(config)` возвращает путь к папке запуска.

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

Проверки сохранения и восстановления артефактов:
`.venv/bin/python -m unittest discover -s tests -v`.
