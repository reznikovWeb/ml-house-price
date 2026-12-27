# 0. Установка библиотек

Проект требует Python 3.13 или новее. В файле `.python-version` указана версия 3.13.

Установите `uv`, затем выполните следующую команду в корневой папке проекта.

```bash
uv sync --locked
```

`uv` создаст виртуальное окружение `.venv`, если его ещё нет, и установит
версии библиотек из `uv.lock`, включая `ipykernel` и `ruff` для разработки.

# 1. Запуск

Выберите модель в `config.py` и запустите обучение из корневой папки проекта.
Команда через `uv` подходит для Windows, macOS и Linux.

```bash
uv run python main.py
```

В macOS и Linux можно также запустить Python напрямую из виртуального окружения.

```bash
.venv/bin/python main.py
```

# 2. Настройка эксперимента

В `config.py` настройки разделены на три словаря.

- `base_config` — общие настройки эксперимента и выбранная модель.
- `config_training` — параметры обучения только для нейросетей.
- `config_grid_search` — сетка поиска для классических моделей и нейросетей.

# 3. Основные параметры

## 3.1. `base_config`

```json
{
    "general": {
        "experiment_name": "Имя эксперимента для папки с результатами",
        "seed": "Начальное значение генератора случайных чисел для разбиений данных и моделей"
    },
    "paths": {
        "path_to_train_csv": "Путь к CSV с целевой переменной SalePrice для обучения и оценки",
        "path_to_test_csv": "Путь к CSV с домами, для которых нужно сформировать submission.csv"
    },
    "cross_val": {
        "k": "Число фолдов при кросс-валидации",
        "scoring": "Метрика для выбора лучшей конфигурации и независимой оценки",
        "shuffle": "Перемешивать ли данные перед разбиением на фолды"
    },
    "evaluation": {
        "test_size": "Доля строк train.csv для независимой оценки. Эти строки не участвуют в подборе параметров"
    },
    "model": {
        "name": "Элемент перечисления ClassicModels или NNModel",
        "params": "Словарь аргументов конструктора регрессора sklearn или параметров архитектуры нейросети"
    }
}
```

## 3.2. `config_training`

Все три поля обязательны для нейросетей даже при подборе по сетке. Классические модели игнорируют этот словарь.

```json
{
    "batch_size": "Число примеров в одном пакете для обновления весов",
    "epochs": "Число полных проходов по обучающей выборке",
    "learning_rate": "Шаг оптимизатора AdamW"
}
```

## 3.3. `config_grid_search`

В `search.param_grid` каждому параметру соответствует список значений.
Код автоматически добавляет префикс `model__regressor__`. Пустая сетка `{}` оставляет
одну конфигурацию для кросс-валидации.

**При смене модели проверьте сетку параметров.** Если в ней остались параметры,
которые новая модель не поддерживает, `GridSearchCV` завершится с ошибкой.
Например, при переходе со случайного леса на `VotingRegressor` замените
`max_depth` на `random_forest__max_depth`, чтобы настраивать глубину деревьев
случайного леса внутри ансамбля.

Для запуска без подбора параметров сбросьте сетку в `config.py`.

```python
config_grid_search = {"search": {"param_grid": {}}}
```

**Классические модели**

Ключи зависят от выбранного регрессора. Для случайного леса доступны
в том числе следующие поля.

```json
{
    "search": {
        "param_grid": {
            "n_estimators": ["Число деревьев в лесу"],
            "max_depth": ["Максимальная глубина дерева"]
        }
    }
}
```

**Нейросети**

Каждый словарь в `model_params` описывает одну архитектуру MLP.

```json
{
    "search": {
        "param_grid": {
            "model_params": [
                {
                    "hidden": ["Размер каждого скрытого слоя по порядку"],
                    "p_drop": "Вероятность отключения нейрона при обучении"
                }
            ],
            "batch_size": ["Число примеров в пакете"],
            "epochs": ["Число проходов по обучающей выборке"],
            "learning_rate": ["Шаг оптимизатора AdamW"]
        }
    }
}
```

# 4. Работа с классическими моделями

## 4.1. Доступные модели

| `model.name` | Папка результатов | Описание |
| --- | --- | --- |
| `ClassicModels.LINEAR_REGRESSION` | `linear_regression` | Линейная регрессия |
| `ClassicModels.RIDGE` | `ridge` | Линейная регрессия с L2-регуляризацией |
| `ClassicModels.DECISION_TREE_REGRESSOR` | `decision_tree_regressor` | Дерево решений |
| `ClassicModels.RANDOM_FOREST_REGRESSOR` | `random_forest_regressor` | Случайный лес |
| `ClassicModels.CATBOOST_REGRESSOR` | `catboost_regressor` | Градиентный бустинг CatBoost |
| `ClassicModels.VOTING_REGRESSOR` | `voting_regressor` | Ансамбль Ridge, Random Forest и CatBoost |

## 4.2. Заполнение конфига для классических моделей

В `model.name` выберите элемент перечисления `ClassicModels` из `src/const.py`.
В `model.params` передайте именованные аргументы конструктора регрессора
из scikit-learn или `CatBoostRegressor`.

Если сетка поиска пуста, в этом примере случайный лес обучается со 100 деревьями.

```python
base_config = {
    "general": {
        "experiment_name": "random_forest",
        "seed": 42,
    },
    "paths": {
        "path_to_train_csv": "./data/train.csv",
        "path_to_test_csv": "./data/test.csv",
    },
    "cross_val": {
        "k": 5,
        "scoring": "neg_root_mean_squared_log_error",
        "shuffle": True,
    },
    "evaluation": {
        "test_size": 0.2,
    },
    "model": {
        "name": ClassicModels.RANDOM_FOREST_REGRESSOR,
        "params": {"n_estimators": 100},
    },
}
```

Чтобы сравнить шесть комбинаций числа деревьев и максимальной глубины,
заполните `config_grid_search`. Значения `n_estimators` из сетки заменяют
значение из `model.params`.

```python
config_grid_search = {
    "search": {
        "param_grid": {
            "n_estimators": [100, 200],
            "max_depth": [4, 6, 8],
        },
    },
}
```

### 4.2.1. VotingRegressor

Для запуска с равными весами выберите в `base_config` следующую модель.

```python
base_config["model"] = {
    "name": ClassicModels.VOTING_REGRESSOR,
    "params": {},
}
```

Веса идут в порядке Ridge, Random Forest, CatBoost. В `model.params` можно задать фиксированные
веса и параметры каждой модели.

```python
base_config["model"]["params"] = {
    "weights": [1, 1, 2],
    "ridge": {"alpha": 10},
    "random_forest": {"n_estimators": 200},
    "catboost": {"depth": 6},
}
```

Для подбора весов и параметров отдельных моделей используйте `config_grid_search`.

```python
config_grid_search = {
    "search": {
        "param_grid": {
            "weights": [[1, 1, 1], [1, 1, 2]],
            "ridge__alpha": [1, 10],
        },
    },
}
```

# 5. Работа с нейронной сетью

## 5.1. Описание сети MLP

MLP — многослойный перцептрон на PyTorch. При обучении `TorchRegressor`
автоматически определяет размер входного слоя по числу признаков в данных.
В каждом скрытом слое за линейным преобразованием следуют нормализация
`BatchNorm1d`, функция активации `ReLU` и `Dropout`.

Для прогноза цены выберите `NNModel.MLP_REGRESSOR`. 

| Параметр | Назначение |
| --- | --- |
| `out_features` | Число выходов сети. Для прогноза цены оставьте значение по умолчанию `1` |
| `hidden` | Список размеров скрытых слоёв по порядку. По умолчанию `[128, 64]` |
| `p_drop` | Вероятность отключения нейрона при обучении. По умолчанию `0.3` |

## 5.2. Заполнение конфига

В этом примере архитектуру подбирает `GridSearchCV`,
поэтому оставьте `model.params` пустым.

```python
base_config = {
    "general": {
        "experiment_name": "mlp",
        "seed": 42,
    },
    "paths": {
        "path_to_train_csv": "./data/train.csv",
        "path_to_test_csv": "./data/test.csv",
    },
    "cross_val": {
        "k": 5,
        "scoring": "neg_root_mean_squared_log_error",
        "shuffle": True,
    },
    "evaluation": {
        "test_size": 0.2,
    },
    "model": {
        "name": NNModel.MLP_REGRESSOR,
        "params": {},
    },
}
```

В `config_training` задайте `batch_size`, `epochs` и `learning_rate` AdamW.

```python
config_training = {
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.01,
}
```

Для подбора архитектуры и шага оптимизатора заполните `config_grid_search`.
Поиск проверит четыре комбинации — две архитектуры с двумя значениями
`learning_rate` каждая.

```python
config_grid_search = {
    "search": {
        "param_grid": {
            "model_params": [
                {"hidden": [64, 32], "p_drop": 0.2},
                {"hidden": [128, 64], "p_drop": 0.3},
            ],
            "learning_rate": [0.001, 0.01],
        }
    },
}
```


# 6. Обучение и оценка

1. Из `train.csv` выделяется выборка для независимой оценки (по умолчанию 20%).
2. На оставшихся данных `GridSearchCV` сравнивает конфигурации с помощью
   `KFold`. На каждом фолде заново обучаются предобработка,
   стандартизация и модель. `best_cv_score` — средняя оценка лучшей конфигурации.
3. Лучший pipeline обучается на всей части, выделенной для поиска, и получает
   `test_score` на отложенной выборке по той же метрике.
4. Копия лучшего pipeline обучается с нуля на всём `train.csv` и формирует
   прогнозы для `test.csv`.

## 6.1. Как читать оценки

По умолчанию в `cross_val.scoring` указана метрика `neg_root_mean_squared_log_error`.
Она равна среднеквадратичной логарифмической ошибке (RMSLE) со знаком минус.
Так `GridSearchCV`, который выбирает наибольшую оценку, находит модель
с наименьшей ошибкой.

Чем ближе `best_cv_score` и `test_score` к нулю, тем лучше.
Например, в сохранённом эксперименте `Default` для `VotingRegressor`
значение `test_score` равно примерно `-0.12403`. Это соответствует RMSLE
`0.12403` на отложенной выборке.

# 7. Результаты запусков

Каждое сохранение создаёт уникальный `run_id` (время UTC и UUID). Результаты
находятся в `result/<model>/<experiment_name>/<run_id>/`; предыдущие запуски сохраняются.
Папка `<model>` определяется значением `model.name`: например, `linear_regression`
или `ridge`. Внутри неё каждый эксперимент имеет отдельную папку, а каждый
повторный запуск — собственный `run_id`.
Функция `run(config)` возвращает путь к папке запуска.

## 7.1. Сохраняемые файлы

| Файл | Содержимое |
| --- | --- |
| `pipeline.pkl` | Финальный pipeline: обученные preprocessing, scaler и модель |
| `config.json` | Полная конфигурация с разрешёнными значениями интерполяций |
| `metrics.json` | `run_id`, название метрики, CV/test score, оценки каждого фолда лучшего кандидата и выбранные параметры |
| `submission.csv` | Столбцы `Id` и `SalePrice`, если доступен `test.csv` |
