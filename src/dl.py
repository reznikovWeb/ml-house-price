"""PyTorch-сеть, цикл обучения и адаптер для общего pipeline."""

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class DlModel1(nn.Module):
    def __init__(self, input_features, output_features, hidden_units=8):
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_features),
        )

    def forward(self, x):
        return self.linear_layer_stack(x)


def train_dl(config, model, X, y, criterion):
    """Обучение готовой сети на уже преобразованных признаках.
    Подготовка фолдов и выбор архитектуры остаются вне цикла обучения.
    Функция потерь передаётся явно и определяет требуемую форму target.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    features = torch.tensor(X, dtype=torch.float32).to(device=device)
    targets = torch.tensor(y, dtype=torch.float32).to(device=device)

    generator = torch.Generator().manual_seed(config.general.seed)

    dataset = TensorDataset(features, targets)
    loader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=config.training.learning_rate)

    for _ in range(config.training.epochs):
        model.train()

        for features_batch, targets_batch in loader:
            optimizer.zero_grad()
            logits = model(features_batch)
            loss = criterion(logits, targets_batch)
            loss.backward()
            optimizer.step()

    return model


class TorchClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_units=8,
        epochs=100,
        batch_size=32,
        learning_rate=0.01,
        random_state=42,
    ):
        # Sklearn requirement
        self.hidden_units = hidden_units
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        # Sklearn requirement
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)

        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("TorchClassifier ожидает два класса: 0 и 1")

        # Train model
        torch.manual_seed(self.random_state)
        self.model_ = DlModel1(
            X.shape[1], output_features=1, hidden_units=self.hidden_units
        )
        training_config = OmegaConf.create(
            {
                "general": {"seed": self.random_state},
                "training": {
                    "epochs": self.epochs,
                    "batch_size": self.batch_size,
                    "learning_rate": self.learning_rate,
                },
            }
        )
        train_dl(
            training_config, self.model_, X, y.reshape(-1, 1), nn.BCEWithLogitsLoss()
        )
        # Сохранённый pipeline можно загрузить и в окружении без CUDA.
        self.model_.cpu()

        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.tensor(X, dtype=torch.float32))
            probabilities = torch.sigmoid(logits).numpy().ravel()
        return np.column_stack((1 - probabilities, probabilities))

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
