from typing import TypedDict, Unpack

import numpy as np
import torch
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


class TorchClassifierParams(TypedDict):
    hidden_units: int
    epochs: int
    batch_size: int
    learning_rate: int
    random_state: int


class TorchClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, **kwargs: Unpack[TorchClassifierParams]):
        # Sklearn requirement
        self.hidden_units = kwargs["hidden_units"]
        self.epochs = kwargs["epochs"]
        self.batch_size = kwargs["batch_size"]
        self.learning_rate = kwargs["learning_rate"]
        self.random_state = kwargs["random_state"]

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        # Sklearn requirement
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)

        self.train(X, y.reshape(-1, 1))
        # Сохранённый pipeline можно загрузить и в окружении без CUDA.
        self.model_.cpu()

        return self

    def train(self, X, y):
        device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_ = DlModel1(
            X.shape[1],
            output_features=1,
            hidden_units=self.hidden_units,
        )
        self.model_.to(device)

        torch.manual_seed(self.random_state)

        X = torch.tensor(X, dtype=torch.float32).to(device=device)
        y = torch.tensor(y, dtype=torch.float32).to(device=device)

        dataset = TensorDataset(X, y)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.random_state),
        )
        optimizer = torch.optim.SGD(self.model_.parameters(), lr=self.learning_rate)
        loss_fn = nn.BCEWithLogitsLoss()

        for _ in range(self.epochs):
            self.model_.train()

            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                logits = self.model_(X_batch)
                loss = loss_fn(logits, y_batch)
                loss.backward()
                optimizer.step()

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
